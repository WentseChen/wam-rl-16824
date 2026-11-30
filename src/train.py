"""GRPO and video SFT on Efficient-WAM-RT.

--mode chooses what is trained, on the same on-policy rollouts (4 groups x 8 per iteration):
  action   GRPO on the action expert
  video    GRPO on the video model (gradient through the video KV cache, needs kv_grad.patch)
  both     GRPO on both
  sft      video SFT only: flow-matching loss on the next-state video latents the simulator actually produced
           (the 8 frames after actions 2, 4, ..., 16 of each chunk, as in Efficient-WAM training); no RL
  sft_rl   each iteration: GRPO on the action expert (video frozen), then video SFT on the video model (action frozen)
  prep     caches text and evaluates BC
"""
import argparse, functools, json, math, os, sys, threading, time, zipfile
import multiprocessing as mp
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np


def log(*a):
    try: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
    except OSError: pass  # a full disk (quota) must not stop the run


def write_json(x, path):
    """Atomic, with retries; the last resort is the node's own disk."""
    for k in range(10):
        try:
            with open(path + ".tmp", "w") as f: json.dump(x, f, indent=1); f.flush(); os.fsync(f.fileno())
            os.replace(path + ".tmp", path); return True
        except OSError as e:
            log("not written:", path, e); time.sleep(30)
    keep = "/var/tmp/wam_keep"; os.makedirs(keep, exist_ok=True)
    json.dump(x, open(os.path.join(keep, path.strip("/").replace("/", "_")), "w")); return False


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", action="store_true")
    p.add_argument("--n_env", type=int, default=8)
    p.add_argument("--eta", type=float, default=0.3)
    p.add_argument("--smin", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--video_lr", type=float, default=None, help="RL lr of the video model (both mode); default = --lr. In both "
                   "mode FPO/ReinFlow drifted far faster than on the action head alone (iteration-1 KL 17 vs 0.03 for FPO)")
    p.add_argument("--mb", type=int, default=16)
    p.add_argument("--micro", type=int, default=0, help="0 = fastest that fits next to 8 simulators on 48 GB: action 16, video 8, both 4")
    p.add_argument("--ckpt", type=int, default=2, help="0 none, 1 all steps, 2 joint video-action steps, 3 cached action steps")
    p.add_argument("--skip_last", type=int, default=1)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--camera_near", type=float, default=0.01)
    p.add_argument("--mode", choices=["prep", "action", "video", "both", "sft", "sft_rl", "record"], required=True)
    p.add_argument("--record", default="", help="record mode: JSON file {\"ckpts\": [[label, latest.pt path or \"bc\"], ...], "
                   "\"batches\": [[task, first test-seed index], ...]}; replays those test batches exactly as the final "
                   "evaluation ran them (same 8 seeds, same initial noise) and saves every episode as an MP4")
    p.add_argument("--rec_dir", default="", help="record mode: output directory (<label>/<task>_s<seed>.mp4, manifest.json)")
    p.add_argument("--rec_every", type=int, default=4, help="record mode: one frame after every so many actions")
    p.add_argument("--rec_fps", type=int, default=10)
    p.add_argument("--sft_lr", type=float, default=1e-5, help="video SFT lr (Efficient-WAM stage 3 used 1e-5 for the video model)")
    p.add_argument("--sft_data", choices=["all", "success"], default="all", help="chunks used as SFT targets: every rollout, or successful episodes only")
    p.add_argument("--sft_epochs", type=int, default=1, help="passes over the (at most --max_chunks) SFT chunks per iteration")
    p.add_argument("--sft_micro", type=int, default=8)
    p.add_argument("--sft_frame_frac", type=float, default=0.5, help="fraction of rollout rounds that render the 8 future frames "
                   "(ray-traced, ~3 s each per env, ~6x the simulation time when every round renders); SFT uses only those chunks")
    p.add_argument("--algo", choices=["grpo", "reinflow", "fpo"], default="grpo", help="RL update rule for the RL modes: "
                   "grpo = Flow-GRPO (fixed SDE noise, per-step ratio); reinflow = learned noise head, Euler steps, joint chain ratio; "
                   "fpo = flow policy optimization, ratio from the flow-matching loss of the executed action")
    p.add_argument("--rf_smin", type=float, default=0.01, help="ReinFlow noise std bounds (normalized actions). The paper's "
                   "pixel-task 0.05-0.10 (1-4 steps) failed every rollout here (10 steps); 0.01-0.02 keeps rollout success at the "
                   "GRPO sampler's level (smoke seed: 6/8 vs 0/8; 0.02-0.04 gave 3/8)")
    p.add_argument("--rf_smax", type=float, default=0.02)
    p.add_argument("--rf_lr", type=float, default=1e-4, help="ReinFlow noise head lr (at the actor's 1e-6 the zero-init head "
                   "never moved: sigma stayed 0.0150 for 12 iterations)")
    p.add_argument("--rf_ratio", choices=["step", "joint"], default="step", help="ReinFlow importance ratio: joint = the "
                   "paper's product over the denoising chain; step = per denoising step, as Flow-GRPO. Joint over 10 steps x 224 "
                   "values at noise 0.015 left [1-clip, 1+clip] after one optimizer step for 31 of 32 mini-batches")
    p.add_argument("--rf_clip", type=float, default=None, help="ReinFlow PPO clip; default 0.2 (step ratio) or 0.001 (joint ratio, "
                   "the ReinFlow docs for visual manipulation)")
    p.add_argument("--rf_ent", type=float, default=0.0, help="ReinFlow entropy coefficient (on mean log std)")
    p.add_argument("--fpo_n", type=int, default=8, help="FPO Monte Carlo (tau, eps) samples per chunk")
    p.add_argument("--fpo_clip", type=float, default=0.05)
    p.add_argument("--fpo_ratio", choices=["sample", "chunk"], default="sample", help="FPO importance ratio: chunk = FPO's one "
                   "ratio per chunk from the Monte Carlo mean loss; sample = FPO++'s one ratio per (tau, eps) sample, each clipped alone")
    p.add_argument("--dual_clip", type=float, default=None, help="dual-clip PPO: for negative advantages the objective is at most "
                   "this times the advantage, so a ratio far above 1 stops dominating the gradient; default 3 for fpo and reinflow, "
                   "off (0) for grpo. Without it fpo/reinflow gradient norms reached 1e9-1e15 before clipping")
    p.add_argument("--iters_cap", type=int, default=0, help="debug: stop after this many iterations, skip the final evaluation")
    p.add_argument("--seed_offset", type=int, default=0, help="debug: start the training-seed schedule at this index")
    p.add_argument("--train_tasks", default="handover_mic,stack_blocks_three")
    p.add_argument("--eval_tasks", default="handover_mic,stack_blocks_three,blocks_ranking_size,handover_block")
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--groups_per_task", type=int, default=2, help="per iteration and task: groups of n_env rollouts with the same seed")
    p.add_argument("--n_train_seeds", type=int, default=60, help="per task")
    p.add_argument("--n_eval", type=int, default=48, help="per task")
    p.add_argument("--max_chunks", type=int, default=512, help="chunks used per update, random subset")
    p.add_argument("--save_every", type=int, default=1)
    p.add_argument("--val_every", type=int, default=0, help="0 = off; every so many iterations evaluate fixed training seeds without exploration noise")
    p.add_argument("--val_n", type=int, default=24, help="validation seeds per training task")
    p.add_argument("--patience", type=int, default=3, help="converged: the last so many validations brought no new best")
    p.add_argument("--min_iters", type=int, default=24)
    p.add_argument("--max_kl", type=float, default=None, help="stop the iteration when a mini-batch exceeds it; default 0.05, "
                   "off for fpo and reinflow, which rely on their clip as in their papers (both ratios move far faster than Flow-GRPO's "
                   "per-step ratio: one step at lr 1e-6 exceeded 0.05 for reinflow with noise 0.01-0.02)")
    p.add_argument("--rng", type=int, default=0)
    p.add_argument("--park", type=int, default=1, help="0: the optimizer state stays on the GPU during rollouts (less host memory)")
    p.add_argument("--exec", choices=["official", "chunk"], default="official", help="how a 16-action chunk is executed")
    p.add_argument("--recycle", type=int, default=2, help="restart a simulator after this many resets")
    p.add_argument("--recompute", type=int, default=0, help="recompute old log-probs with the training micro-batches")
    p.add_argument("--text_cache", required=True)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--out", default="bench.json")
    a = p.parse_args()
    os.environ["WAM_EXEC"] = a.exec
    a.micro = a.micro or {"action": 16, "video": 8, "both": 4, "prep": 8, "sft": 8, "sft_rl": 16, "record": 8}[a.mode]
    assert a.mb % a.micro == 0 and a.mb % a.sft_micro == 0
    a.rl = a.mode in ("action", "video", "both", "sft_rl")
    a.sft = a.mode in ("sft", "sft_rl")
    if a.algo == "reinflow":
        a.skip_last = 0  # ReinFlow injects noise at every step; the executed action is the noisy last sample
        a.recompute = 1  # old log-probs from the training forward: rollout-vs-training bf16 differences, summed over the
                         # joint chain, put the ratio ~2 nats off before any step (smoke test, noise 0.01-0.02)
    if a.rf_clip is None: a.rf_clip = 0.2 if a.rf_ratio == "step" else 0.001
    if a.dual_clip is None: a.dual_clip = 3.0 if a.algo in ("fpo", "reinflow") else 0.0
    if a.max_kl is None: a.max_kl = math.inf if a.algo in ("fpo", "reinflow") else 0.05
    assert not a.sft or a.exec == "official", "video SFT targets need --exec official"
    return a


class Envs:
    def __init__(self, a):
        self.a, self.ctx = a, mp.get_context("spawn")
        self.c, self.p, self.nr, self.rss = [None] * a.n_env, [None] * a.n_env, [0] * a.n_env, []
        self.spawn(range(a.n_env))

    def spawn(self, ids):
        from env_worker import worker
        a = self.a
        for i in ids:
            if self.p[i] is not None:
                try: self.c[i].send(("close", None))
                except Exception: pass
                self.p[i].join(20)
                if self.p[i].is_alive(): self.p[i].kill(); self.p[i].join(20)
                self.c[i].close()
            x, y = self.ctx.Pipe()
            pr = self.ctx.Process(target=worker, args=(y, i, None, None, not a.clean, "seen", a.camera_near), daemon=True)
            pr.start(); y.close(); self.c[i], self.p[i], self.nr[i] = x, pr, 0
        for i in ids: self.recv(i, 600)

    def recv(self, i, timeout=600):
        if not self.c[i].poll(timeout):
            raise RuntimeError(f"env {i} timeout")
        s, r = self.c[i].recv()
        if s == "error":
            raise RuntimeError(f"env {i}:\n{r}")
        return r

    def reset(self, seeds):
        old = [i for i in range(len(seeds)) if self.p[i] is None or self.nr[i] >= self.a.recycle]
        if old: self.spawn(old)
        for c, s in zip(self.c, seeds): c.send(("reset", s))
        out = [self.recv(i) for i in range(len(seeds))]
        for i in range(len(seeds)): self.nr[i] += 1
        def rss(pid):
            try: return int(next(l for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")).split()[1]) / 1e6
            except Exception: return 0.0
        self.rss = [round(rss(q.pid), 2) for q in self.p if q] + [round(rss(os.getpid()), 2)]  # GB, trainer last
        return out

    def stop(self):  # frees the simulators' GPU memory; reset() starts them again
        for i in range(len(self.p)):
            if self.p[i] is None: continue
            try: self.c[i].send(("close", None))
            except Exception: pass
        for i in range(len(self.p)):
            if self.p[i] is None: continue
            self.p[i].join(20)
            if self.p[i].is_alive(): self.p[i].kill(); self.p[i].join(20)
            self.c[i].close(); self.c[i] = self.p[i] = None

    def step(self, ids, acts):
        for i, x in zip(ids, acts): self.c[i].send(("step", x))
        return [self.recv(i) for i in ids]

    def close(self):
        for c in self.c:
            try: c.send(("close", None))
            except Exception: pass


def main():
    a = get_args()
    t_start = time.time()
    res = {"args": vars(a)}
    envs = None
    if True:
        t = time.time(); envs = Envs(a); res["t_env_start"] = time.time() - t
        log(f"envs up {res['t_env_start']:.0f}s")
    import torch
    torch.load = functools.partial(torch.load, weights_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    sys.path.insert(0, os.environ["WAM_RUN"])
    from EfficientWAM.models import compact_wan as cw
    from EfficientWAM.models.wan_model import WanVideoModel
    from EfficientWAM import model_loader as ml
    from EfficientWAM.third_party.wan.utils.fm import FlowMatchScheduler

    def from_cfg(cls, config, device="cuda"):  # skip the 20 GB teacher; the RL checkpoint overwrites it
        arch = json.load(open(os.path.join(config.config_path, "config.json")))
        arch = {k: v for k, v in arch.items() if not k.startswith("_")}
        arch.update(config.to_wan_model_config())
        return cls(config=config, video_model=WanVideoModel(arch, config.vae_path, device, config.precision))
    cw.CompactWANModel.from_teacher_checkpoint = classmethod(from_cfg)
    ml.CompactWANModel = cw.CompactWANModel

    build_t5 = ml._build_t5_encoder
    ml._build_t5_encoder = lambda config, device: None  # training reads the text cache, prep builds it while the simulators are down
    t = time.time()
    rt = ml.build_runtime_from_config(ml.load_deploy_config(os.path.join(os.environ["WAM_RUN"], "cfg.yml")), device="cuda")
    model = rt.model
    model._start_latency_event = lambda *x, **k: None
    model._finish_latency_event = lambda *x, **k: None
    res["t_model_load"] = time.time() - t
    act_p = [(n, p) for n, p in model.named_parameters() if n.startswith("action_expert.")]
    vid_p = [(n, p) for n, p in model.named_parameters() if ".wan_model." in n]
    other = [n for n, p in model.named_parameters() if not n.startswith("action_expert.") and ".wan_model." not in n]
    nparam = lambda ps: sum(p.numel() for _, p in ps)
    res["n_action"], res["n_video"], res["n_other"] = nparam(act_p), nparam(vid_p), len(other)
    res["dtype_action"], res["dtype_video"] = str(act_p[0][1].dtype), str(vid_p[0][1].dtype)
    log(f"model {res['t_model_load']:.0f}s action={res['n_action']/1e6:.0f}M video={res['n_video']/1e6:.0f}M other={other[:3]}")
    log("gpu mem after load GB", torch.cuda.memory_allocated() / 1e9)

    K, KV = rt.num_inference_steps, len(rt.video_refresh_steps)
    assert rt.video_refresh_steps == (0, 1), rt.video_refresh_steps

    def sched(n):
        s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True); s.set_timesteps(n)
        return s.timesteps.cuda(), torch.cat([s.sigmas, torch.zeros(1)]).tolist()
    at, asig = sched(K); vt, vsig = sched(KV)
    fh, fw = [x // 16 for x in model.compact_wan.config.future_video_size]
    zshape = (48, rt.num_video_frames // 4, fh, fw)

    def mean_std(x, v, k, sig=None):
        s, sn = asig[k], asig[k + 1]
        if sig is not None: return x + (sn - s) * v, sig  # ReinFlow: Euler step plus learned noise
        x0, eps = x - s * v, x + (1 - s) * v
        std = max(a.eta * sn, a.smin)
        m = (1 - sn) * x0 + math.sqrt(max(sn * sn - std * std, 0.0)) * eps
        return m, std

    from torch.utils.checkpoint import checkpoint
    def run_step(fn, batch):
        joint = fn is model  # 1 = all steps, 2 = joint video-action steps only, 3 = cached action steps only
        if torch.is_grad_enabled() and (a.ckpt == 1 or (a.ckpt == 2 and joint) or (a.ckpt == 3 and not joint)):
            return checkpoint(fn, batch, use_reentrant=False, preserve_rng_state=False)
        return fn(batch)

    def velocities(cond, z, state, text, get_x, keep):
        """Run the 10-step chain. get_x(k, v) returns the next action latent."""
        B = cond.shape[0]
        x, vlat, cache, out = get_x(-1, None), z, None, []
        for k in range(K - (a.skip_last if keep else 0)):
            tk = at[k].expand(B).to(torch.float32)
            if k < KV:
                o = run_step(model, {"video_t": vt[k].to(torch.bfloat16).expand(B), "initial_state": state, "noisy_actions": x,
                                     "action_t": tk, "text_embeddings": text, "condition_latent": cond, "future_latent": vlat,
                                     "return_video_cache": True})
                cache = o["video_cache"]
                vlat = vlat + o["video_pred"] * (vsig[k + 1] - vsig[k])
            else:
                o = run_step(model.forward_action_with_video_cache, {"video_cache": cache, "initial_state": state,
                                                                     "noisy_actions": x, "action_t": tk})
            v = o["action_pred"].float()
            if keep: out.append(v)
            x = get_x(k, v)
        return out

    def logp_of(v, x, xn, k, sig=None):
        m, std = mean_std(x, v, k, sig)
        lstd = torch.log(std) if torch.is_tensor(std) else math.log(std)
        return (-((xn - m) ** 2) / (2 * std * std) - lstd - 0.5 * math.log(2 * math.pi)).sum((1, 2))

    # ReinFlow noise head: reads the features the action head's output layer reads (detached, so it is a separate
    # small network), bounded to [rf_smin, rf_smax] with Tanh; zero init = the middle of the range
    FEATS, CAPTURE, RF_STAT = [], [False], {}
    noise_head = None
    if a.algo == "reinflow":
        out_layer = model.action_expert.decoder.action_head
        noise_head = torch.nn.Linear(out_layer[0].in_features, 14).cuda().float()
        torch.nn.init.zeros_(noise_head.weight); torch.nn.init.zeros_(noise_head.bias)
        out_layer.register_forward_pre_hook(lambda mod, inp: FEATS.append(inp[0]) if CAPTURE[0] else None)
    def rf_sigma(f):
        trim = f.shape[1] - model.action_expert.config.num_registers
        h = torch.tanh(noise_head(f[:, 1:trim].detach().float()))
        return a.rf_smin + (a.rf_smax - a.rf_smin) * (h + 1) / 2

    text_cache = torch.load(a.text_cache) if os.path.exists(a.text_cache) else {}
    text_cache = {k: v.cuda() for k, v in text_cache.items()}
    def text_emb(s):
        for _ in range(120):  # the prep job may still be writing the cache
            if s in text_cache: break
            if a.mode != "prep" and os.path.exists(a.text_cache):
                for k, v in torch.load(a.text_cache).items(): text_cache.setdefault(k, v.cuda())
            if s not in text_cache: time.sleep(15)
        return text_cache[s]
    peak_gpu = [0.0]
    def watch():  # device-wide use, simulators included
        while True:
            f, t = torch.cuda.mem_get_info(); peak_gpu[0] = max(peak_gpu[0], (t - f) / 1e9); time.sleep(0.3)
    threading.Thread(target=watch, daemon=True).start()
    def gpu_peak():
        v = round(peak_gpu[0], 1); peak_gpu[0] = 0.0; return v

    @torch.no_grad()
    def act(obs, sde=True):
        B = len(obs)
        img = torch.from_numpy(np.stack([o["image"] for o in obs])).cuda().to(torch.bfloat16)
        cond = model.compact_wan.encode_video((img * 2 - 1).unsqueeze(2))
        cond = cond if torch.is_tensor(cond) else torch.stack(list(cond))
        state = rt.action_normalizer.normalize(torch.from_numpy(np.stack([o["state"] for o in obs])).cuda().float())
        text = [text_emb(o["instruction"]) for o in obs]
        z = torch.randn((B,) + zshape, device="cuda", dtype=torch.bfloat16)
        chain, lps = [], []
        def get_x(k, v):
            if k < 0:
                chain.append(torch.randn(B, rt.chunk_size, 14, device="cuda"))
            else:
                last = not sde or (a.skip_last and k == K - 1)
                sig = rf_sigma(FEATS[-1]) if noise_head is not None and not last else None
                m, std = mean_std(chain[-1], v, k, sig)
                if last: m = chain[-1] + (asig[k + 1] - asig[k]) * v
                chain.append(m if last else m + std * torch.randn_like(m))
                if not last: lps.append(logp_of(v, chain[-2], chain[-1], k, sig))
            return chain[-1]
        FEATS.clear(); CAPTURE[0] = noise_head is not None
        try: velocities(cond, z, state, text, get_x, False)
        finally: CAPTURE[0] = False; FEATS.clear()
        a_env = rt.action_normalizer.denormalize(chain[-1]).float().cpu().numpy()
        return a_env, dict(cond=cond.cpu(), z=z.cpu(), state=state.cpu(), chain=torch.stack(chain, 1).cpu(),
                           lp=torch.stack(lps, 1).cpu() if lps else None, text=[o["instruction"] for o in obs])

    FRAME_EVERY = rt.chunk_size // rt.num_video_frames  # 16 actions, 8 future frames: one frame after every 2nd action
    FSZ = tuple(model.compact_wan.config.future_video_size)
    import torch.nn.functional as F

    @torch.no_grad()
    def future_latent(cond_img, frames):
        """SFT target, built as Efficient-WAM's dataset packer does: [condition frame, 8 future frames] resized to the
        low-resolution future size (bilinear, antialiased), VAE-encoded together, condition latent frame dropped.
        cond_img: (B, 3, H, W) float in [0, 1]; frames: (B, 8, 3, H, W) uint8. Returns (B, 48, 2, h, w) bf16."""
        x = torch.cat([cond_img.float().unsqueeze(1), frames.float() / 255.0], 1)
        B, T = x.shape[:2]
        x = F.interpolate(x.flatten(0, 1), size=FSZ, mode="bilinear", align_corners=False, antialias=True)
        x = (x.view(B, T, 3, *FSZ) * 2.0 - 1.0).permute(0, 2, 1, 3, 4).to(torch.bfloat16)
        lat = model.compact_wan.encode_video(x)
        lat = lat if torch.is_tensor(lat) else torch.stack(list(lat))
        return lat[:, :, 1:].contiguous()

    def rollout(specs, sde=True, collect=True, rec=None):
        """specs: one (task, step limit, seed, instruction type) per env. Returns stats, chunk data, trajectory index of every chunk, success."""
        r = dict(t_reset=0., t_policy=0., t_env=0., t_vae=0.)
        t = time.time(); rs = envs.reset(specs); r["t_reset"] = time.time() - t
        obs = {i: x["obs"] for i, x in enumerate(rs)}
        if rec is not None:  # record mode: the policy's composite camera image, at reset and after every rec_every-th action
            for i, x in enumerate(rs):
                rec["frames"][i] = [np.round(x["obs"]["image"] * 255).astype(np.uint8)[None]]; rec["instr"][i] = x["obs"]["instruction"]
        succ, data, traj = np.zeros(len(specs)), [], []
        lim, n = math.ceil(max(x[1] for x in specs) / rt.chunk_size) + 1, 0
        while obs and n < lim:
            ids = sorted(obs)
            frames = collect and a.sft and frame_rng.random_sample() < a.sft_frame_frac
            torch.cuda.synchronize(); t = time.time()
            acts, d = act([obs[i] for i in ids], sde); torch.cuda.synchronize(); r["t_policy"] += time.time() - t
            if collect: data.append(d); traj += ids
            step_args = [(x, FRAME_EVERY) for x in acts] if frames else [(x, a.rec_every) for x in acts] if rec is not None else list(acts)
            t = time.time(); out = envs.step(ids, step_args); r["t_env"] += time.time() - t
            if rec is not None:
                for i, o in zip(ids, out): rec["frames"][i].append(o["frames"]); rec["n_chunk"][i] = n + 1
            if frames:
                t = time.time()
                cimg = torch.from_numpy(np.stack([obs[i]["image"] for i in ids])).cuda()
                fr = torch.from_numpy(np.stack([o["frames"] for o in out])).cuda()
                d["fut"] = future_latent(cimg, fr).cpu(); torch.cuda.synchronize(); r["t_vae"] += time.time() - t
            elif collect and a.sft:
                d["fut"] = torch.zeros((len(ids),) + zshape, dtype=torch.bfloat16)
            if collect and a.sft: d["has_fut"] = torch.full((len(ids),), bool(frames))
            obs = {}
            for i, o in zip(ids, out):
                if o["done"]: succ[i] = o["success"]
                else: obs[i] = o["obs"]
            n += 1
        r["rounds"] = n; r["instruction"] = rs[0]["obs"]["instruction"]; r["real_seed"] = [x["seed"] for x in rs]
        b = None
        if collect:
            b = {k: torch.cat([d[k] for d in data]) for k in KEYS}
            b["text"] = sum([d["text"] for d in data], [])
        return r, b, np.array(traj), succ
    KEYS = ("cond", "z", "state", "chain", "lp") + (("fut", "has_fut") if a.sft else ())
    frame_rng = np.random.RandomState(7919 + a.rng)  # separate from the torch RNG: rendering frames changes no rollout

    def chunk_logp(b, idx):
        chain = b["chain"][idx].cuda()
        FEATS.clear(); CAPTURE[0] = noise_head is not None
        try:
            vs = velocities(b["cond"][idx].cuda(), b["z"][idx].cuda(), b["state"][idx].cuda(),
                            [text_emb(b["text"][i]) for i in idx], lambda k, v: chain[:, k + 1], True)
            sigs = [rf_sigma(FEATS[k]) for k in range(len(vs))] if noise_head is not None else [None] * len(vs)
        finally: CAPTURE[0] = False; FEATS.clear()
        if noise_head is not None:
            RF_STAT["logstd"] = torch.stack([torch.log(x).mean() for x in sigs]).mean()
            RF_STAT["sigma"] = float(torch.stack([x.mean() for x in sigs]).mean())
        return torch.stack([logp_of(v, chain[:, k], chain[:, k + 1], k, sg) for k, (v, sg) in enumerate(zip(vs, sigs))], 1)

    LIM = dict(handover_mic=600, stack_blocks_three=1200, blocks_ranking_size=1200, handover_block=800)  # RoboTwin step limits
    rl = json.load(open(os.environ["SEEDS"]))
    def seeds_of(task):
        """RLinf's expert-checked seeds where they exist, plain spaced seeds otherwise (spacing leaves room for unstable-scene retries)."""
        if task in rl:
            x = [int(v) for v in rl[task]["success_seeds"]]
            return x[:a.n_train_seeds], x[-100:][:a.n_eval]
        return [100000 + 20 * i for i in range(a.n_train_seeds)], [200000 + 20 * i for i in range(a.n_eval)]
    train_tasks, eval_tasks = a.train_tasks.split(","), a.eval_tasks.split(",")
    SEEDS = {t: seeds_of(t) for t in set(train_tasks + eval_tasks)}
    for t, (x, y) in SEEDS.items(): assert not set(x) & set(y), t

    def evaluate(tasks, tag=""):
        out = {}
        for tk in tasks:
            ev, succ, tr = SEEDS[tk][1], [], dict(t_reset=0., t_policy=0., t_env=0., rounds=0)
            sf = os.path.join(a.ckpt_dir, f"skip_eval_{tk}.json")  # batch starts that hang on this GPU: run the other batches into their own file, no final result
            if os.path.exists(sf):
                skip, rf = json.load(open(sf)), os.path.join(a.ckpt_dir, f"rest_eval_{tk}_{tag}.json")
                rest = json.load(open(rf)) if os.path.exists(rf) else {}
                for s in range(0, len(ev), a.n_env):
                    if s in skip or str(s) in rest: continue
                    torch.manual_seed(10_000 + s)
                    rest[str(s)] = rollout([(tk, LIM[tk], x, "unseen") for x in ev[s:s + a.n_env]], sde=False, collect=False)[3].tolist()
                    write_json(rest, rf); log(f"  rest eval {tk} batch {s} {sum(rest[str(s)])}/{a.n_env}")
                continue
            pf = os.path.join(a.ckpt_dir, f"partial_eval_{tk}_{tag}.json")  # finished batches survive a preemption
            if tag and os.path.exists(pf): succ = json.load(open(pf)); log(f"  eval {tk} continues at {len(succ)}")
            for s in range(len(succ), len(ev), a.n_env):
                torch.manual_seed(10_000 + s)  # same initial noise for every checkpoint
                r, _, _, sc = rollout([(tk, LIM[tk], x, "unseen") for x in ev[s:s + a.n_env]], sde=False, collect=False); succ += sc.tolist()
                for k in tr: tr[k] += r[k]
                if tag: write_json(succ, pf)
                log(f"  eval {tk} {len(succ)}/{len(ev)} success {np.mean(succ):.3f} rss GB {envs.rss}")
            out[tk] = dict(n=len(ev), success=float(np.mean(succ)), per_seed=succ, exec=a.exec, **tr)
        return out

    def save():
        res["elapsed"] = time.time() - t_start
        try:
            tmp = a.out + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, a.out)
        except OSError as e: log("result file not written:", e)

    if a.mode == "prep":
        seedf = a.text_cache + ".instr.json"  # "task seed type" -> instruction
        instr = json.load(open(seedf)) if os.path.exists(seedf) else {}
        want = [(t, LIM[t], v, "seen") for t in train_tasks for v in SEEDS[t][0]] + [(t, LIM[t], v, "unseen") for t in eval_tasks for v in SEEDS[t][1]]
        todo = [w for w in want if f"{w[0]} {w[2]} {w[3]}" not in instr]
        for s in range(0, len(todo), a.n_env):
            batch = todo[s:s + a.n_env]; t = time.time()
            for w, x in zip(batch, envs.reset(batch)): instr[f"{w[0]} {w[2]} {w[3]}"] = x["obs"]["instruction"]
            json.dump(instr, open(seedf + ".tmp", "w")); os.replace(seedf + ".tmp", seedf)
            log(f"prep seeds {len(want) - len(todo) + s + len(batch)}/{len(want)} {time.time() - t:.0f}s rss GB {envs.rss} gpu peak {gpu_peak()}")
        missing = sorted(set(instr.values()) - set(text_cache))
        if missing:
            envs.close(); [q.join(30) for q in envs.p]
            t5 = build_t5(ml.load_deploy_config(os.path.join(os.environ["WAM_RUN"], "cfg.yml")), "cuda")
            with torch.no_grad():
                for x in missing: text_cache[x] = t5([rt.scene_prefix + x], "cuda")[0].to(torch.bfloat16)
            del t5; import gc; gc.collect(); torch.cuda.empty_cache()
            tmp = a.text_cache + ".tmp"; torch.save({k: v.cpu() for k, v in text_cache.items()}, tmp); os.replace(tmp, a.text_cache)
            log(f"encoded {len(missing)} instructions, cache {len(text_cache)}")
            envs = Envs(a)
        bcf = os.path.join(a.ckpt_dir, f"bc_eval_{a.exec}.json")
        bc_res = json.load(open(bcf)) if os.path.exists(bcf) else {}
        os.makedirs(a.ckpt_dir, exist_ok=True)
        for tk in eval_tasks:
            if tk in bc_res and bc_res[tk]["n"] >= a.n_eval: continue
            bc_res.update(evaluate([tk])); write_json(bc_res, bcf)
            log(f"BC eval {tk} {bc_res[tk]['success']:.3f} env {bc_res[tk]['t_env']:.0f}s policy {bc_res[tk]['t_policy']:.0f}s reset {bc_res[tk]['t_reset']:.0f}s rounds {bc_res[tk]['rounds']}")
        res["bc_eval"] = bc_res; save(); envs.close(); log("ALL_DONE"); return

    if a.mode == "record":
        import imageio.v2 as iio
        spec = json.load(open(a.record)); os.makedirs(a.rec_dir, exist_ok=True)
        P = dict(model.named_parameters())
        base = {n: p.detach().to("cpu", copy=True) for n, p in act_p + vid_p}  # BC weights, restored before each checkpoint
        mf = os.path.join(a.rec_dir, "manifest.json"); man = json.load(open(mf)) if os.path.exists(mf) else {}
        for label, ck in spec["ckpts"]:
            with torch.no_grad():
                for n, v in base.items(): P[n].copy_(v)
                if ck != "bc":  # the trained parameters, as push() sets them for the final evaluation
                    c = torch.load(ck, map_location="cpu")
                    for n, v in zip(c["names"], c["masters"]): P[n].copy_(v.to(P[n].device))
                    del c
            sub = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
            while "__" in sub: sub = sub.replace("__", "_")
            os.makedirs(os.path.join(a.rec_dir, sub), exist_ok=True)
            for tk, s in spec["batches"]:
                key = f"{label} {tk} {s}"
                if key in man: continue
                ev = SEEDS[tk][1][s:s + a.n_env]
                rec = dict(frames={}, instr={}, n_chunk={})
                torch.manual_seed(10_000 + s)  # as evaluate()
                r, _, _, sc = rollout([(tk, LIM[tk], x, "unseen") for x in ev], sde=False, collect=False, rec=rec)
                for i, x in enumerate(ev):
                    fr = np.concatenate(rec["frames"][i]).transpose(0, 2, 3, 1)
                    w = iio.get_writer(os.path.join(a.rec_dir, sub, f"{tk}_s{x}.mp4"), fps=a.rec_fps, codec="libx264",
                                       quality=None, ffmpeg_params=["-crf", "16", "-pix_fmt", "yuv420p"], macro_block_size=16)
                    for f in fr: w.append_data(f)
                    w.close()
                man[key] = dict(label=label, dir=sub, ckpt=ck, task=tk, batch=s, seeds=[int(x) for x in ev], success=[bool(v) for v in sc],
                                instruction=[rec["instr"][i] for i in range(len(ev))], n_chunk=[rec["n_chunk"].get(i, 0) for i in range(len(ev))],
                                real_seed=r["real_seed"])
                write_json(man, mf); log(f"recorded {key}: {int(sc.sum())}/{len(ev)}")
        envs.close(); log("ALL_DONE"); return

    # RL trains rl_names, SFT trains sft_names. In sft_rl the two sets are disjoint (action expert / video model) and
    # each phase freezes the other set: video tokens attend to action tokens, so without that the SFT loss would also
    # move the action expert, and the RL loss the video model (through the two joint denoising steps).
    rl_names = {n for n, _ in (act_p if a.mode in ("action", "both", "sft_rl") else []) + (vid_p if a.mode in ("video", "both") else [])}
    sft_names = {n for n, _ in vid_p} if a.sft else set()
    train = [(n, p) for n, p in act_p + vid_p if n in rl_names | sft_names]
    res["n_train"] = nparam(train)
    masters = [p.detach().float().clone().requires_grad_(True) for _, p in train]  # fp32 copies: bf16 weights would lose small updates
    M = {n: m for (n, _), m in zip(train, masters)}
    rl_pairs = [(M[n], p) for n, p in train if n in rl_names]
    sft_pairs = [(M[n], p) for n, p in train if n in sft_names]
    vid_names = {n for n, _ in vid_p}
    groups = [{"params": [M[n] for n, _ in train if n in rl_names and n not in vid_names], "lr": a.lr},
              {"params": [M[n] for n, _ in train if n in rl_names and n in vid_names], "lr": a.video_lr if a.video_lr is not None else a.lr}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.0, betas=(0.9, 0.95)) if rl_pairs else None
    opt_sft = torch.optim.AdamW([m for m, _ in sft_pairs], lr=a.sft_lr, weight_decay=0.0, betas=(0.9, 0.95)) if sft_pairs else None
    opt_rf = torch.optim.AdamW(noise_head.parameters(), lr=a.rf_lr, weight_decay=0.0, betas=(0.9, 0.95)) if noise_head is not None else None
    opts = [o for o in (opt, opt_sft, opt_rf) if o is not None]
    def trainable(pairs):
        on = {id(p) for _, p in pairs}
        for _, p in act_p + vid_p: p.requires_grad_(id(p) in on)
    trainable(rl_pairs or sft_pairs)
    bc_masters = None
    os.makedirs(a.ckpt_dir, exist_ok=True)
    latest = os.path.join(a.ckpt_dir, "latest.pt")
    start, res["iters"], res["evals"] = 0, [], {}

    def push():  # masters -> the weights the model computes with
        with torch.no_grad():
            for m, (_, p) in zip(masters, train): p.copy_(m)
    def save_ckpt(it, path):
        """Verified before it replaces the previous checkpoint: a full disk (quota) must not destroy the old one."""
        tmp = path + ".tmp"
        want = sum(m.numel() for m in masters) * 4
        for k in range(4):
            try:
                torch.save(dict(it=it, names=[n for n, _ in train], masters=[m.detach().cpu() for m in masters], iters=res["iters"], evals=res["evals"],
                                **({"noise_head": noise_head.state_dict()} if noise_head is not None else {})), tmp)
                with open(tmp, "rb") as f: os.fsync(f.fileno())
                ok = os.path.getsize(tmp) > want and zipfile.is_zipfile(tmp)
                if ok:
                    with zipfile.ZipFile(tmp) as z: ok = len(z.namelist()) > len(masters)
            except Exception as e:
                ok = False; log("checkpoint failed:", repr(e)[:200])
            if ok:
                os.replace(tmp, path); return True
            log(f"checkpoint {it} incomplete, keeping the previous one (try {k})")
            try: os.remove(tmp)
            except OSError: pass
            time.sleep(60)
        return False
    if os.path.exists(latest) and not zipfile.is_zipfile(latest): log("ignoring a corrupt checkpoint, starting over")
    elif os.path.exists(latest):  # a preempted run continues; Adam moments start again
        c = torch.load(latest, map_location="cpu")
        assert c["names"] == [n for n, _ in train]
        with torch.no_grad():
            for m, v in zip(masters, c["masters"]): m.copy_(v.to(m.device))
        push(); start, res["iters"], res["evals"] = c["it"], c["iters"], c["evals"]
        if noise_head is not None: noise_head.load_state_dict(c["noise_head"])
        log("resumed at iteration", start); del c

    def move(dev):
        for m in masters: m.data = m.data.to(dev)
        for op in opts:
            for st in op.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v) and v.dim() > 0: st[k] = v.to(dev)
        torch.cuda.empty_cache()
    big = a.mode in ("video", "both", "sft", "sft_rl"); park = big and a.park

    def update(b, adv, idx_all, rng):
        trainable(rl_pairs)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        perm = rng.permutation(idx_all)
        micros = [perm[k:k + a.micro].tolist() for k in range(0, len(perm), a.micro)]
        o = {}
        if a.recompute:
            with torch.no_grad(): olds = [chunk_logp(b, m) for m in micros]
            dr = torch.cat([ol - b["lp"][m].cuda() for ol, m in zip(olds, micros)])
            o["rollout_vs_recompute"] = float((dr.exp() - 1).abs().mean())
        else: olds = [b["lp"][m].cuda() for m in micros]  # bf16 rollout and training forward agree to about 1% in the ratio
        if a.algo == "fpo":  # the same (tau, eps) for the old and the new loss; old = the rollout weights, before any step
            gen = torch.Generator(device="cuda"); gen.manual_seed(int(rng.randint(2 ** 31)))
            mc = [(torch.randint(0, len(at_tr), (len(m), a.fpo_n), device="cuda", generator=gen),
                   torch.randn(len(m), a.fpo_n, rt.chunk_size, 14, device="cuda", generator=gen)) for m in micros]
            with torch.no_grad(): olds = [fpo_loss(b, m, *mc[j]) for j, m in enumerate(micros)]
        clip = {"grpo": a.clip, "reinflow": a.rf_clip, "fpo": a.fpo_clip}[a.algo]
        torch.cuda.synchronize(); o["t_recompute"] = time.time() - t
        acc, t = max(1, a.mb // a.micro), time.time()
        gn, kls, clipf = [], [], []
        for s in range(0, len(micros), acc):
            group = micros[s:s + acc]; n_tot = sum(len(m) for m in group); kl = cf = 0.0
            for q, idx in enumerate(group):
                ad = torch.tensor(adv[idx], device="cuda", dtype=torch.float32)[:, None]
                if a.algo == "fpo":
                    lr = olds[s + q] - fpo_loss(b, idx, *mc[s + q])  # (B, fpo_n): one ratio per Monte Carlo sample
                    if a.fpo_ratio == "chunk": lr = lr.mean(1, keepdim=True)  # FPO: one ratio per chunk
                    lr_kl = lr
                else:
                    lr = chunk_logp(b, idx) - olds[s + q]; lr_kl = lr  # (B, steps)
                    if a.algo == "reinflow" and a.rf_ratio == "joint": lr = lr.sum(1, keepdim=True)  # joint ratio over the chain
                if s + q == 0: o["ratio0_err"] = float(lr.detach().abs().mean())  # |log ratio| before any step: numerical noise only
                lr = lr.clamp(-20, 20)  # no float overflow without a KL stop; samples this far out drop from the gradient
                lr_kl = lr_kl.clamp(-20, 20)
                ratio, rk = lr.exp(), lr_kl.exp()
                obj = torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad)
                if a.dual_clip: obj = torch.where(ad < 0, torch.max(obj, a.dual_clip * ad), obj)
                loss = -obj.mean()
                if a.algo == "reinflow" and a.rf_ent: loss = loss - a.rf_ent * RF_STAT["logstd"]
                (loss * len(idx) / n_tot).backward()
                kl += float((rk - 1 - lr_kl).mean().detach()) * len(idx) / n_tot  # per denoising step for grpo/reinflow
                cf += float(((ratio - 1).abs() > clip).float().mean()) * len(idx) / n_tot
            kls.append(kl); clipf.append(cf)
            if kl > a.max_kl:
                model.zero_grad(set_to_none=True); o["kl_stop"] = s // acc
                if opt_rf: opt_rf.zero_grad(set_to_none=True)
                break
            for m, p in rl_pairs:
                m.grad = None if p.grad is None else p.grad.float()
                p.grad = None
            g = float(torch.nn.utils.clip_grad_norm_([m for m, _ in rl_pairs], 1.0)); gn.append(g)
            if not math.isfinite(g): raise RuntimeError("non-finite gradient")
            opt.step(); push()
            for m in masters: m.grad = None
            if opt_rf:
                o["rf_grad_norm"] = float(torch.nn.utils.clip_grad_norm_(noise_head.parameters(), 1.0))
                opt_rf.step(); opt_rf.zero_grad(set_to_none=True); o["rf_sigma"] = RF_STAT.get("sigma")
        torch.cuda.synchronize()
        o.update(t_update=time.time() - t, peak_gb=torch.cuda.max_memory_allocated() / 1e9, n_chunk=len(perm), n_step=len(gn),
                 grad_norm=float(np.mean(gn)) if gn else 0.0, kl=kls[:1] + kls[-1:] + [float(np.max(kls))], clip_frac=float(np.mean(clipf)))
        return o

    def train_sched():  # Efficient-WAM's training schedulers: 1000 steps, shift 5, for both video and action
        s = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True); s.set_timesteps(num_inference_steps=1000, training=True)
        return s.timesteps.cuda(), s.sigmas.cuda()
    vt_tr, vs_tr = train_sched(); at_tr, as_tr = train_sched()

    def fpo_loss(b, idx, ti, eps):
        """FPO: mean over Monte Carlo (tau, eps) of the flow-matching loss of the executed chunk a = chain[-1],
        ||v(a_tau, tau) - (eps - a)||^2 (this model's velocity convention). The velocity at tau uses the video cache of
        the policy's second (last) joint video-action step, recomputed from the stored rollout chain: the cache that
        8 of the 10 inference steps read. Gradient reaches the video model through that cache (both mode)."""
        B = len(idx); chain = b["chain"][idx].cuda(); a0 = chain[:, -1]
        cond, state, vlat = b["cond"][idx].cuda(), b["state"][idx].cuda(), b["z"][idx].cuda()
        text = [text_emb(b["text"][i]) for i in idx]
        for k in range(KV):
            o = run_step(model, {"video_t": vt[k].to(torch.bfloat16).expand(B), "initial_state": state, "noisy_actions": chain[:, k],
                                 "action_t": at[k].expand(B).to(torch.float32), "text_embeddings": text, "condition_latent": cond,
                                 "future_latent": vlat, "return_video_cache": True})
            cache = o["video_cache"]; vlat = vlat + o["video_pred"] * (vsig[k + 1] - vsig[k])
        ls = []
        for i in range(ti.shape[1]):
            sg, e = as_tr[ti[:, i]].float().view(B, 1, 1), eps[:, i]
            v = run_step(model.forward_action_with_video_cache, {"video_cache": cache, "initial_state": state,
                         "noisy_actions": a0 * (1 - sg) + e * sg, "action_t": at_tr[ti[:, i]].float()})["action_pred"].float()
            ls.append(((v - (e - a0)) ** 2).sum((1, 2)))
        return torch.stack(ls, 1)  # (B, fpo_n)

    def sft_loss(b, idx):
        """Video flow-matching loss of Efficient-WAM training (train/video_action_trainer.py), on rollout data: predict
        the velocity (noise - clean) of the noised future latents. The action input is the executed chunk, noised at
        an independent random time, as in training (the video tokens attend to the action tokens)."""
        B = len(idx)
        clean = b["fut"][idx].cuda()
        tv = torch.randint(0, len(vt_tr), (B,), device="cuda")
        sig = vs_tr[tv].to(clean.dtype).view(B, 1, 1, 1, 1)
        noise = torch.randn_like(clean)
        noisy, target = clean * (1 - sig) + noise * sig, noise - clean
        act0 = b["chain"][idx][:, -1].cuda()
        ta = torch.randint(0, len(at_tr), (B,), device="cuda")
        asg = as_tr[ta].float().view(B, 1, 1)
        noisy_a = act0 * (1 - asg) + torch.randn_like(act0) * asg
        o = run_step(model, {"video_t": vt_tr[tv].to(torch.bfloat16), "initial_state": b["state"][idx].cuda(), "noisy_actions": noisy_a,
                             "action_t": at_tr[ta].float(), "text_embeddings": [text_emb(b["text"][i]) for i in idx],
                             "condition_latent": b["cond"][idx].cuda(), "future_latent": noisy})
        return F.mse_loss(o["video_pred"].float(), target.float())

    def sft_update(b, idx_all, rng):
        trainable(sft_pairs)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        gn, losses = [], []
        for _ in range(a.sft_epochs):
            perm = rng.permutation(idx_all)
            for s in range(0, len(perm) - a.mb + 1, a.mb):  # full mini-batches only
                mbi, tot = perm[s:s + a.mb], 0.0
                for q in range(0, a.mb, a.sft_micro):
                    idx = mbi[q:q + a.sft_micro].tolist()
                    loss = sft_loss(b, idx); (loss * len(idx) / a.mb).backward(); tot += float(loss.detach()) * len(idx) / a.mb
                losses.append(tot)
                for m, p in sft_pairs:
                    m.grad = None if p.grad is None else p.grad.float()
                    p.grad = None
                model.zero_grad(set_to_none=True)
                g = float(torch.nn.utils.clip_grad_norm_([m for m, _ in sft_pairs], 1.0)); gn.append(g)
                if not math.isfinite(g): raise RuntimeError("non-finite SFT gradient")
                opt_sft.step(); push()
                for m, _ in sft_pairs: m.grad = None
        torch.cuda.synchronize()
        # sft_loss_first is measured on this iteration's fresh rollouts before any step on them: a held-out estimate
        return dict(t_sft=time.time() - t, sft_peak_gb=torch.cuda.max_memory_allocated() / 1e9, sft_steps=len(gn), sft_chunks=len(idx_all),
                    sft_loss_first=losses[0] if losses else None, sft_loss=float(np.mean(losses)) if losses else None,
                    sft_loss_last=losses[-1] if losses else None, sft_grad_norm=float(np.mean(gn)) if gn else 0.0)

    def run_eval():
        if park: move("cpu")
        torch.cuda.empty_cache()
        f = os.path.join(a.ckpt_dir, "final_eval.json"); done = json.load(open(f)) if os.path.exists(f) else {}
        for tk in eval_tasks:
            if tk in done: continue
            done.update(evaluate([tk], f"it{a.iters}")); write_json(done, f)
            if tk not in done: continue
            log(f"FINAL EVAL {tk} {done[tk]['success']:.3f} (n={done[tk]['n']})")
        res["evals"]["final"] = done; save()

    valf = os.path.join(a.ckpt_dir, "val.json"); val = json.load(open(valf)) if os.path.exists(valf) else {}
    def validate(it):
        if park: move("cpu")
        torch.cuda.empty_cache(); r = {}
        for tk in train_tasks:
            sd, succ = SEEDS[tk][0][:a.val_n], []
            for s in range(0, len(sd), a.n_env):
                torch.manual_seed(20_000 + s)
                succ += rollout([(tk, LIM[tk], x, "seen") for x in sd[s:s + a.n_env]], sde=False, collect=False)[3].tolist()
            r[tk] = succ
        val[str(it)] = r; write_json(val, valf)
        log("VAL", it, {k: round(float(np.mean(v)), 3) for k, v in r.items()})
    def converged(it):
        sc = [float(np.mean([np.mean(v) for v in val[k].values()])) for k in sorted(val, key=int)]
        return it >= a.min_iters and len(sc) > a.patience and max(sc[-a.patience:]) <= max(sc[:-a.patience])

    for it in range(start, a.iters + 1):
        if a.val_every and it % a.val_every == 0:
            if str(it) not in val: validate(it)
            if converged(it): log("CONVERGED at iteration", it); break
        if it == a.iters: break
        t0 = time.time(); rng = np.random.RandomState(1000 * (a.rng + 1) + it); torch.manual_seed(1000 * (a.rng + 1) + it)
        seeds = [(t, SEEDS[t][0][(a.seed_offset + it * a.groups_per_task + j) % len(SEEDS[t][0])]) for j in range(a.groups_per_task) for t in train_tasks]
        roll, parts, advs, succs, csucc = [], [], [], [], []
        if park: move("cpu")
        torch.cuda.empty_cache()
        for tk, sd in seeds:
            r, b, traj, succ = rollout([(tk, LIM[tk], sd, "seen")] * a.n_env)
            roll.append(r); succs.append(succ)
            av = (succ - succ.mean()) / (succ.std() + 1e-6) if succ.std() > 0 else np.zeros(a.n_env)
            parts.append(b); advs.append(av[traj]); csucc.append(succ[traj])
        b = {k: torch.cat([p[k] for p in parts]) for k in KEYS}
        b["text"] = sum([p["text"] for p in parts], [])
        adv = np.concatenate(advs); use = np.nonzero(adv)[0]  # groups that all succeed or all fail carry no signal
        n_used_all = len(use)
        if len(use) > a.max_chunks: use = rng.choice(use, a.max_chunks, replace=False)
        o = dict(it=it, n_signal_chunk=n_used_all, seeds=seeds, success=[float(x.mean()) for x in succs], t_rollout=time.time() - t0, n_total_chunk=len(adv),
                 rss=envs.rss, t_reset=sum(x["t_reset"] for x in roll), t_policy=sum(x["t_policy"] for x in roll), t_env=sum(x["t_env"] for x in roll),
                 t_vae=sum(x["t_vae"] for x in roll))
        o["gpu_peak_rollout"] = gpu_peak()
        if big: envs.stop()
        if park: move("cuda")
        if a.rl:
            if len(use) >= a.mb: o.update(update(b, adv, use, rng))
            else: o["skipped"] = True
        if a.sft:  # after the RL step, so RL's importance ratios use the video model the rollouts were made with
            ok = b["has_fut"].numpy() & (np.concatenate(csucc) > 0 if a.sft_data == "success" else True)
            sidx = np.nonzero(ok)[0]
            if len(sidx) > a.max_chunks: sidx = rng.choice(sidx, a.max_chunks, replace=False)
            if len(sidx) >= a.mb: o.update(sft_update(b, sidx, rng))
            else: o["sft_skipped"] = True
        o["gpu_peak_update"] = gpu_peak()
        del b, parts
        res["iters"].append(o); save()
        log("ITER", it, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != "seeds"})
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters: save_ckpt(it + 1, latest)
        if a.iters_cap and it + 1 - start >= a.iters_cap:
            envs.close(); save(); log("ITERS_CAP reached, no final evaluation"); return
    run_eval()
    envs.close(); save(); log("ALL_DONE", f"{time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
