"""Encode every instruction stack_blocks_three can produce (all templates x block sides) into the shared text cache."""
import functools, itertools, os, sys, torch
sys.path.insert(0, os.environ["WAM_RUN"]); sys.path.insert(0, os.environ["ROBOTWIN_ROOT"])
torch.load = functools.partial(torch.load, weights_only=True)
from EfficientWAM import model_loader as ml
from description.utils.generate_episode_instructions import filter_instructions, replace_placeholders, load_task_instructions

P = os.path.join(os.environ["WAM_ROOT"], "ckpt/text_all.pt")
PREFIX = ("The whole scene is in a realistic, industrial art style with three views: "
          "a fixed rear camera, a movable left arm camera, and a movable right arm camera. "
          "The aloha robot is currently performing the following task: ")
d = load_task_instructions("stack_blocks_three")
want = set()
for a, b, c in itertools.product(("left", "right"), repeat=3):
    ep = {"{A}": "red block", "{B}": "green block", "{C}": "blue block", "{a}": a, "{b}": b, "{c}": c}
    for kind in ("seen", "unseen"):
        for t in filter_instructions(d.get(kind, []), ep): want.add(replace_placeholders(t, ep))
cache = torch.load(P)
cached = [s for s in want if s in cache]; missing = sorted(want - set(cache))
print("possible", len(want), "cached", len(cached), "missing", len(missing), flush=True)
cfg = ml.load_deploy_config(os.path.join(os.environ["WAM_RUN"], "cfg.yml"))
t5 = ml._build_t5_encoder(cfg, "cuda")
with torch.no_grad():
    enc = lambda s: t5([PREFIX + s], "cuda")[0].to(torch.bfloat16).cpu()
    for s in sorted(cached)[:3]:  # the prefix and encoder must reproduce what prep stored
        x = enc(s); print("check", tuple(x.shape), tuple(cache[s].shape), "equal", torch.equal(x, cache[s]), "max diff", (x.float() - cache[s].float()).abs().max().item(), flush=True)
    new = {s: enc(s) for s in missing}
cache = torch.load(P)  # reread in case another writer touched it
for k, v in new.items(): cache.setdefault(k, v)
torch.save(cache, P + ".tmp2"); os.replace(P + ".tmp2", P)
print("saved", len(cache), "entries, added", len(new), flush=True)
