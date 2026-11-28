# Video SFT and SFT + RL (branch `rsonker/sft-rl`)

This branch adds two training modes to `src/train.py`, next to the existing `action`, `video` and `both`:

| Method | `--mode` | What is trained |
|---|---|---|
| 1. RL on the action head | `action` | GRPO on the action expert (unchanged) |
| 2. Video next-state prediction (SFT) | `sft` | Video model only, flow-matching loss on the frames the simulator actually produced; no RL |
| 3a. Video SFT + RL on the action head | `sft_rl` | Each iteration: GRPO on the action expert (video frozen), then SFT on the video model (action frozen) |
| 3b. RL with gradients into the video expert | `both` | GRPO on both (unchanged; needs `kv_grad.patch`) |

`prep` (text cache + BC evaluation) must run first, as before.

## How SFT works

- **Targets.** During rollouts the simulator also returns the policy's composite camera image after actions 2, 4, ..., 16 of each 16-action chunk: the 8 future frames Efficient-WAM's video model predicts. They are resized to the model's future-video size and encoded with the Wan VAE (`future_latent` in `train.py`).
- **Loss.** Efficient-WAM's own video loss: noise the clean future latent at a random flow-matching time (1000-step scheduler, shift 5), predict `noise - clean`, MSE. The action input is the executed chunk, noised at an independent time, as in Efficient-WAM training.
- **Optimizer.** Separate AdamW for the video model (`--sft_lr`, default 1e-5, the Efficient-WAM stage-3 video lr; not tuned here), grad clip 1.0, mini-batch `--mb` (16), micro-batch `--sft_micro` (8).
- **Isolation in `sft_rl`.** Video tokens attend to action tokens, so each update freezes the other part; the RL loss never touches video weights and the SFT loss never touches action weights.
- **Frames do not change the episodes.** Rendering a frame does not step physics; with the same seed, outcomes are identical with and without frame capture (checked).

## New flags

| Flag | Default | Meaning |
|---|---|---|
| `--sft_lr` | 1e-5 | video SFT learning rate |
| `--sft_data` | `all` | `all` rollouts, or `success` = successful episodes only |
| `--sft_epochs` | 1 | passes over the (at most `--max_chunks`) SFT chunks per iteration |
| `--sft_micro` | 8 | SFT micro-batch |
| `--sft_frame_frac` | 0.5 | fraction of rollout rounds that render the 8 future frames (see Cost) |
| `--iters_cap` | 0 | debug: stop after N iterations, skip the final evaluation |
| `--seed_offset` | 0 | debug: start the training-seed schedule at this index |

SFT needs `--exec official` (the default).

## Cost

RoboTwin's randomized scenes are ray-traced; each extra frame costs about 3 s per simulator on a GH200. Capturing frames in every round makes rollouts about 6x slower; with `--sft_frame_frac 0.5` (half the rounds) about 3.5x. Lower it to trade SFT data for speed. RL-only modes are unaffected (no frames are rendered).

## Running on an x86 A6000 machine (original setup)

Same as the main README's *Reproduce*, with the new modes:

```bash
export WAM_ROOT=/path/to/wam && mkdir -p $WAM_ROOT/run $WAM_ROOT/logs
git clone -b rsonker/sft-rl https://github.com/WentseChen/wam-rl-16824.git && cd wam-rl-16824
git clone https://github.com/jiajun613/Efficient-WAM && git -C Efficient-WAM checkout 5851bae
patch -p1 -d Efficient-WAM/inference/robotwin/EfficientWAM < kv_grad.patch
cp -r Efficient-WAM/inference/robotwin/EfficientWAM src/* $WAM_ROOT/run/ && cp req.txt $WAM_ROOT/
SB="--gres=gpu:a6000:1 -c 8 --mem-per-gpu=48000"   # SFT modes keep a second fp32 copy of the video model in host RAM
(cd $WAM_ROOT && sbatch --export=ALL,MODE=prep $SB $OLDPWD/train.sbatch)            # first: text cache + BC
```

**Smoke test first** (one short iteration, no final evaluation; a few GPU-minutes each). Seed index 1 of `stack_blocks_three` gave mixed outcomes before, so the RL update has a signal:

```bash
for m in sft sft_rl; do (cd $WAM_ROOT && sbatch --export=ALL,MODE=$m,EXTRA="--train_tasks stack_blocks_three --groups_per_task 1 --iters_cap 1 --seed_offset 1" $SB $OLDPWD/train.sbatch); done
```

Check the log (`$WAM_ROOT/logs/train_<job>.out`): the `ITER 0` line should show `sft_steps > 0` and a finite `sft_loss`; for `sft_rl` also `n_signal_chunk > 0`, `n_step > 0` and no `skipped`. Then delete `$WAM_ROOT/ckpt/{sft,sft_rl}_s0` (smoke checkpoints; resubmitting the same mode resumes from them).

**Full runs:**

```bash
for m in sft sft_rl action both; do (cd $WAM_ROOT && sbatch --export=ALL,MODE=$m $SB $OLDPWD/train.sbatch); done
```

Checkpoints go to `$WAM_ROOT/ckpt/<mode>_s0` (a resubmit resumes), results to `$WAM_ROOT/logs/<mode>_<job>.json`. Add flags with `EXTRA="..."`, e.g. `EXTRA="--sft_frame_frac 0.25 --val_every 4"`.

Needs a 48 GB GPU with Vulkan ray tracing. On a GH200 the SFT modes peaked at about 43 GB during rollouts and 23 GB in the SFT update; they have **not yet been run on an A6000**, so run the smoke test first. If an SFT update runs out of memory, lower `--sft_micro` to 4.

## Running on NCSA DeltaAI (GH200, aarch64)

See `port/README.md`: package substitutions for ARM (torch 2.7.1, SAPIEN 3.0.3, a pure-Python mplib shim), setup scripts and Slurm jobs. Because the package versions differ, compare DeltaAI results against a BC baseline rerun on DeltaAI.

## Status (2026-11-27)

| Check (DeltaAI) | Result |
|---|---|
| Simulators, rendering, model, text encoding, BC eval | work |
| `sft` | ran end to end in a 1-group test (loss 0.22, grad norm 0.9) |
| `action`, `video`, `both` | run; RL update not yet exercised (test seeds gave all-success or all-failure groups) |
| `sft_rl`, RL updates, SFT at 2 groups | test queued on DeltaAI |
