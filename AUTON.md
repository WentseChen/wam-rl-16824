# Auton cluster runs: GRPO, FPO, ReinFlow and video SFT (Nov 28–29, 2026)

All runs on one RTX A6000 each, 12 RL iterations, default settings unless listed. Every method is compared only with the BC baseline from this cluster's `prep` run. BC matches the earlier A6000 BC run seed by seed (95/192).

**No RL method beat BC significantly.** GRPO and ReinFlow stay at BC's level. FPO is worse than BC on the test tasks, even after the fixes. Video SFT hurts the policy badly.

Successes out of 48 episodes per task. p = paired exact McNemar vs. BC (+ episodes gained / - lost), not corrected for the many comparisons. Run `python summarize_auton.py` to reprint everything.

## Training tasks (used for RL)

| Method | handover_mic | stack_blocks_three | Total / 96 | p vs BC |
|---|---|---|---|---|
| BC | 23 | 25 | **48** | |
| GRPO, action head | 21 | 23 | **44** | 0.39 (+4/-8) |
| GRPO, action head + video | 20 | 29 | **49** | 1.0 (+8/-7) |
| FPO, action head | 25 | 17 | **42** | 0.33 (+10/-16) |
| FPO, action head + video | 22 | 2 | **24** | 0.001 (+11/-35) |
| FPO fixed, action head | 25 | 12 | **37** | 0.08 (+11/-22) |
| FPO fixed, action head + video | 29 | 14 | **43** | 0.49 (+14/-19) |
| ReinFlow, action head | 25 | 25 | **50** | 0.82 (+10/-8) |
| ReinFlow, action head + video | 16 | 26 | **42** | 0.21 (+5/-11) |
| ReinFlow fixed, action head | 23 | 27 | **50** | 0.77 (+7/-5) |
| ReinFlow fixed, action head + video | 21 | 23 | **44** | 0.50 (+8/-12) |
| Video SFT (no RL) | 9 | 8 | **17** | <0.001 (+12/-43) |
| Video SFT + GRPO on the action head | 26 | 1 | **27** | 0.001 (+10/-31) |

## Test tasks (never used in RL)

| Method | blocks_ranking_size | handover_block | Total / 96 | p vs BC |
|---|---|---|---|---|
| BC | 19 | 28 | **47** | |
| GRPO, action head | 24 | 27 | **51** | 0.56 (+15/-11) |
| GRPO, action head + video | 18 | 24 | **42** | 0.42 (+10/-15) |
| FPO, action head | 13 | 18 | **31** | 0.020 (+13/-29) |
| FPO, action head + video | 8 | 4 | **12** | <0.001 (+6/-41) |
| FPO fixed, action head | 12 | 18 | **30** | 0.014 (+13/-30) |
| FPO fixed, action head + video | 13 | 14 | **27** | 0.005 (+13/-33) |
| ReinFlow, action head | 21 | 24 | **45** | 0.86 (+16/-18) |
| ReinFlow, action head + video | 26 | 27 | **53** | 0.36 (+18/-12) |
| ReinFlow fixed, action head | 21 | 28 | **49** | 0.84 (+13/-11) |
| ReinFlow fixed, action head + video | 19 | 27 | **46** | 1.0 (+12/-13) |
| Video SFT (no RL) | 7 | 17 | **24** | <0.001 (+8/-31) |
| Video SFT + GRPO on the action head | 0 | 9 | **9** | <0.001 (+3/-41) |

"Test tasks" are not zero-shot: BC pretraining saw all four tasks.

## Methods

- **GRPO** (`--algo grpo`, the default): Flow-GRPO as in the README. SDE noise eta 0.3, per-step PPO ratio, clip 0.2, KL stop 0.05, lr 1e-6.
- **FPO** (`--algo fpo`): the ratio comes from the flow-matching loss of the executed chunk, with 8 Monte Carlo (tau, eps) samples. Clip 0.05, no KL stop.
- **ReinFlow** (`--algo reinflow`): Euler steps plus learned noise (a linear noise head on the action head's last features, std bounded to 0.01–0.02). Noise at every step, and the executed action is the noisy last sample. The paper's 0.05–0.10 failed every rollout at 10 denoising steps.
- **Video SFT** (`--mode sft`, `sft_rl`): see `SFT.md`. The video model is trained at `--sft_lr 1e-5`.
- "Action head + video" trains both parts with RL (`--mode both`).

## What went wrong, and the fixes

Training success per iteration cannot show learning here. Every run trains on the same 4 scenes per iteration, and success swings from 6% to 97% with the scene. The update statistics separate the methods.

| Training | Optimizer steps | KL stops | Mean clip fraction |
|---|---|---|---|
| GRPO, action head | 322 | 0 | 0.017 |
| GRPO, action head + video | 216 | 9 | 0.045 |
| FPO, action head | 355 | 0 | 0.593 |
| FPO, action head + video | 367 | 0 | 0.707 |
| FPO fixed, action head | 352 | 0 | 0.630 |
| FPO fixed, action head + video | 320 | 0 | 0.534 |
| ReinFlow, action head | 384 | 0 | 0.969 |
| ReinFlow, action head + video | 383 | 0 | 0.969 |
| ReinFlow fixed, action head | 378 | 0 | 0.394 |
| ReinFlow fixed, action head + video | 381 | 0 | 0.421 |

- **GRPO is stable but barely moves the policy.** KL per step is 0.003–0.03. The README's longer runs (24 iterations) did not help either. There is no bug to fix.
- **FPO (first run): the ratio exploded.** Gradient norms before clipping reached 1e5–1e15. A few chunks with huge ratios set the direction of every update, and action head + video collapsed.
- **ReinFlow (first run): it never trained.** The ratio was a product over 10 steps × 224 action values at noise 0.015. Exactly 31 of 32 mini-batches per iteration fell outside the 0.001 clip. The learned noise stayed at 0.0150.
- **Fixes** (all in `src/train.py`; GRPO defaults unchanged):
  - `--fpo_ratio sample`: one ratio per Monte Carlo sample, each clipped on its own, as in FPO++ ([Flow Policy Gradients for Robot Control](https://arxiv.org/abs/2602.02481)).
  - `--rf_ratio step`: one ratio per denoising step with clip 0.2, as in Flow-GRPO, instead of the joint chain ratio. ReinFlow targets 1–4 steps; this model uses 10.
  - `--rf_lr 1e-4`: noise head learning rate (at 1e-6 it never moved).
  - `--dual_clip 3`: for negative advantages the objective is at most 3 × the advantage (FPO and ReinFlow only).
  - `--video_lr 3e-7` for action head + video. At 1e-6 the video model drifted even with the other fixes (FPO iteration-1 KL 17 vs. 0.03 on the action head alone).
- **Result of the fixes:**
  - ReinFlow is now numerically healthy: clip fraction is flat at about 40% and gradient norms are in the hundreds. It still only matches BC. Its learned noise still barely moved (0.0150 to 0.0151).
  - FPO action head + video no longer collapses (training 24 to 43, test 12 to 27). Both FPO versions stay clearly below BC on the test tasks, and the clip fraction still climbs each iteration (31% to 79% on the action head). Clipping alone does not stop FPO's drift. The next thing to try is GRPO's KL stop for FPO.
- **Video SFT:** likely cause is the lr. 1e-5 with no warmup, while Efficient-WAM stage 3 decayed 1e-5 to about 0. A rerun at `--sft_lr 1e-6` has not been done.

## Running on the Auton cluster

```bash
W=/path/to/wam   # holds run/ (Efficient-WAM + src), req.txt, ckpt/, logs/
WAM_ROOT=$W MODE=prep sbatch -J wam_prep -o $W/logs/train_%j.out train.sbatch
WAM_ROOT=$W MODE=action CK=$W/ckpt/action_fpo2_s0 RETRY_MIN=0 EXTRA="--algo fpo" sbatch -J wam_action_fpo2 --time=12:00:00 -o $W/logs/train_%j.out train.sbatch
WAM_ROOT=$W MODE=both CK=$W/ckpt/both_reinflow2_s0 RETRY_MIN=0 EXTRA="--algo reinflow --video_lr 3e-7" sbatch -J wam_both_rf2 --time=12:00:00 -o $W/logs/train_%j.out train.sbatch
```

Pass variables as a prefix: an explicit `--export` gets jobs held on this cluster. A full run takes 3.5–4.7 hours, including the 4-task test. In total about 55–60 GPU-hours were used here.

## Files

- `results/auton/eval_<run>.json`: per-seed test results. `results/auton/train_<run>.json`: per-iteration training stats (`train_bc.json` is the `prep` log).
- `summarize_auton.py`: reprints the tables above.
- `plot_auton.py`: writes the training and result plots to `results/auton/plots/`.
- Rollout videos: `train.py --mode record --record spec.json --rec_dir DIR` replays test seeds for a list of checkpoints (deterministic, same initial noise as the evaluation; 187 of 192 episodes matched it). `python src/compose_videos.py OUT DIR...` builds side-by-side grids per scene. The videos (470 MB) are on the Auton scratch disk, not in git.
