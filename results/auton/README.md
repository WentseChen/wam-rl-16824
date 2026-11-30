# Auton cluster results: how to read them

These are the RL and video SFT runs on the Auton cluster (Nov 28–29, 2026). Methods, fixes and run commands are in [`../../AUTON.md`](../../AUTON.md).

## Main result

No RL method beat the BC baseline significantly. GRPO and ReinFlow stay at BC's level. FPO is worse than BC on the test tasks. Video SFT hurts the policy badly.

Successes out of 96 episodes (48 per task). Compare every row only with BC.

| Method | Training tasks | Test tasks |
|---|---|---|
| BC (no RL) | 48 | 47 |
| GRPO, action head | 44 | 51 |
| GRPO, action head + video | 49 | 42 |
| FPO, action head (fixed) | 37 | 30 (worse, p = 0.014) |
| FPO, action head + video (fixed) | 43 | 27 (worse, p = 0.005) |
| ReinFlow, action head (fixed) | 50 | 49 |
| ReinFlow, action head + video (fixed) | 44 | 46 |
| Video SFT (no RL) | 17 (worse, p < 0.001) | 24 (worse, p < 0.001) |
| Video SFT + GRPO, action head | 27 (worse, p = 0.001) | 9 (worse, p < 0.001) |

- **Training tasks** (used for RL): handover_mic, stack_blocks_three.
- **Test tasks** (never used in RL): blocks_ranking_size, handover_block. BC pretraining did see them, so this is not zero-shot.
- **p** is a paired exact McNemar test against BC on the same episodes, not corrected for the many comparisons. Rows without a p value are not significantly different from BC (p > 0.05).
- A difference of a few episodes is noise. Here 20–45 episodes differ from BC per comparison, so a method needs 10–15 more net wins than BC to reach p < 0.05.
- The runs before the FPO/ReinFlow fixes are in the files too. Their full table, per task, is in `AUTON.md`.

## Files

### `eval_<run>.json`: final test results

One key per task. Each task has:

- `per_seed`: 48 values, 1.0 = success, 0.0 = failure. Episode *i* is the same scene and initial noise in every run, so you can compare runs episode by episode.
- `success`: the mean of `per_seed`. `n`: the number of episodes.
- `t_reset`, `t_policy`, `t_env`: seconds spent on resets, the policy and simulation.

| Run name | Method |
|---|---|
| `bc` | BC baseline (this cluster's `prep` run) |
| `grpo_action`, `grpo_both` | GRPO on the action head / action head + video |
| `fpo_fixed_action`, `fpo_fixed_both` | FPO with the fixes (use these) |
| `reinflow_fixed_action`, `reinflow_fixed_both` | ReinFlow with the fixes (use these) |
| `fpo_action`, `fpo_both`, `reinflow_action`, `reinflow_both` | first runs, before the fixes |
| `sft`, `sft_rl` | Video SFT, and Video SFT + GRPO on the action head |

### `train_<run>.json`: per-iteration training stats

`args` holds the run's settings. `iters` has one entry per RL iteration (12 per run):

- `seeds`, `success`: the 4 training scenes of that iteration and the rollout success on each (8 rollouts per scene). Every run uses the same scenes in the same order.
- `n_step`: optimizer steps. `kl_stop`: present if the KL limit stopped the update early (GRPO only).
- `clip_frac`: fraction of samples whose PPO ratio was clipped. Near 0 means the update barely moved the policy; near 1 means it tried to move too far.
- `kl`: KL estimates between the old and new policy during the update.
- `grad_norm`: gradient norm before clipping.
- `sft_loss` (SFT runs only): the video flow-matching loss.
- `train_bc.json` is the log of the `prep` run, which made the BC baseline.

### `plots/`

Regenerate with `python plot_auton.py` from the repo root.

- **`final_results.png`**: success rate per method, training tasks left and test tasks right. The dashed line is BC; `*` marks p < 0.05 vs BC. Hatched bars are the runs before the fixes.
- **`update_stats.png`**: clipped fraction, KL and gradient norm per iteration. Dashed lines are before the fixes and solid lines are after. It shows what went wrong: before the fixes FPO's gradient norms reached 1e15 and ReinFlow clipped 97% of samples. After the fixes ReinFlow is stable, but FPO's clipped fraction still climbs every iteration.
- **`rollout_success.png`**: training rollout success per iteration. Do not read it as a learning curve. All runs see the same 4 scenes per iteration, so the curves rise and fall together with the scene's difficulty.
- **`video_sft.png`**: Video SFT's video loss falls, while its rollout success drops below the GRPO run on the same scenes.

## Rollout videos (not in git)

The videos are in `wam_rollout_videos.zip` (553 MB), kept on the Auton scratch disk at `/zfsauton/scratch/rsonker/wam/rec/`. Each grid video shows one scene with six policies side by side: BC, GRPO, FPO (fixed), ReinFlow (fixed), Video SFT and Video SFT + RL. A panel freezes with a green border on success or a red border on failure (time limit).

- `highlights/`: 7 chosen scenes with successes and failures, with their own README. They were chosen to show contrasts, so they make RL look better than the table above.
- `grids/`: all 32 recorded scenes (8 per task). `single/<method>/`: each episode on its own. `index.json`: every outcome.
- The videos are deterministic replays of the evaluation episodes. 187 of 192 matched the evaluation outcome; the 5 that differ are on handover_mic. Each video's label shows what happened in that replay.
