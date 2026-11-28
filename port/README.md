# Running on NCSA DeltaAI (GH200, aarch64)

The original runs used x86 GPUs (RTX A6000, H200). DeltaAI's Grace CPUs are aarch64, so the environment differs:

| Package | Original (x86) | DeltaAI (aarch64) |
|---|---|---|
| torch | 2.5.1+cu121 | 2.7.1+cu128 (no aarch64 build of 2.5.1) |
| sapien | 3.0.1 (PyPI) | 3.0.3 aarch64 wheel from SAPIEN's GitHub release; its bundled `librt`, `libstdc++` and `libgcc_s` are replaced by the system ones (the bundled glibc-2.28 `librt` does not load; the old `libstdc++` segfaults when torch or open3d is imported after sapien) |
| toppra | 0.6.11 (PyPI) | built from GitHub source (commit 8a2a925) |
| mplib | 0.2.1 (PyPI) | `port/mplib_shim`: pure Python. Policy rollouts only call `Planner.TOPP`, which is copied unchanged from mplib 0.2.1 with its default limits; motion planning/IK (expert demos only) raise `NotImplementedError` |
| Vulkan ICD | `nvidia_icd.x86_64.json` | `nvidia_icd.aarch64.json` |

Everything else is pinned as in `req.txt` (`port/req_arm.txt`, without torch/nvidia/triton/sapien/mplib/toppra).

## Layout

- `/work/hdd/bjtk/rsonker/wam/` : `ckpt/` (weights, text cache, run checkpoints), `wan/` (VAE, T5, tokenizer), `RoboTwin/` (pinned commit + assets), `run_base/` (Efficient-WAM inference package + `kv_grad.patch`), `logs/`
- `/work/nvme/bjtk/rsonker/wam/venv` : the Python environment
- Each job copies `run_base` and `src/` to node-local `/tmp`, so the code in this repo is what runs.

## Setup (once, login node)

```bash
port/build_env.sh   # venv + run_base + RoboTwin clone
port/fetch.sh       # weights and RoboTwin assets (~30 GB)
```

## Run

```bash
sbatch port/smoke.sbatch                                    # ~1 h: tiny prep + 1 iteration of every mode
sbatch --export=ALL,MODE=prep port/deltaai.sbatch           # text cache + BC evaluation (needed first)
sbatch --export=ALL,MODE=sft port/deltaai.sbatch            # method 2
sbatch --export=ALL,MODE=sft_rl port/deltaai.sbatch         # method 3a
sbatch --export=ALL,MODE=both port/deltaai.sbatch           # method 3b
sbatch --export=ALL,MODE=action port/deltaai.sbatch         # method 1
```

`EXTRA="..."` passes more `train.py` flags; `RUN=name` names the checkpoint directory (resubmitting the same name resumes).
