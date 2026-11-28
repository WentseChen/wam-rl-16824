#!/bin/bash
# Efficient-WAM-RT RL / SFT on NCSA DeltaAI (GH200, aarch64). One GPU + 8 simulators per run.
# Submit from anywhere, e.g.:
#   sbatch --export=ALL,MODE=sft port/deltaai.sbatch
#   sbatch --export=ALL,MODE=sft_rl,EXTRA="--iters 12" port/deltaai.sbatch
# MODE: prep | action | video | both | sft | sft_rl   (see src/train.py). EXTRA: more train.py flags.
# RUN (optional): run name, default MODE_s0; checkpoints go to $P/ckpt/$RUN (a rerun with the same RUN resumes).
#SBATCH -J wam
#SBATCH --account=bjtk-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72   # the whole superchip: same charge as fewer cores
#SBATCH --mem=110g
#SBATCH --time=12:00:00
#SBATCH --constraint=work
#SBATCH -o /work/hdd/bjtk/rsonker/wam/logs/%x_%j.out
set -o pipefail
ulimit -c 0
P=/work/hdd/bjtk/rsonker/wam                 # weights, assets, run code, checkpoints, logs
VENV=/work/nvme/bjtk/rsonker/wam/venv        # aarch64 venv (built by port/build_env.sh)
REPO=${REPO:-/u/rsonker/wam-rl-16824}
MODE=${MODE:?set MODE}; RUN=${RUN:-${MODE}_s0}
say() { echo "=== $1 $(date +%T)"; }
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
T=/tmp/wam_$SLURM_JOB_ID; mkdir -p $T/tmp; trap 'rm -rf $T' EXIT TERM INT
# run code: Efficient-WAM inference package (with kv_grad.patch) + this repo's src, copied to node-local disk
rm -rf $T/run; mkdir -p $T/run; cp -r $P/run_base/EfficientWAM $T/run/; cp $REPO/src/* $T/run/
sed -i "s#@ROBOTWIN@#$P/RoboTwin#; s#@WAM_DIR@#$P#g" $T/run/cfg.yml
export TMPDIR=$T/tmp WAM_RUN=$T/run WAM_TMP=$T/tmp ROBOTWIN_ROOT=$P/RoboTwin SEEDS=$T/run/seeds_train.json
export PYTHONPATH=$T/run:$REPO/port/mplib_shim OMP_NUM_THREADS=1 PYTHONUTF8=1 HF_HUB_OFFLINE=1 HF_HOME=$P/.cache/hf
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.aarch64.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.aarch64.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $P/ckpt $P/logs
CK=$P/ckpt/$([ $MODE = prep ] && echo bc || echo $RUN)
cd $T/run
say "$MODE run=$RUN"
$VENV/bin/python train.py --mode $MODE --n_env ${N_ENV:-8} --recycle 2 --text_cache $P/ckpt/text_all.pt \
  --ckpt_dir $CK --out $P/logs/${RUN}_$SLURM_JOB_ID.json $EXTRA
rc=$?; say "END rc=$rc"; exit $rc
