#!/bin/bash
# Smoke test on DeltaAI: tiny prep (T5 text cache + 4-episode BC eval), then 1 iteration of every training mode
# (1 group of 8 rollouts on handover_mic). Checks simulators, rendering, model, RL and SFT updates. Not a result.
#SBATCH -J wam_smoke
#SBATCH --account=bjtk-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=72   # a whole superchip (the smallest unit DeltaAI allocates): same charge as fewer cores
#SBATCH --mem=110g
#SBATCH --time=01:30:00
#SBATCH --constraint=work
#SBATCH -o /work/hdd/bjtk/rsonker/wam/logs/%x_%j.out
ulimit -c 0
P=/work/hdd/bjtk/rsonker/wam; VENV=/work/nvme/bjtk/rsonker/wam/venv; REPO=${REPO:-/u/rsonker/wam-rl-16824}
say() { echo "=== $1 $(date +%T)"; }
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
T=/tmp/wam_$SLURM_JOB_ID; mkdir -p $T/tmp; trap 'rm -rf $T' EXIT TERM INT
mkdir -p $T/run; cp -r $P/run_base/EfficientWAM $T/run/; cp $REPO/src/* $T/run/
sed -i "s#@ROBOTWIN@#$P/RoboTwin#; s#@WAM_DIR@#$P#g" $T/run/cfg.yml
export TMPDIR=$T/tmp WAM_RUN=$T/run WAM_TMP=$T/tmp ROBOTWIN_ROOT=$P/RoboTwin SEEDS=$T/run/seeds_train.json
export PYTHONPATH=$T/run:$REPO/port/mplib_shim OMP_NUM_THREADS=1 PYTHONUTF8=1 HF_HUB_OFFLINE=1 HF_HOME=$P/.cache/hf
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.aarch64.json VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.aarch64.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$P/ckpt/smoke_$SLURM_JOB_ID; mkdir -p $S
TK=${TASK:-handover_mic}
TINY="--train_tasks $TK --eval_tasks $TK --n_train_seeds 4 --n_eval 4 --n_env 8 --recycle 2 --text_cache ${TEXT:-$P/ckpt/text_all.pt}"
cd $T/run
[ -n "$SKIP_PREP" ] || { say prep
timeout 25m $VENV/bin/python train.py --mode prep $TINY --ckpt_dir $S/bc --out $P/logs/smoke_prep_$SLURM_JOB_ID.json; echo "RESULT prep rc=$?"; }
for m in ${MODES:-sft sft_rl action video both}; do
  say $m
  timeout ${TMO:-15m} $VENV/bin/python train.py --mode $m $TINY --groups_per_task ${GROUPS:-1} --iters 1 --iters_cap 1 $EXTRA \
    --ckpt_dir $S/$m --out $P/logs/smoke_${m}_$SLURM_JOB_ID.json; echo "RESULT $m rc=$?"
done
rm -rf $S   # smoke checkpoints are not needed (the video model's are 3+ GB each)
say END
