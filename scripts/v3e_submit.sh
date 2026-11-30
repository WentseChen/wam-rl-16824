#!/bin/bash
# v3e: v3d (low-lr) plus DAPO dynamic sampling, 24 iterations; usage: v3e_submit.sh <task> <action|video|both> <general|preempt> [extra sbatch args]
P=${WAM_ROOT:?}; TK=$1 M=$2 PART=$3; shift 3
Q=qos_general; [ $PART = preempt ] && Q=qos_preempt
if [ $M = prep ]; then
  X="--train_tasks blocks_ranking_size,handover_block --eval_tasks blocks_ranking_size,handover_block --heldout_val 1 --n_train_seeds 144 --val_n 24"
  exec sbatch -p $PART -q $Q --no-requeue -c 12 --gres=gpu:1 --mem-per-gpu=33000M -t 3:00:00 -J wam_v3prep "$@" --export=ALL,MODE=prep,EXTRA="$X" $P/train.sbatch
fi
C=--park\ 1; LR='--lr 1e-6'; MI=16  # v3d: the action expert at the low-lr Joint's action lr
[ $M = video ] && { C='--park 0'; LR='--lr 1e-6'; MI=8; }
[ $M = both ] && { C='--park 0'; LR='--lr 1e-6 --lr_video 3e-7 --sep_clip 1'; MI=4; }
X="--train_tasks $TK --eval_tasks $TK --iters 24 --groups_per_task 4 --n_train_seeds 144 --max_chunks 1024 --val_every 4 --val_n 24 --heldout_val 1 --min_iters 24 --test_best 0 --rng 0 --recycle 1 --micro $MI $C $LR --ckpt_dir $P/ckpt/v3e_${M}_$TK --out $P/logs/v3e_${M}_${TK}.json --dapo 2 $XA"
exec sbatch -p $PART -q $Q --no-requeue -c 12 --gres=gpu:a6000:1 --mem-per-gpu=26G -t 6:00:00 -J v3e_${M:0:3}_${TK:0:6} "$@" --export=ALL,MODE=$M,EXTRA="$X" $P/train.sbatch
