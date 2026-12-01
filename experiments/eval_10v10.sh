#!/bin/bash
# 评估某个 checkpoint 在满员 10v10 场景下的胜率（用于衡量"提前练习"的代价）。
# 用法: bash experiments/eval_10v10.sh <checkpoint_dir>
set -e
cd "$(dirname "$0")/.."
CKPT="${1:?用法: eval_10v10.sh <checkpoint_dir>}"
mkdir -p experiments/results

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py eval --checkpoint "$CKPT" \
    --kill-ally-prob 0.0 --test-nepisode 100 --seed 12345 --n-seeds 5 \
    --out-json experiments/results/eval_10v10.json
