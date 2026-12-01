#!/bin/bash
# 评估某个 checkpoint 在 9v10 缺员场景下的胜率 J(0)。
# 用法: bash experiments/eval_9v10.sh <checkpoint_dir>
#   <checkpoint_dir> 形如 results/models/.../<unique_token>
set -e
cd "$(dirname "$0")/.."
CKPT="${1:?用法: eval_9v10.sh <checkpoint_dir>}"
mkdir -p experiments/results

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py eval --checkpoint "$CKPT" \
    --kill-ally-prob 1.0 --test-nepisode 100 --seed 12345 --n-seeds 5 \
    --out-json experiments/results/eval_9v10.json
