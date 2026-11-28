#!/bin/bash
# 从策略 B 的 checkpoint 出发，在 9v10 缺员条件下微调，输出恢复曲线。
# 用法: bash experiments/finetune_b.sh <checkpoint_dir>
set -e
cd "$(dirname "$0")/.."
CKPT="${1:?用法: finetune_b.sh <checkpoint_dir>}"
mkdir -p experiments/results

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py finetune --checkpoint "$CKPT" \
    --kill-ally-prob 1.0 --budget 500000 \
    --milestones 10000 50000 100000 500000 \
    --test-nepisode 32 --seed 12345 \
    --out-json experiments/results/finetune_B.json
