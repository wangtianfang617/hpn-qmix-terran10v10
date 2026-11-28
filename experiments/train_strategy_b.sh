#!/bin/bash
# 训练策略 B：一半回合 10v10、一半回合 9v10（kill_ally_prob=0.5），共 500 万环境步。
# 用法: bash experiments/train_strategy_b.sh
set -e
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py train --strategy B \
    --seed 12345 \
    --t-max 5000000 \
    --save-model-interval 2000000