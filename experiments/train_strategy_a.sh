#!/bin/bash
# 训练策略 A：训练时始终 10v10（kill_ally_prob=0），共 500 万环境步。
# 用法: bash experiments/train_strategy_a.sh
set -e
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py train --strategy A \
    --seed 12345 \
    --t-max 5000000 \
    --save-model-interval 2000000