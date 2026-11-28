#!/bin/bash
# 参照策略：给充足 9v10 训练（kill_ally_prob=1.0），得到缺员场景下实际达到过的胜率上限。
# 用法: bash experiments/reference_9v10.sh
set -e
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python experiments/protocol.py train --strategy reference \
    --seed 12345 \
    --t-max 5000000 \
    --save-model-interval 2000000