#!/usr/bin/env bash
# BiDiffPose 常用命令示例。按需修改 GPU、scale 与 checkpoint 路径。
set -e

GPU=${GPU:-0}
SCALE=${SCALE:-s3}

# ---------------------------------------------------------------- BitDSSD
# 训练（RGB + 点云）
CUDA_VISIBLE_DEVICES=${GPU} python train.py --gpus 0 --scale "${SCALE}"

# 测试（synthetic / real）
CUDA_VISIBLE_DEVICES=${GPU} python test.py --gpus 0 --scale "${SCALE}" \
    --subset synthetic \
    --test_ckpt_pth path/to/ckpts/best_epoch100.pth

# ----------------------------------------------------------------- SPEED+
# 训练（RGB）
CUDA_VISIBLE_DEVICES=${GPU} python train_on_speedplus.py --gpus 0 --scale "${SCALE}"

# 测试（synthetic / lightbox / sunlamp 一次跑完）
CUDA_VISIBLE_DEVICES=${GPU} python test_on_speedplus.py --gpus 0 --scale "${SCALE}" \
    --test_ckpt_pth path/to/ckpts/best_epoch100.pth
