#!/usr/bin/env bash
# ==========================================
# CIFAR-100 | DINOv2-Large + LoRA 启动脚本
# 用法: bash script/cifar100_dinov2_l.sh [额外参数，如 --epochs 10 --batch_size 128]
# ==========================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
CKPT_PATH="./weights/dinov2_large.safetensors"

CKPT_ARGS=()
if [[ -f "${CKPT_PATH}" ]]; then
    CKPT_ARGS=(--ckpt_path "${CKPT_PATH}")
fi

"${PYTHON}" main.py \
    --dataset cifar100 \
    --backbone vit_large_patch14_dinov2.lvd142m \
    "${CKPT_ARGS[@]}" \
    --finetune_mode lora \
    --img_size 224 \
    --rank 16 \
    --epochs 10 \
    --batch_size 128 \
    --lr 5e-4 \
    --save_path ./checkpoints/cifar100_dinov2_l_lora.pth \
    --log_path ./logs/cifar100_dinov2_l_lora.json \
    --run_name cifar100_dinov2_l \
    "$@"
