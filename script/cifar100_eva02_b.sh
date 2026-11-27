#!/usr/bin/env bash
# ==========================================
# CIFAR-100 | EVA02-Base + LoRA 启动脚本
# 用法: bash script/cifar100_eva02_b.sh [额外参数，如 --img_size 448 --batch_size 64]
# ==========================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
CKPT_PATH="./weights/eva02_base.safetensors"

CKPT_ARGS=()
if [[ -f "${CKPT_PATH}" ]]; then
    CKPT_ARGS=(--ckpt_path "${CKPT_PATH}")
fi

"${PYTHON}" main.py \
    --dataset cifar100 \
    --backbone eva02_base_patch14_448.mim_in22k_ft_in22k_in1k \
    "${CKPT_ARGS[@]}" \
    --finetune_mode lora \
    --img_size 224 \
    --rank 16 \
    --epochs 10 \
    --batch_size 128 \
    --lr 5e-4 \
    --save_path ./checkpoints/cifar100_eva02_b_lora.pth \
    --log_path ./logs/cifar100_eva02_b_lora.json \
    --run_name cifar100_eva02_b \
    "$@"
