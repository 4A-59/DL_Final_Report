#!/usr/bin/env bash
# ==========================================
# CIFAR-100 | EVA02-Large + LoRA 启动脚本
# 提示: 若使用大显存 GPU (如 A100 80G)，可追加 --img_size 448 --batch_size 32
# 用法: bash script/cifar100_eva02_l.sh [额外参数]
# ==========================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
CKPT_PATH="./weights/eva02_large_448.safetensors"

CKPT_ARGS=()
if [[ -f "${CKPT_PATH}" ]]; then
    CKPT_ARGS=(--ckpt_path "${CKPT_PATH}")
fi

"${PYTHON}" main.py \
    --dataset cifar100 \
    --backbone eva02_large_patch14_448.mim_m38m_ft_in22k_in1k \
    "${CKPT_ARGS[@]}" \
    --finetune_mode lora \
    --img_size 224 \
    --rank 16 \
    --epochs 10 \
    --batch_size 64 \
    --lr 3e-4 \
    --save_path ./checkpoints/cifar100_eva02_l_lora.pth \
    --log_path ./logs/cifar100_eva02_l_lora.json \
    --run_name cifar100_eva02_l \
    "$@"
