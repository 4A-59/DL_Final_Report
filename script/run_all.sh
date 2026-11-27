#!/usr/bin/env bash
# ==========================================
# 一键批量运行脚本 (DINOv2-L + EVA02-B + EVA02-L × CIFAR-10 / CIFAR-100)
#
# 用法:
#   bash script/run_all.sh            # 运行全部 6 组实验 (CIFAR-10 + CIFAR-100)
#   bash script/run_all.sh cifar10    # 仅运行 CIFAR-10 的 3 个模型
#   bash script/run_all.sh cifar100   # 仅运行 CIFAR-100 的 3 个模型
#   bash script/run_all.sh cifar100 --epochs 5  # 透传额外参数到 main.py
# ==========================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TARGET="${1:-all}"
if [[ "${TARGET}" == "all" || "${TARGET}" == "cifar10" || "${TARGET}" == "cifar100" ]]; then
    shift || true
else
    TARGET="all"
fi

run_suite() {
    local dataset="$1"
    shift
    local models=("dinov2_l" "eva02_b" "eva02_l")
    for model in "${models[@]}"; do
        echo "=================================================================="
        echo "[Run] Dataset: ${dataset^^} | Model: ${model^^}"
        echo "=================================================================="
        bash "${SCRIPT_DIR}/${dataset}_${model}.sh" "$@"
    done
}

case "${TARGET}" in
    cifar10)
        run_suite cifar10 "$@"
        ;;
    cifar100)
        run_suite cifar100 "$@"
        ;;
    all)
        run_suite cifar10 "$@"
        run_suite cifar100 "$@"
        ;;
    *)
        echo "未知参数: ${TARGET}，可选: all | cifar10 | cifar100" >&2
        exit 1
        ;;
esac
