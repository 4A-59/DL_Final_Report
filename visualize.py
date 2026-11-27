"""
CIFAR-10 / CIFAR-100 独立可视化分析程序 (visualize.py)

全部图表基于 Seaborn + Matplotlib 实现，支持两类分析（可单独或联合执行）：
1. 类似 TensorBoard 的训练过程与超参数监控面板（支持单实验查看与多实验对比）：
   - Step 级训练损失（原始曲线 + TensorBoard 风格 EMA 平滑）
   - Epoch 级测试准确率 & 最优准确率变化曲线
   - 学习率调度曲线（Linear Warmup + Cosine Annealing）
   - 梯度 L2 范数变化（监控训练稳定性与梯度裁剪）
   - 训练吞吐量 / 显存 / AMP GradScale 动态变化
   - 超参数与最终性能对比面板（类似 TensorBoard HPARAMS）
2. 分类性能深度可视化（基于已保存的 .pth 模型权重，完全离线运行）：
   - 各类别混淆矩阵热力图（CIFAR-10 全 10×10 标注；CIFAR-100 额外生成 Top-20 易错类子矩阵与 Top-15 最易混淆类对）
   - 各类别 Top-1 准确率柱状图
   - 倒数第二层特征空间 2D t-SNE 聚类散点图（PCA 预降维 + 分层采样）

运行示例：
    # 1. 同时生成训练曲线 + 混淆矩阵 + 各类别准确率 + t-SNE
    python visualize.py \\
        --log_paths ./logs/cifar10_eva02_b_lora.json \\
        --trained_ckpt ./checkpoints/cifar10_eva02_b_lora.pth \\
        --out_dir ./outputs/cifar10_eva02_b

    # 2. 仅对比多个模型的训练过程与超参数（类似 TensorBoard 多实验对比）
    python visualize.py \\
        --log_paths ./logs/cifar100_dinov2_l_lora.json ./logs/cifar100_eva02_b_lora.json ./logs/cifar100_eva02_l_lora.json \\
        --out_dir ./outputs/cifar100_compare

    # 3. 仅传一个训练好的 .pth（若其中已内嵌 history，同样可一键生成全部图表）
    python visualize.py \\
        --trained_ckpt ./checkpoints/cifar100_dinov2_l_lora.pth \\
        --out_dir ./outputs/cifar100_dinov2_l
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import seaborn as sns

# 无图形界面服务器默认使用 Agg 后端
if os.environ.get("DISPLAY", "") == "":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import timm
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import build_model


# ==========================================
# 1. 通用工具：TensorBoard 风格平滑 & 日志加载
# ==========================================
def ema_smooth(values: List[float], weight: float = 0.6) -> np.ndarray:
    """与 TensorBoard 标量平滑公式一致的指数移动平均 (EMA)。"""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or weight <= 0.0:
        return arr
    smoothed = np.empty_like(arr)
    last = arr[0]
    for i, val in enumerate(arr):
        last = last * weight + (1.0 - weight) * val
        smoothed[i] = last
    return smoothed


def _torch_load_cpu(path: str) -> Any:
    """兼容 PyTorch 各版本（含 2.6+ 默认 weights_only=True）安全加载完整检查点。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _safe_barplot(x: Any, y: Any, palette: Any, ax: plt.Axes) -> None:
    """兼容 Seaborn 0.11 / 0.12 / 0.13+ 的横向柱状图封装。"""
    try:
        sns.barplot(x=x, y=y, hue=y, palette=palette, dodge=False, legend=False, ax=ax)
    except (TypeError, AttributeError):
        ax.clear()
        sns.barplot(x=x, y=y, palette=palette, ax=ax)


def load_run_log(path: str) -> Dict[str, Any]:
    """从 JSON 日志文件或 .pth 检查点中加载训练历史记录。"""
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    ckpt = _torch_load_cpu(path)
    if "history" not in ckpt:
        raise ValueError(f"检查点 {path} 中不包含 history 训练记录，请传入 --log_paths 指定的 .json 日志。")
    return ckpt["history"]


def _format_run_label(run: Dict[str, Any], fallback_idx: int) -> str:
    name = run.get("run_name") or f"run_{fallback_idx + 1}"
    return name


# ==========================================
# 2. 类似 TensorBoard 的训练过程与超参数可视化
# ==========================================
def plot_training_dashboard(
    runs: List[Dict[str, Any]],
    out_dir: str,
    smooth_weight: float = 0.6,
    show: bool = False,
) -> str:
    """
    使用 Seaborn 绘制 2x3 TensorBoard 风格训练监控仪表盘：
    (1) Step Loss (Raw + EMA)   (2) Epoch Test Acc & Best Acc   (3) Learning Rate Schedule
    (4) Gradient L2 Norm        (5) Epoch Train Loss & Speed    (6) HParams & Best Acc Summary
    """
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    palette = sns.color_palette("tab10", n_colors=max(3, len(runs)))

    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle(
        "Training Status",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    ax_loss, ax_acc, ax_lr = axes[0]
    ax_grad, ax_sys, ax_hp = axes[1]

    summary_rows = []
    for idx, run in enumerate(runs):
        color = palette[idx]
        label = _format_run_label(run, idx)
        steps = run.get("steps", [])
        epochs = run.get("epochs", [])
        hp = run.get("hparams", {})

        # Panel 1: Step-level Training Loss (Raw + EMA Smoothed)
        if steps:
            s_x = [s["step"] for s in steps]
            s_loss = [s["loss"] for s in steps]
            s_loss_ema = ema_smooth(s_loss, weight=smooth_weight)
            sns.lineplot(x=s_x, y=s_loss, ax=ax_loss, color=color, alpha=0.22, linewidth=1.0, legend=False)
            sns.lineplot(
                x=s_x,
                y=s_loss_ema,
                ax=ax_loss,
                color=color,
                linewidth=2.2,
                label=label,
            )

            # Panel 3: Learning Rate Schedule
            s_lr = [s["lr"] for s in steps]
            sns.lineplot(x=s_x, y=s_lr, ax=ax_lr, color=color, linewidth=2.0, label=label)

            # Panel 4: Gradient Norm Dynamics
            s_grad = [s.get("grad_norm", 0.0) for s in steps]
            s_grad_ema = ema_smooth(s_grad, weight=smooth_weight)
            sns.lineplot(x=s_x, y=s_grad, ax=ax_grad, color=color, alpha=0.20, linewidth=1.0, legend=False)
            sns.lineplot(x=s_x, y=s_grad_ema, ax=ax_grad, color=color, linewidth=2.0, label=label)

        # Panel 2: Epoch-level Test Accuracy & Best Acc
        if epochs:
            e_x = [e["epoch"] for e in epochs]
            e_acc = [e["test_acc"] for e in epochs]
            e_best = [e["best_acc"] for e in epochs]
            sns.lineplot(
                x=e_x,
                y=e_acc,
                ax=ax_acc,
                color=color,
                marker="o",
                linewidth=2.2,
                label=f"{label} (Best: {max(e_best):.2f}%)",
            )
            ax_acc.plot(e_x, e_best, color=color, linestyle="--", alpha=0.55, linewidth=1.3)

            # Panel 5: Epoch Train Loss vs Throughput
            e_tloss = [e["train_loss"] for e in epochs]
            sns.lineplot(
                x=e_x,
                y=e_tloss,
                ax=ax_sys,
                color=color,
                marker="s",
                linewidth=2.0,
                label=f"{label} (Loss)",
            )

        best_acc_val = max([e["best_acc"] for e in epochs], default=0.0)
        total_time = epochs[-1]["elapsed_s"] if epochs else 0.0
        avg_sps = float(np.mean([e.get("samples_per_sec", 0.0) for e in epochs])) if epochs else 0.0
        peak_mem = max([e.get("gpu_mem_mb", 0.0) for e in epochs], default=0.0)

        summary_rows.append(
            {
                "run": label,
                "dataset": str(hp.get("dataset", "-")).upper(),
                "img": hp.get("img_size", "-"),
                "bs": hp.get("batch_size", "-"),
                "lr": hp.get("lr", "-"),
                "rank": hp.get("rank", "-"),
                "wd": hp.get("weight_decay", "-"),
                "mixup": hp.get("mixup_alpha", "-"),
                "params": f"{hp.get('trainable_params_m', 0):.2f}M",
                "best_acc": best_acc_val,
                "time_s": total_time,
                "sps": avg_sps,
                "mem_gb": peak_mem / 1024.0,
            }
        )

    # 装饰各个子图
    ax_loss.set_title(f"Train Loss / Step (EMA={smooth_weight:.2f})", fontweight="bold")
    ax_loss.set_xlabel("Global Step")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    if ax_loss.get_legend_handles_labels()[0]:
        ax_loss.legend(fontsize=8, loc="upper right")

    ax_acc.set_title("Test Top-1 Accuracy / Epoch (dashed = Best)", fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    if ax_acc.get_legend_handles_labels()[0]:
        ax_acc.legend(fontsize=8, loc="lower right")

    ax_lr.set_title("Learning Rate Schedule (Warmup + Cosine)", fontweight="bold")
    ax_lr.set_xlabel("Global Step")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if ax_lr.get_legend_handles_labels()[0]:
        ax_lr.legend(fontsize=8, loc="upper right")

    ax_grad.set_title(f"Gradient L2 Norm / Step (EMA={smooth_weight:.2f})", fontweight="bold")
    ax_grad.set_xlabel("Global Step")
    ax_grad.set_ylabel("Pre-Clip Grad Norm")
    if runs and runs[0].get("hparams", {}).get("grad_clip", 0) > 0:
        clip_v = runs[0]["hparams"]["grad_clip"]
        ax_grad.axhline(clip_v, color="crimson", linestyle=":", linewidth=1.4, label=f"grad_clip={clip_v}")
    if ax_grad.get_legend_handles_labels()[0]:
        ax_grad.legend(fontsize=8, loc="upper right")

    ax_sys.set_title("Epoch Mean Train Loss", fontweight="bold")
    ax_sys.set_xlabel("Epoch")
    ax_sys.set_ylabel("Mean Train Loss")
    if ax_sys.get_legend_handles_labels()[0]:
        ax_sys.legend(fontsize=8, loc="upper right")

    # Panel 6: 单实验展示完整超参数卡片；多实验展示 Best Acc 横向对比柱状图
    if len(summary_rows) == 1:
        r = summary_rows[0]
        hp = runs[0].get("hparams", {})
        ax_hp.axis("off")
        ax_hp.set_title("Hyperparameters & Run Summary", fontweight="bold")
        lines = [
            f"Run Name      : {r['run']}",
            f"Dataset       : {r['dataset']} ({hp.get('num_classes', '-')} classes)",
            f"Backbone      : {hp.get('backbone', '-')}",
            f"Finetune Mode : {hp.get('finetune_mode', '-')} (r={r['rank']}, alpha={hp.get('lora_alpha', '-')})",
            f"Image Size    : {r['img']}x{r['img']}   |   Batch Size: {r['bs']}",
            f"LR / WD       : {r['lr']}  /  {r['wd']}",
            f"Mixup / LS    : alpha={r['mixup']} (p={hp.get('mixup_prob', '-')}) | LS={hp.get('label_smoothing', '-')}",
            f"Trainable     : {r['params']} / {hp.get('total_params_m', 0):.1f}M ({hp.get('trainable_ratio_pct', 0):.2f}%)",
            f"Precision     : {hp.get('precision', '-')} ({hp.get('device', '-')})",
            f"Throughput    : {r['sps']:.1f} img/s  |  Peak VRAM: {r['mem_gb']:.2f} GB",
            f"Best Test Acc : {r['best_acc']:.2f}%  (Total Time: {r['time_s']:.1f}s)",
        ]
        ax_hp.text(
            0.03,
            0.94,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=9.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f9fc", edgecolor="#cbd5e1"),
            transform=ax_hp.transAxes,
        )
    else:
        names = [r["run"] for r in summary_rows]
        accs = [r["best_acc"] for r in summary_rows]
        _safe_barplot(x=accs, y=names, palette=palette[: len(names)], ax=ax_hp)
        ax_hp.set_title("Best Test Accuracy Comparison", fontweight="bold")
        ax_hp.set_xlabel("Best Top-1 Accuracy (%)")
        ax_hp.set_ylabel("")
        lo = max(0.0, min(accs) - max(1.5, (max(accs) - min(accs)) * 2.0))
        span = max(max(accs) - lo, 1.0)
        ax_hp.set_xlim(lo, max(accs) + span * 0.35)
        for i, v in enumerate(accs):
            ax_hp.text(v + span * 0.03, i, f"{v:.2f}%", va="center", fontsize=9.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(out_dir, "tensorboard_dashboard.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    # 多实验时额外生成一张类似 TensorBoard HPARAMS 的超参数对比表
    if len(summary_rows) > 1:
        _plot_hparams_table(summary_rows, out_dir, show=show)

    return out_path


def _plot_hparams_table(summary_rows: List[Dict[str, Any]], out_dir: str, show: bool = False) -> str:
    """绘制多组实验的超参数与性能总览表（类似 TensorBoard HPARAMS 视图）。"""
    fig, ax = plt.subplots(figsize=(17, 1.5 + 0.6 * len(summary_rows)))
    ax.axis("off")
    ax.set_title("Hyperparameters & Performance Comparison (HPARAMS View)", fontsize=13, fontweight="bold", pad=12)

    cols = ["Run", "Dataset", "Img", "BS", "LR", "Rank", "WD", "Params", "Best Acc", "Speed", "VRAM", "Time"]
    col_widths = [0.16, 0.08, 0.055, 0.055, 0.07, 0.055, 0.06, 0.075, 0.085, 0.095, 0.085, 0.075]
    cell_text = [
        [
            r["run"],
            r["dataset"],
            str(r["img"]),
            str(r["bs"]),
            str(r["lr"]),
            str(r["rank"]),
            str(r["wd"]),
            r["params"],
            f"{r['best_acc']:.2f}%",
            f"{r['sps']:.0f} img/s",
            f"{r['mem_gb']:.2f} GB",
            f"{r['time_s']:.1f}s",
        ]
        for r in summary_rows
    ]
    table = ax.table(cellText=cell_text, colLabels=cols, colWidths=col_widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.65)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f8fafc")

    out_path = os.path.join(out_dir, "hparams_comparison.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ==========================================
# 3. 模型加载、测试集预测与特征提取
# ==========================================
def load_trained_model_and_testloader(
    trained_ckpt: str,
    data_dir: Optional[str] = None,
    batch_size: Optional[int] = None,
    num_workers: int = 8,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, DataLoader, List[str], Dict[str, Any]]:
    """
    完全离线重建已微调模型并加载测试集 DataLoader。
    因为 checkpoint 中已包含完整的 state_dict 与 args，无需再次下载预训练权重。
    """
    ckpt = _torch_load_cpu(trained_ckpt)
    saved_args = ckpt.get("args", {})

    dataset_name = saved_args.get("dataset", "cifar100")
    backbone = saved_args.get("backbone", "vit_large_patch14_dinov2.lvd142m")
    img_size = int(saved_args.get("img_size", 224))
    finetune_mode = saved_args.get("finetune_mode", "lora")
    rank = int(saved_args.get("rank", 16))
    lora_alpha = saved_args.get("lora_alpha", None)
    lora_dropout = float(saved_args.get("lora_dropout", 0.1))
    lora_targets_raw = saved_args.get("lora_targets", "qkv,q_proj,v_proj,proj")
    lora_targets = tuple(k.strip() for k in str(lora_targets_raw).split(",") if k.strip())

    num_classes = 10 if dataset_name == "cifar10" else 100
    print(f"[Eval]   Rebuilding {backbone} ({finetune_mode}, {dataset_name.upper()}, img={img_size})...")

    model = build_model(
        backbone=backbone,
        num_classes=num_classes,
        img_size=img_size,
        ckpt_path=None,
        finetune_mode=finetune_mode,
        lora_rank=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_targets=lora_targets,
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    data_cfg = timm.data.resolve_model_data_config(model)
    test_tf = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=data_cfg["mean"], std=data_cfg["std"]),
        ]
    )

    root = data_dir or saved_args.get("data_dir", "./data")
    ds_cls = torchvision.datasets.CIFAR10 if dataset_name == "cifar10" else torchvision.datasets.CIFAR100
    test_set = ds_cls(root=root, train=False, download=True, transform=test_tf)
    class_names = list(test_set.classes)

    eval_bs = batch_size or max(64, int(saved_args.get("batch_size", 128)))
    test_loader = DataLoader(
        test_set,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return model, test_loader, class_names, ckpt


def _extract_pre_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """提取 timm 模型分类头之前的池化表征向量（供 t-SNE 使用）。"""
    feats = model.forward_features(x)
    if hasattr(model, "forward_head"):
        pre_logits = model.forward_head(feats, pre_logits=True)
    else:
        pre_logits = feats
    if pre_logits.ndim > 2:
        pre_logits = pre_logits.mean(dim=tuple(range(2, pre_logits.ndim)))
    return pre_logits


@torch.no_grad()
def collect_predictions_and_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在测试集上单次遍历同时收集真实标签、预测类别与倒数第二层特征向量。"""
    model.eval()
    use_cuda_amp = device.type == "cuda"
    y_true_list, y_pred_list, feat_list = [], [], []

    for x, y in tqdm(loader, desc="Extracting Preds & Feats", ncols=100):
        x = x.to(device, non_blocking=True)
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else nullcontext()
        with amp_ctx:
            feats = _extract_pre_logits(model, x)
            if use_tta:
                logits = 0.5 * (model(x) + model(x.flip(-1)))
            else:
                logits = model(x)

        y_true_list.append(y.numpy())
        y_pred_list.append(logits.argmax(dim=1).cpu().numpy())
        feat_list.append(feats.float().cpu().numpy())

    return (
        np.concatenate(y_true_list, axis=0),
        np.concatenate(y_pred_list, axis=0),
        np.concatenate(feat_list, axis=0),
    )


# ==========================================
# 4. 混淆矩阵与各类别准确率可视化 (Seaborn)
# ==========================================
def plot_confusion_matrix_and_class_acc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    out_dir: str,
    dataset_name: str,
    show: bool = False,
) -> List[str]:
    """
    绘制各类别混淆矩阵热力图 + 各类别准确率分布图。
    - CIFAR-10: 全 10×10 归一化+计数双行标注热力图 + 10 类准确率柱状图
    - CIFAR-100: 全 100×100 高清热力图 + Top-20 易错类子混淆矩阵 + Top-15 最易混淆类对 + Best/Worst-15 准确率对比
    """
    sns.set_theme(style="white", context="notebook")
    saved_files: List[str] = []
    num_classes = len(class_names)
    overall_acc = 100.0 * float((y_true == y_pred).mean())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = 100.0 * cm / row_sums
    per_class_acc = np.diag(cm_norm)

    # --- 图 1：全局混淆矩阵 ---
    if num_classes <= 20:
        annot = np.empty_like(cm, dtype=object)
        for i in range(num_classes):
            for j in range(num_classes):
                annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})"

        fig, ax = plt.subplots(figsize=(11, 9.5))
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            square=True,
            linewidths=0.5,
            linecolor="#e2e8f0",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={"label": "Recall / Row-Normalized (%)"},
            ax=ax,
        )
        ax.set_title(
            f"{dataset_name.upper()} Confusion Matrix (Overall Top-1 Acc: {overall_acc:.2f}%)",
            fontsize=14,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)
    else:
        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(
            cm_norm,
            annot=False,
            cmap="mako_r",
            vmin=0,
            vmax=100,
            square=True,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={"label": "Recall / Row-Normalized (%)", "shrink": 0.8},
            ax=ax,
        )
        ax.set_title(
            f"{dataset_name.upper()} Full {num_classes}x{num_classes} Confusion Matrix "
            f"(Overall Top-1 Acc: {overall_acc:.2f}%)",
            fontsize=15,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=12, fontweight="bold")
        ax.tick_params(axis="both", labelsize=6)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)

    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plt.tight_layout()
    fig.savefig(cm_path, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    saved_files.append(cm_path)

    # --- 图 1b（仅 CIFAR-100 等多类数据集）：Top-20 最难分类子混淆矩阵 + Top-15 最易混淆类对 ---
    if num_classes > 20:
        worst_idx = np.argsort(per_class_acc)[:20]
        sub_cm = cm_norm[np.ix_(worst_idx, worst_idx)]
        sub_names = [class_names[i] for i in worst_idx]

        # 统计非对角线最常发生的混淆对
        cm_off = cm.copy()
        np.fill_diagonal(cm_off, 0)
        flat_top = np.argsort(cm_off.ravel())[::-1][:15]
        pair_labels, pair_counts = [], []
        for flat_i in flat_top:
            r, c = divmod(int(flat_i), num_classes)
            cnt = int(cm_off[r, c])
            if cnt <= 0:
                break
            pair_labels.append(f"{class_names[r]}  ->  {class_names[c]}")
            pair_counts.append(cnt)

        sns.set_theme(style="whitegrid", context="notebook")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
        sns.heatmap(
            sub_cm,
            annot=True,
            fmt=".0f",
            cmap="Reds",
            vmin=0,
            vmax=100,
            square=True,
            linewidths=0.4,
            xticklabels=sub_names,
            yticklabels=sub_names,
            cbar_kws={"label": "Row-Normalized (%)"},
            ax=ax1,
        )
        ax1.set_title("Top-20 Hardest Classes Sub-Confusion Matrix (%)", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Predicted Class")
        ax1.set_ylabel("True Class")
        ax1.tick_params(axis="x", rotation=45)

        if pair_labels:
            _safe_barplot(x=pair_counts, y=pair_labels, palette="rocket", ax=ax2)
            for i, v in enumerate(pair_counts):
                ax2.text(v + 0.15, i, str(v), va="center", fontsize=9, fontweight="bold")
        ax2.set_title("Top-15 Most Confused Class Pairs (True -> Pred)", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Misclassified Samples Count")
        ax2.set_ylabel("")

        hard_path = os.path.join(out_dir, "confusion_matrix_top_confused.png")
        plt.tight_layout()
        fig.savefig(hard_path, dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        saved_files.append(hard_path)

    # --- 图 2：各类别 Top-1 准确率柱状图 ---
    sns.set_theme(style="whitegrid", context="notebook")
    order = np.argsort(per_class_acc)
    if num_classes <= 20:
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_names = [class_names[i] for i in order]
        sorted_vals = per_class_acc[order]
        _safe_barplot(x=sorted_vals, y=sorted_names, palette="viridis", ax=ax)
        ax.axvline(overall_acc, color="crimson", linestyle="--", linewidth=1.5, label=f"Mean: {overall_acc:.2f}%")
        for i, v in enumerate(sorted_vals):
            ax.text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")
        ax.set_xlim(max(0.0, float(sorted_vals.min()) - 5.0), 102.5)
        ax.set_title(f"{dataset_name.upper()} Per-Class Top-1 Accuracy", fontsize=13, fontweight="bold")
        ax.set_xlabel("Accuracy (%)")
        ax.set_ylabel("Class")
        ax.legend(loc="lower right")
    else:
        fig, (ax_w, ax_b) = plt.subplots(1, 2, figsize=(16, 7))
        worst15 = order[:15]
        best15 = order[-15:][::-1]

        w_names = [class_names[i] for i in worst15]
        w_vals = per_class_acc[worst15]
        _safe_barplot(x=w_vals, y=w_names, palette="Reds_r", ax=ax_w)
        ax_w.axvline(overall_acc, color="navy", linestyle="--", linewidth=1.3, label=f"Mean: {overall_acc:.2f}%")
        for i, v in enumerate(w_vals):
            ax_w.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax_w.set_xlim(0, 105)
        ax_w.set_title("Bottom-15 Hardest Classes", fontsize=13, fontweight="bold")
        ax_w.set_xlabel("Accuracy (%)")
        ax_w.legend(loc="lower right")

        b_names = [class_names[i] for i in best15]
        b_vals = per_class_acc[best15]
        _safe_barplot(x=b_vals, y=b_names, palette="Greens_r", ax=ax_b)
        ax_b.axvline(overall_acc, color="navy", linestyle="--", linewidth=1.3, label=f"Mean: {overall_acc:.2f}%")
        for i, v in enumerate(b_vals):
            ax_b.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
        ax_b.set_xlim(max(0.0, float(b_vals.min()) - 8.0), 103)
        ax_b.set_title("Top-15 Best Classes", fontsize=13, fontweight="bold")
        ax_b.set_xlabel("Accuracy (%)")
        ax_b.legend(loc="lower right")
        fig.suptitle(f"{dataset_name.upper()} Per-Class Top-1 Accuracy Extremes", fontsize=14, fontweight="bold")

    acc_path = os.path.join(out_dir, "per_class_accuracy.png")
    plt.tight_layout()
    fig.savefig(acc_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    saved_files.append(acc_path)

    return saved_files


# ==========================================
# 5. 特征空间 t-SNE 可视化 (Seaborn)
# ==========================================
def _stratified_subsample(
    features: np.ndarray,
    labels: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """按类别分层均匀采样，保证 t-SNE 既高效又覆盖全部类别。"""
    if max_samples <= 0 or len(labels) <= max_samples:
        return features, labels

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class = max(1, max_samples // len(classes))
    selected = []
    for c in classes:
        idx = np.where(labels == c)[0]
        take = min(len(idx), per_class)
        selected.append(rng.choice(idx, size=take, replace=False))
    indices = np.concatenate(selected)
    return features[indices], labels[indices]


def plot_tsne(
    features: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    out_dir: str,
    dataset_name: str,
    max_samples: int = 3000,
    perplexity: float = 30.0,
    focus_classes: int = 15,
    seed: int = 42,
    show: bool = False,
) -> str:
    """
    对模型倒数第二层特征执行 PCA 预降维 + 2D t-SNE，并使用 Seaborn 绘制聚类散点图。
    - CIFAR-10: 全 10 类清晰图例 + 类中心文字标注
    - CIFAR-100: 双面板（左图：100 类全局流形；右图：聚焦前 N 类的带图例与类中心视图）
    """
    sns.set_theme(style="whitegrid", context="notebook")
    feats_sub, labels_sub = _stratified_subsample(features, y_true, max_samples=max_samples, seed=seed)
    num_classes = len(class_names)

    # 先用 PCA 降至 50 维（t-SNE 官方推荐做法：降噪且显著加速）
    pca_dim = min(50, feats_sub.shape[1], feats_sub.shape[0] - 1)
    if feats_sub.shape[1] > pca_dim:
        print(f"[t-SNE]  Running PCA ({feats_sub.shape[1]} -> {pca_dim}) on {len(labels_sub)} samples...")
        feats_reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(feats_sub)
    else:
        feats_reduced = feats_sub

    eff_perplexity = min(perplexity, max(5.0, (len(labels_sub) - 1) / 3.0))
    print(f"[t-SNE]  Running 2D t-SNE (perplexity={eff_perplexity:.1f})...")
    tsne = TSNE(
        n_components=2,
        perplexity=eff_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    emb = tsne.fit_transform(feats_reduced)

    if num_classes <= 20:
        fig, ax = plt.subplots(figsize=(11.5, 9))
        label_texts = [class_names[i] for i in labels_sub]
        sns.scatterplot(
            x=emb[:, 0],
            y=emb[:, 1],
            hue=label_texts,
            hue_order=class_names,
            palette="tab10" if num_classes <= 10 else "tab20",
            s=22,
            alpha=0.78,
            linewidth=0,
            ax=ax,
        )
        # 标注每个类别的质心名称
        for cid, cname in enumerate(class_names):
            mask = labels_sub == cid
            if mask.any():
                cx, cy = np.median(emb[mask, 0]), np.median(emb[mask, 1])
                ax.text(
                    cx,
                    cy,
                    cname,
                    fontsize=9,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, edgecolor="none"),
                )
        ax.set_title(
            f"{dataset_name.upper()} Feature Space t-SNE ({len(labels_sub)} Test Samples)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("t-SNE Dim 1")
        ax.set_ylabel("t-SNE Dim 2")
        ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=1.4, frameon=True)
    else:
        fig, (ax_all, ax_sub) = plt.subplots(1, 2, figsize=(20, 8.5))

        # 左图：全部 100 类全局流形分布
        sns.scatterplot(
            x=emb[:, 0],
            y=emb[:, 1],
            hue=labels_sub,
            palette=sns.color_palette("husl", num_classes),
            s=14,
            alpha=0.72,
            linewidth=0,
            legend=False,
            ax=ax_all,
        )
        ax_all.set_title(
            f"{dataset_name.upper()} All {num_classes} Classes t-SNE ({len(labels_sub)} Samples)",
            fontsize=13,
            fontweight="bold",
        )
        ax_all.set_xlabel("t-SNE Dim 1")
        ax_all.set_ylabel("t-SNE Dim 2")

        # 右图：均匀选取 focus_classes 个代表类别，带清晰图例与质心标注
        k = min(focus_classes, num_classes)
        chosen_ids = np.linspace(0, num_classes - 1, k, dtype=int).tolist()
        mask_focus = np.isin(labels_sub, chosen_ids)
        emb_f = emb[mask_focus]
        lbl_f = labels_sub[mask_focus]
        chosen_names = [class_names[i] for i in chosen_ids]
        lbl_f_names = [class_names[i] for i in lbl_f]

        # 背景灰点展示全局结构
        ax_sub.scatter(emb[:, 0], emb[:, 1], c="#e2e8f0", s=8, alpha=0.35, linewidths=0)
        sns.scatterplot(
            x=emb_f[:, 0],
            y=emb_f[:, 1],
            hue=lbl_f_names,
            hue_order=chosen_names,
            palette="tab20" if k > 10 else "tab10",
            s=28,
            alpha=0.88,
            linewidth=0,
            ax=ax_sub,
        )
        for cid in chosen_ids:
            m = lbl_f == cid
            if m.any():
                cx, cy = np.median(emb_f[m, 0]), np.median(emb_f[m, 1])
                ax_sub.text(
                    cx,
                    cy,
                    class_names[cid],
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.8, edgecolor="none"),
                )
        ax_sub.set_title(f"Highlighted {k} Representative Classes (with Labels)", fontsize=13, fontweight="bold")
        ax_sub.set_xlabel("t-SNE Dim 1")
        ax_sub.set_ylabel("t-SNE Dim 2")
        ax_sub.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, markerscale=1.3)

    out_path = os.path.join(out_dir, "tsne_features.png")
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ==========================================
# 6. CLI 入口
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10/100 独立 Seaborn 可视化分析工具")
    parser.add_argument(
        "--log_paths",
        type=str,
        nargs="+",
        default=None,
        help="一个或多个训练日志 (.json) 或内嵌 history 的检查点 (.pth)，用于绘制 TensorBoard 风格训练曲线",
    )
    parser.add_argument(
        "--trained_ckpt",
        type=str,
        default=None,
        help="已微调完成的模型检查点 (.pth)，用于绘制混淆矩阵、各类别准确率与 t-SNE",
    )
    parser.add_argument("--data_dir", type=str, default=None, help="数据集目录（默认读取 checkpoint 中记录的路径）")
    parser.add_argument("--batch_size", type=int, default=None, help="推理提取特征时的批大小")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader 工作进程数")
    parser.add_argument("--no_tta", action="store_true", help="评估混淆矩阵时关闭 2-View TTA")
    parser.add_argument("--smooth", type=float, default=0.6, help="TensorBoard 风格 EMA 平滑系数 (0~0.99)")
    parser.add_argument("--tsne_samples", type=int, default=3000, help="t-SNE 分层采样样本数（0 表示全部 10000 张）")
    parser.add_argument("--tsne_perplexity", type=float, default=30.0, help="t-SNE perplexity 参数")
    parser.add_argument("--tsne_focus_classes", type=int, default=15, help="CIFAR-100 右侧高亮图例展示的类别数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--out_dir", type=str, default="./outputs", help="可视化图片输出目录")
    parser.add_argument("--show", action="store_true", help="绘制完成后弹窗交互显示图像")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.log_paths and not args.trained_ckpt:
        raise SystemExit("请至少指定 --log_paths（训练曲线）或 --trained_ckpt（混淆矩阵 + t-SNE）之一。")

    os.makedirs(args.out_dir, exist_ok=True)
    generated: List[str] = []

    # 1. 训练过程与超参数可视化（TensorBoard 风格）
    log_sources = list(args.log_paths) if args.log_paths else []
    if not log_sources and args.trained_ckpt:
        # 若未单独传 --log_paths，尝试直接从 --trained_ckpt 内嵌的 history 读取
        ckpt_preview = _torch_load_cpu(args.trained_ckpt)
        if "history" in ckpt_preview:
            log_sources = [args.trained_ckpt]

    if log_sources:
        runs = [load_run_log(p) for p in log_sources]
        dash_path = plot_training_dashboard(
            runs,
            out_dir=args.out_dir,
            smooth_weight=args.smooth,
            show=args.show,
        )
        generated.append(dash_path)
        if len(runs) > 1:
            generated.append(os.path.join(args.out_dir, "hparams_comparison.png"))

    # 2. 混淆矩阵 + 各类别准确率 + 特征空间 t-SNE
    if args.trained_ckpt:
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        if use_cuda:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            amp_dtype = torch.float32

        model, test_loader, class_names, ckpt = load_trained_model_and_testloader(
            trained_ckpt=args.trained_ckpt,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        saved_args = ckpt.get("args", {})
        dataset_name = saved_args.get("dataset", "cifar100")
        use_tta = (not args.no_tta) and (not saved_args.get("no_tta", False))

        y_true, y_pred, features = collect_predictions_and_features(
            model=model,
            loader=test_loader,
            device=device,
            amp_dtype=amp_dtype,
            use_tta=use_tta,
        )

        cm_files = plot_confusion_matrix_and_class_acc(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            out_dir=args.out_dir,
            dataset_name=dataset_name,
            show=args.show,
        )
        generated.extend(cm_files)

        tsne_path = plot_tsne(
            features=features,
            y_true=y_true,
            class_names=class_names,
            out_dir=args.out_dir,
            dataset_name=dataset_name,
            max_samples=args.tsne_samples,
            perplexity=args.tsne_perplexity,
            focus_classes=args.tsne_focus_classes,
            seed=args.seed,
            show=args.show,
        )
        generated.append(tsne_path)

    print("\n[Done] Generated visualizations:")
    for p in generated:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
