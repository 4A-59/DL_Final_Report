"""
单 Epoch 训练与评估模块 (trainer.py)

职责：
1. 提供 GPU 端轻量 Mixup 与 Label Smoothing (gpu_mixup)
2. 负责单个 Epoch 的前向传播、反向传播、梯度裁剪、优化器与调度器更新及进度条展示 (train_one_epoch)
   - 同时支持采集 step 级训练指标（Loss / LR / Grad Norm / Grad Scale / 超参数），供 visualize.py 绘图
3. 负责验证/测试集评估，支持 2-View 水平翻转 TTA (evaluate)
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


# ==========================================
# 1. GPU 端轻量 Mixup（避免拖慢 CPU DataLoader）
# ==========================================
def gpu_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int = 100,
    alpha: float = 0.4,
    p: float = 0.5,
    label_smoothing: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在 GPU 上执行 Label Smoothing 与可选 Mixup 数据增强。"""
    y_soft = (
        F.one_hot(y, num_classes).float() * (1.0 - label_smoothing)
        + (label_smoothing / num_classes)
    )
    if alpha <= 0.0 or p <= 0.0 or torch.rand(1).item() > p:
        return x, y_soft

    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    perm = torch.randperm(x.size(0), device=x.device)
    x = lam * x + (1.0 - lam) * x[perm]
    y_soft = lam * y_soft + (1.0 - lam) * y_soft[perm]
    return x, y_soft


def _compute_grad_norm(params: List[nn.Parameter]) -> float:
    """在不裁剪梯度的情况下计算可训练参数的总 L2 梯度范数。"""
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2)
    return float(total_norm.item())


# ==========================================
# 2. 单 Epoch 训练函数
# ==========================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    num_classes: int,
    epoch: int,
    total_epochs: int,
    trainable_params: Optional[Iterable[nn.Parameter]] = None,
    mixup_alpha: float = 0.4,
    mixup_prob: float = 0.5,
    label_smoothing: float = 0.1,
    grad_clip: float = 1.0,
    global_step: int = 0,
    log_interval: int = 10,
    return_details: bool = False,
) -> Union[float, Tuple[float, List[Dict[str, Any]], int]]:
    """
    执行单个 Epoch 的完整训练流程。

    Args:
        model: 待训练模型
        loader: 训练集 DataLoader
        optimizer: 优化器
        scheduler: 按 step 更新的学习率调度器（可为 None）
        scaler: 混合精度梯度缩放器 (FP16 时启用，BF16/CPU 时自动旁路)
        device: 训练设备 (cuda / cpu)
        amp_dtype: 自动混合精度数据类型 (torch.bfloat16 / torch.float16)
        num_classes: 数据集类别数 (CIFAR-10 为 10，CIFAR-100 为 100)
        epoch: 当前 Epoch 编号（从 1 开始）
        total_epochs: 总训练 Epoch 数
        trainable_params: 参与梯度裁剪的可训练参数列表，默认为模型中 requires_grad=True 的参数
        mixup_alpha: Mixup Beta 分布参数，<=0 时关闭 Mixup
        mixup_prob: 触发 Mixup 的概率
        label_smoothing: 标签平滑系数
        grad_clip: 梯度范数裁剪阈值，<=0 时不裁剪
        global_step: 进入本 Epoch 前的全局迭代步数（用于记录时序曲线）
        log_interval: 每隔多少个 step 记录一次详细指标（默认 10）
        return_details: 为 True 时返回 (avg_loss, step_logs, global_step)，否则仅返回 avg_loss

    Returns:
        return_details=False: 当前 Epoch 的平均训练损失 (float)
        return_details=True:  (avg_loss, step_logs, updated_global_step)
    """
    model.train()
    if trainable_params is None:
        param_list = [p for p in model.parameters() if p.requires_grad]
    else:
        param_list = list(trainable_params)

    use_cuda_amp = device.type == "cuda"
    num_batches = max(1, len(loader))
    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs}", ncols=105, leave=False)
    running_loss = 0.0
    step_logs: List[Dict[str, Any]] = []

    for step, (x, y) in enumerate(pbar, 1):
        global_step += 1
        should_log = return_details and (
            step == 1 or step == num_batches or (log_interval > 0 and global_step % log_interval == 0)
        )

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x, y_soft = gpu_mixup(
            x,
            y,
            num_classes=num_classes,
            alpha=mixup_alpha,
            p=mixup_prob,
            label_smoothing=label_smoothing,
        )

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else nullcontext()
        with amp_ctx:
            logits = model(x)
            loss = -(y_soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

        grad_norm_val = 0.0
        grad_scale_val = 1.0

        if scaler is not None:
            grad_scale_val = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm_tensor = nn.utils.clip_grad_norm_(param_list, grad_clip)
                grad_norm_val = float(grad_norm_tensor.item())
            elif should_log:
                scaler.unscale_(optimizer)
                grad_norm_val = _compute_grad_norm(param_list)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                grad_norm_tensor = nn.utils.clip_grad_norm_(param_list, grad_clip)
                grad_norm_val = float(grad_norm_tensor.item())
            elif should_log:
                grad_norm_val = _compute_grad_norm(param_list)
            optimizer.step()

        # 记录更新前当前 step 实际使用的学习率
        current_lr = (
            scheduler.get_last_lr()[0]
            if scheduler is not None
            else optimizer.param_groups[0]["lr"]
        )
        if scheduler is not None:
            scheduler.step()

        loss_val = float(loss.item())
        running_loss += loss_val
        avg_so_far = running_loss / step
        pbar.set_postfix(loss=f"{avg_so_far:.3f}", lr=f"{current_lr:.1e}")

        if should_log:
            step_logs.append(
                {
                    "step": global_step,
                    "epoch": epoch,
                    "epoch_progress": round(epoch - 1 + step / num_batches, 4),
                    "loss": round(loss_val, 5),
                    "avg_loss": round(avg_so_far, 5),
                    "lr": float(current_lr),
                    "weight_decay": float(optimizer.param_groups[0].get("weight_decay", 0.0)),
                    "grad_norm": round(grad_norm_val, 5),
                    "grad_scale": grad_scale_val,
                    "mixup_alpha": float(mixup_alpha),
                    "mixup_prob": float(mixup_prob),
                    "label_smoothing": float(label_smoothing),
                }
            )

    avg_loss = running_loss / num_batches
    if return_details:
        return avg_loss, step_logs, global_step
    return avg_loss


# ==========================================
# 3. 验证 / 测试集评估函数（支持 2-View TTA）
# ==========================================
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_tta: bool = True,
) -> float:
    """
    在验证集/测试集上评估模型 Top-1 准确率。

    Args:
        model: 待评估模型
        loader: 测试集 DataLoader
        device: 评估设备
        amp_dtype: 自动混合精度数据类型
        use_tta: 是否开启 2-View 水平翻转测试时增强 (TTA)

    Returns:
        Top-1 准确率百分比 (0.0 ~ 100.0)
    """
    model.eval()
    use_cuda_amp = device.type == "cuda"
    correct, total = 0, 0

    for x, y in tqdm(loader, desc="Evaluating", ncols=95, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else nullcontext()
        with amp_ctx:
            if use_tta:
                logits = 0.5 * (model(x) + model(x.flip(-1)))
            else:
                logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return 100.0 * correct / max(1, total)
