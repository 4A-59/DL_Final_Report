"""
CIFAR-10 / CIFAR-100 课程作业示范主程序 (main.py)

职责：
1. 解析命令行超参数、实验数据集 (cifar10 / cifar100) 与指定模型配置
2. 构建数据增强管道与 DataLoader
3. 调用 models.py 构建模型并配置微调策略（LoRA / Linear Probe / 全量微调）
4. 配置优化器与 Cosine + Warmup 学习率调度器
5. 控制整个多 Epoch 训练与评估进程（调用 trainer.py），记录训练过程指标日志（供 visualize.py 使用）并可选保存最优权重

运行示例：
    # CIFAR-100 + DINOv2-Large + LoRA（使用本地离线权重并记录训练日志）
    python main.py --dataset cifar100 \\
        --backbone vit_large_patch14_dinov2.lvd142m \\
        --ckpt_path ./weights/dinov2_large.safetensors \\
        --epochs 10 --batch_size 128 --lr 5e-4 \\
        --save_path ./checkpoints/cifar100_dinov2_l_lora.pth \\
        --log_path ./logs/cifar100_dinov2_l_lora.json
"""

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, Tuple

import timm
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from models import build_model, count_parameters
from trainer import evaluate, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10/100 课程作业示范训练主程序")

    # 数据集与数据加载参数
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["cifar10", "cifar100"],
        default="cifar100",
        help="选择实验数据集: cifar10 或 cifar100 (默认: cifar100)",
    )
    parser.add_argument("--data_dir", type=str, default="./data", help="数据集存放根目录")
    parser.add_argument("--img_size", type=int, default=224, help="输入图像尺寸")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader 并行工作进程数")

    # 模型与微调参数
    parser.add_argument(
        "--backbone",
        type=str,
        default="vit_large_patch14_dinov2.lvd142m",
        help="timm 模型名，如 vit_large_patch14_dinov2.lvd142m / eva02_base_patch14_448.mim_in22k_ft_in22k_in1k / convnext_base.fb_in22k",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="本地预训练权重路径 (.safetensors/.pth)，指定后完全离线加载",
    )
    parser.add_argument(
        "--finetune_mode",
        type=str,
        choices=["lora", "linear", "full"],
        default="lora",
        help="微调方式: lora (LoRA微调) / linear (仅分类头) / full (全量微调)",
    )
    parser.add_argument("--rank", type=int, default=16, help="LoRA 低秩维度 r")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA 缩放系数 alpha (默认 2 * rank)")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA 分支 Dropout")
    parser.add_argument(
        "--lora_targets",
        type=str,
        default="qkv,q_proj,v_proj,proj",
        help="LoRA 注入目标线性层关键词（英文逗号分隔）",
    )

    # 训练超参数
    parser.add_argument("--epochs", type=int, default=10, help="总训练轮数")
    parser.add_argument("--batch_size", type=int, default=128, help="训练批大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW 权重衰减")
    parser.add_argument("--warmup_epochs", type=float, default=1.0, help="线性预热轮数")
    parser.add_argument("--mixup_alpha", type=float, default=0.4, help="Mixup Beta 参数，设为 0 关闭")
    parser.add_argument("--mixup_prob", type=float, default=0.5, help="Mixup 触发概率")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="标签平滑系数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪范数阈值")
    parser.add_argument("--no_tta", action="store_true", help="关闭测试时 2-View 水平翻转 TTA")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（保证作业结果可复现）")

    # 保存与可视化日志参数
    parser.add_argument("--save_path", type=str, default=None, help="可选：最优模型权重保存路径 (.pth)")
    parser.add_argument(
        "--log_path",
        type=str,
        default=None,
        help="可选：训练过程指标日志保存路径 (.json)，供 visualize.py 生成类似 TensorBoard 的训练曲线",
    )
    parser.add_argument("--log_interval", type=int, default=10, help="每隔多少个 step 记录一次训练日志")
    parser.add_argument("--run_name", type=str, default=None, help="实验名称（默认由数据集与模型名自动生成）")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """固定随机种子以提升实验可复现性。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(
    dataset_name: str,
    data_dir: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
    data_cfg: Dict,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, int]:
    """根据数据集名称与模型均值/方差构建训练与测试 DataLoader。"""
    train_tf = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=data_cfg["mean"], std=data_cfg["std"]),
        ]
    )
    test_tf = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=data_cfg["mean"], std=data_cfg["std"]),
        ]
    )

    if dataset_name == "cifar10":
        ds_cls = torchvision.datasets.CIFAR10
        num_classes = 10
    elif dataset_name == "cifar100":
        ds_cls = torchvision.datasets.CIFAR100
        num_classes = 100
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

    train_set = ds_cls(root=data_dir, train=True, download=True, transform=train_tf)
    test_set = ds_cls(root=data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader, num_classes


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """构建带线性预热的余弦退火学习率调度器。"""

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_json_atomic(data: Dict[str, Any], path: str) -> None:
    """以原子替换方式写入 JSON，避免训练中途读取日志时遇到半写文件。"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # 1. 设备与混合精度配置（自动适配 A100 BF16 / V100 FP16 / CPU）
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=not use_bf16)
        if use_bf16:
            torch.set_float32_matmul_precision("high")
        precision_str = "BF16" if use_bf16 else "FP16 + GradScaler"
        device_name = torch.cuda.get_device_name(0)
    else:
        amp_dtype = torch.float32
        scaler = None
        precision_str = "FP32 (CPU)"
        device_name = "CPU"

    num_classes = 10 if args.dataset == "cifar10" else 100
    print(f"\n[Device] {device_name} | Precision: {precision_str}")
    print(f"[Task]   Dataset: {args.dataset.upper()} ({num_classes} classes) | Mode: {args.finetune_mode}")

    # 2. 构建模型并注入微调结构
    lora_targets = tuple(k.strip() for k in args.lora_targets.split(",") if k.strip())
    model = build_model(
        backbone=args.backbone,
        num_classes=num_classes,
        img_size=args.img_size,
        ckpt_path=args.ckpt_path,
        finetune_mode=args.finetune_mode,
        lora_rank=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=lora_targets,
    )
    model = model.to(device)
    total_m, train_m = count_parameters(model)

    # 3. 构建数据集与 DataLoader
    data_cfg = timm.data.resolve_model_data_config(model)
    train_loader, test_loader, num_classes = build_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_cfg=data_cfg,
        pin_memory=use_cuda,
    )

    # 4. 配置优化器（仅优化 requires_grad=True 的参数）与学习率调度器
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_epochs * len(train_loader))
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    # 5. 初始化训练指标记录器（供 visualize.py 读取绘制类似 TensorBoard 的训练过程图）
    short_backbone = args.backbone.split(".")[0]
    run_name = args.run_name or f"{args.dataset}_{short_backbone}_{args.finetune_mode}_img{args.img_size}"
    history: Dict[str, Any] = {
        "run_name": run_name,
        "hparams": {
            **vars(args),
            "lora_alpha": args.lora_alpha if args.lora_alpha is not None else args.rank * 2,
            "num_classes": num_classes,
            "use_tta": not args.no_tta,
            "device": device_name,
            "precision": precision_str,
            "total_params_m": round(total_m, 3),
            "trainable_params_m": round(train_m, 3),
            "trainable_ratio_pct": round(100.0 * train_m / max(total_m, 1e-9), 3),
            "steps_per_epoch": len(train_loader),
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
        },
        "steps": [],
        "epochs": [],
    }

    # 6. 训练主循环（按 Epoch 调用 trainer.train_one_epoch 与 trainer.evaluate）
    use_tta = not args.no_tta
    eval_tag = "Test Acc (TTA)" if use_tta else "Test Acc"
    t0 = time.time()
    best_acc = 0.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        train_loss, step_logs, global_step = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            amp_dtype=amp_dtype,
            num_classes=num_classes,
            epoch=epoch,
            total_epochs=args.epochs,
            trainable_params=trainable_params,
            mixup_alpha=args.mixup_alpha,
            mixup_prob=args.mixup_prob,
            label_smoothing=args.label_smoothing,
            grad_clip=args.grad_clip,
            global_step=global_step,
            log_interval=args.log_interval,
            return_details=True,
        )
        train_elapsed = max(time.time() - ep_t0, 1e-6)
        samples_per_sec = (len(train_loader) * args.batch_size) / train_elapsed

        acc = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            amp_dtype=amp_dtype,
            use_tta=use_tta,
        )

        is_best = acc > best_acc
        best_acc = max(best_acc, acc)
        elapsed = time.time() - t0
        gpu_mem_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if use_cuda
            else 0.0
        )

        history["steps"].extend(step_logs)
        history["epochs"].append(
            {
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(train_loss, 5),
                "test_acc": round(acc, 4),
                "best_acc": round(best_acc, 4),
                "lr": float(scheduler.get_last_lr()[0]),
                "epoch_time_s": round(time.time() - ep_t0, 2),
                "elapsed_s": round(elapsed, 2),
                "samples_per_sec": round(samples_per_sec, 1),
                "gpu_mem_mb": round(gpu_mem_mb, 1),
            }
        )

        # 每个 Epoch 实时落盘 JSON，支持训练中/训练后随时用 visualize.py 查看曲线
        if args.log_path:
            _save_json_atomic(history, args.log_path)

        if is_best and args.save_path:
            save_dir = os.path.dirname(args.save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "args": vars(args),
                    "history": history,
                    "state_dict": model.state_dict(),
                },
                args.save_path,
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {train_loss:.3f} | "
            f"{eval_tag}: {acc:.2f}% | Best: {best_acc:.2f}% | Elapsed: {elapsed:.1f}s"
        )

    if args.log_path:
        print(f"[Log]    Training metrics saved to: {args.log_path}")
    print(
        f"\n[Finished] Best {args.dataset.upper()} Top-1 Acc: {best_acc:.2f}% "
        f"(Total Time: {time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
