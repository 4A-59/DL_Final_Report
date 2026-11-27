"""
模型构建与微调工具模块 (models.py)

职责：
1. 实现纯 PyTorch 极简 LoRA 线性层 (LoRALinear) 与自动注入逻辑 (inject_lora)
2. 提供参数冻结/解冻、参数量统计等通用微调辅助函数
3. 提供统一的模型构建入口 (build_model)，支持 timm 预训练模型、本地离线权重以及多种微调模式
"""

import math
import os
from typing import Iterable, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. 纯 PyTorch 极简 LoRA 层
# ==========================================
class LoRALinear(nn.Module):
    """为冻结的 nn.Linear 注入低秩旁路适配器 (Low-Rank Adaptation)。"""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.empty(r, base_linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return base_out + lora_out


# ==========================================
# 2. 分类头识别与微调工具函数
# ==========================================
def _get_classifier_prefixes(model: nn.Module) -> Tuple[str, ...]:
    """从 timm 模型配置中推断分类头模块名称前缀，兼容 ViT / ConvNeXt / ResNet 等结构。"""
    prefixes = {"head"}
    default_cfg = getattr(model, "default_cfg", None) or {}
    clf = default_cfg.get("classifier")
    if isinstance(clf, str) and clf:
        prefixes.add(clf)
        prefixes.add(clf.split(".")[0])
    elif isinstance(clf, (list, tuple)):
        for item in clf:
            if isinstance(item, str) and item:
                prefixes.add(item)
                prefixes.add(item.split(".")[0])
    return tuple(prefixes)


def _is_classifier_name(name: str, prefixes: Tuple[str, ...]) -> bool:
    """判断某个模块名或参数名是否属于分类头。"""
    for prefix in prefixes:
        if name == prefix or name.startswith(f"{prefix}."):
            return True
    return "head" in name.split(".")


def freeze_backbone_unfreeze_head(model: nn.Module) -> None:
    """冻结主干网络参数，仅解冻分类头 (Linear Probe 模式)。"""
    for p in model.parameters():
        p.requires_grad = False

    clf_prefixes = _get_classifier_prefixes(model)
    for name, p in model.named_parameters():
        if _is_classifier_name(name, clf_prefixes):
            p.requires_grad = True


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.1,
    target_keywords: Iterable[str] = ("qkv", "q_proj", "v_proj", "proj"),
) -> int:
    """
    冻结全网参数，将匹配关键词的 nn.Linear 替换为 LoRALinear，并解冻分类头。

    Args:
        model: 待注入 LoRA 的模型
        r: LoRA 低秩维度
        alpha: LoRA 缩放系数
        dropout: LoRA 分支输入 Dropout 比例
        target_keywords: 目标线性层名称匹配关键词

    Returns:
        成功替换的线性层数量
    """
    for p in model.parameters():
        p.requires_grad = False

    clf_prefixes = _get_classifier_prefixes(model)
    target_keywords = tuple(target_keywords)
    replaced = 0

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(k in name for k in target_keywords):
            if _is_classifier_name(name, clf_prefixes):
                continue
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
            replaced += 1

    # 解冻分类头
    for name, p in model.named_parameters():
        if _is_classifier_name(name, clf_prefixes):
            p.requires_grad = True

    return replaced


def count_parameters(model: nn.Module) -> Tuple[float, float]:
    """统计模型总参数量与可训练参数量（单位：Million / M）。"""
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total_m, trainable_m


# ==========================================
# 3. 统一模型构建入口
# ==========================================
def build_model(
    backbone: str,
    num_classes: int,
    img_size: int = 224,
    ckpt_path: Optional[str] = None,
    finetune_mode: str = "lora",
    lora_rank: int = 16,
    lora_alpha: Optional[int] = None,
    lora_dropout: float = 0.1,
    lora_targets: Iterable[str] = ("qkv", "q_proj", "v_proj", "proj"),
    pretrained: bool = True,
) -> nn.Module:
    """
    创建 timm 模型并应用指定的微调策略。

    Args:
        backbone: timm 模型名称
        num_classes: 分类类别数 (CIFAR-10 为 10，CIFAR-100 为 100)
        img_size: 输入图像分辨率（对 ViT/DINOv2/EVA-02 等支持动态位置编码的模型生效）
        ckpt_path: 本地预训练权重文件路径 (.safetensors / .pth)，指定后离线加载
        finetune_mode: 微调方式，可选 "lora" | "linear" | "full"
        lora_rank: LoRA 秩 r
        lora_alpha: LoRA 缩放系数，默认为 2 * lora_rank
        lora_dropout: LoRA dropout 比例
        lora_targets: LoRA 注入的目标线性层名称关键词
        pretrained: 是否加载预训练权重

    Returns:
        配置好可训练参数的 PyTorch 模型
    """
    create_kwargs = dict(
        pretrained=pretrained,
        num_classes=num_classes,
    )

    if ckpt_path:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"找不到本地权重文件: {ckpt_path}")
        create_kwargs["pretrained"] = True
        create_kwargs["pretrained_cfg_overlay"] = dict(file=ckpt_path)
        print(f"[Model]  Loading {backbone} from LOCAL file: {ckpt_path} (img_size={img_size})...")
    elif pretrained:
        print(f"[Model]  Loading {backbone} from HF Hub (img_size={img_size})...")
    else:
        print(f"[Model]  Building {backbone} from scratch (img_size={img_size})...")

    # ViT / DINOv2 / EVA-02 等模型支持 img_size 参数；ConvNeXt / ResNet 等 CNN 若不接收则自动回退
    try:
        model = timm.create_model(backbone, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(backbone, **create_kwargs)

    # 按指定模式设置参数微调范围
    if finetune_mode == "lora":
        alpha = lora_alpha if lora_alpha is not None else lora_rank * 2
        replaced = inject_lora(
            model,
            r=lora_rank,
            alpha=alpha,
            dropout=lora_dropout,
            target_keywords=lora_targets,
        )
        total_m, train_m = count_parameters(model)
        print(
            f"[LoRA]   Injected into {replaced} linear layers (r={lora_rank}, alpha={alpha}) | "
            f"Trainable: {train_m:.2f}M / {total_m:.1f}M ({100.0 * train_m / total_m:.2f}%)"
        )
        if replaced == 0:
            print(
                f"[Warn]   未找到匹配 {tuple(lora_targets)} 的线性层，当前仅微调分类头。"
                f"如使用 CNN（如 ConvNeXt），可通过 --lora_targets 指定目标层关键词（如 fc1,fc2）。"
            )
    elif finetune_mode == "linear":
        freeze_backbone_unfreeze_head(model)
        total_m, train_m = count_parameters(model)
        print(
            f"[Mode]   Linear Probe (Head Only) | "
            f"Trainable: {train_m:.2f}M / {total_m:.1f}M ({100.0 * train_m / total_m:.2f}%)"
        )
    elif finetune_mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        total_m, train_m = count_parameters(model)
        print(
            f"[Mode]   Full Fine-tuning | "
            f"Trainable: {train_m:.2f}M / {total_m:.1f}M ({100.0 * train_m / total_m:.2f}%)"
        )
    else:
        raise ValueError(f"不支持的微调模式: {finetune_mode}，可选: lora / linear / full")

    return model
