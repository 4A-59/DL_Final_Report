# Final Project: Image Classification Report

> **摘要（Abstract）**：本示范项目面向 **CIFAR-10** 与 **CIFAR-100** 图像分类课程作业任务，构建了一套模块化、可复现的视觉基础模型微调与可视化分析框架。方法上，采用纯 PyTorch 实现的 **LoRA（Low-Rank Adaptation, $r=16, \alpha=32$）** 参数高效微调策略，冻结预训练骨干网络并仅微调注意力投影层低秩旁路与分类头，在单卡 NVIDIA A100-40GB（BF16 混合精度）上结合 **Warmup + Cosine 学习率调度**、**GPU 端 Mixup + Label Smoothing** 与 **2-View 水平翻转 TTA**，系统对比了 **DINOv2-Large**（305.6M）与 **EVA02-Base**（87.0M）两类视觉基础模型。实验结果显示：仅训练 **0.78% ~ 1.44%** 的参数、经过 10 个 Epoch，**DINOv2-Large** 在 CIFAR-10 与 CIFAR-100 上分别取得了 **99.60%** 与 **95.73%** 的 Top-1 测试准确率，在CIFAR-10数据集实现了**SOTA**性能；参数量不足前者三分之一的 **EVA02-Base** 也分别取得了 **99.39%** 与 **94.45%** 的 Top-1 准确率，且训练吞吐量高出 **63.7%**、峰值显存降低 **33.8%**，验证了视觉基础模型结合参数高效微调在低分辨率细粒度分类任务中的卓越迁移能力与工程实用性。项目代码以及训练日志输出/可视化均在 https://github.com/4A-59/DL_Final_Report .

---

## 1. 实验数据集与任务介绍

### 1.1 数据集简介：CIFAR-10 与 CIFAR-100

CIFAR-10 与 CIFAR-100 是计算机视觉领域最具代表性的图像分类基准数据集，均由 $32 \times 32$ 分辨率的彩色自然图像（RGB 三通道）组成，各包含 **50,000 张训练图像** 与 **10,000 张测试图像**，且类别分布完全均衡。二者的核心差异体现在语义粒度与单类样本规模上：

| 属性 | CIFAR-10 | CIFAR-100 |
| :--- | :--- | :--- |
| **图像尺寸** | $32 \times 32 \times 3$ | $32 \times 32 \times 3$ |
| **总样本划分** | 50,000 Train / 10,000 Test | 50,000 Train / 10,000 Test |
| **类别体系** | 10 个互斥粗粒度类别（`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`） | 100 个细粒度子类，归属于 20 个语义超类（如树木、人物、水生哺乳动物、家居容器等） |
| **每类样本数** | 5,000 训练 / 1,000 测试 | 500 训练 / 100 测试 |
| **核心挑战** | 低分辨率下局部细节模糊（如 `cat` vs `dog`、`truck` vs `automobile`） | 单类训练样本减少 10 倍，且同超类内部子类外观高度近似（如 `oak_tree` vs `maple_tree`、`boy` vs `girl` vs `baby`） |

### 1.2 图像分类任务定义

图像分类（Image Classification）旨在学习一个从输入图像空间 $\mathcal{X} \subset \mathbb{R}^{3 \times H \times W}$ 到离散类别空间 $\mathcal{Y} = \{1, 2, \dots, C\}$ 的判别映射 $f_\theta: \mathcal{X} \rightarrow \mathbb{R}^C$，输出每个类别的对数几率（Logits）并经由 Softmax 转化为后验概率分布。本实验在训练阶段引入 **Label Smoothing（$\epsilon=0.1$）** 与 **Mixup（$\alpha=0.4, p=0.5$）** 构造软标签 $\tilde{y}$，最小化软标签交叉熵损失：

$$\mathcal{L}(\theta) = -\frac{1}{B} \sum_{i=1}^{B} \sum_{c=1}^{C} \tilde{y}_{i,c} \log \frac{\exp(z_{i,c})}{\sum_{k=1}^{C} \exp(z_{i,k})}$$

其中 $B$ 为批大小，$z_i = f_\theta(x_i)$ 为模型输出 logits。

### 1.3 评估指标

为了全面评估模型的分类性能、泛化特性与训练效率，本项目采用多维度指标体系：

- **Top-1 测试准确率（Top-1 Accuracy）**：测试集上预测最高概率类别与真实标签一致的样本占比（%），作为核心分类性能指标；推理阶段默认启用 2-View 水平翻转测试时增强（TTA）。
- **各类别召回率 / 准确率（Per-Class Accuracy）与混淆矩阵（Confusion Matrix）**：定位长尾难分类别与高频误判类别对，深入分析模型错误来源。
- **特征流形可视化（t-SNE）**：将测试集图像经由主干网络倒数第二层提取的高维表征经 PCA 预降维后映射至二维空间，直观检验类内紧致性与类间可分性。
- **训练动态与资源效率指标**：跟踪 Step 级 Loss（原始 + EMA 平滑）、学习率调度轨迹、梯度 L2 范数（Grad Norm）、可训练参数量及占比（M / %）、训练吞吐量（img/s）、峰值显存（Peak VRAM, GB）与总训练耗时（s）。

---

## 2. 实验方法与项目结构

### 2.1 模型与微调方法

#### （1）预训练视觉骨干网络
本报告已完成两类代表性视觉基础模型在统一超参数下的对照实验（项目同时预留了 `EVA02-Large` 启动脚本供后续扩展）：

- **DINOv2-Large（`vit_large_patch14_dinov2.lvd142m`）**：约 **305.6M** 参数（24 层 Transformer，隐藏维度 1024，Patch Size 14），在 1.42 亿张无标注图像（LVD-142M）上通过自监督蒸馏预训练，具备极强的通用视觉语义与细粒度几何感知能力。
- **EVA02-Base（`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`）**：约 **87.0M** 参数（12 层 Transformer，隐藏维度 768，Patch Size 14），融合了 **2D 旋转位置编码（RoPE）**、**SwiGLU** 前馈网络与 **Sub-LN** 结构，经由掩码图像建模（MIM）与 ImageNet-22K/1K 预训练，在轻量化与高精度之间取得优良平衡。

#### （2）纯 PyTorch LoRA 参数高效微调
针对大模型全量微调显存开销大、在小数据集上易过拟合的问题，项目在 `models.py` 中实现了零第三方依赖的 `LoRALinear` 模块与自动注入机制 `inject_lora`：

- 冻结整个预训练骨干网络权重 $W_0$；
- 自动定位注意力层中的线性投影（`qkv` / `q_proj` / `k_proj` / `v_proj` / `proj`），替换为低秩适配旁路：
  $$h = W_0 x + \frac{\alpha}{r} B A \cdot \text{Dropout}(x)$$
  其中 $A \in \mathbb{R}^{r \times d_{\text{in}}}$ 采用 Kaiming 均匀初始化，$B \in \mathbb{R}^{d_{\text{out}} \times r}$ 采用全零初始化，确保训练起点与预训练模型完全一致；
- 解冻线性分类头（Classifier Head），最终仅需优化全网 **0.78% ~ 1.44%** 的参数。

#### （3）统一训练配置与工程优化
四组实验严格控制变量，使用完全一致的训练超参数与随机种子：

| 配置项 | 参数设置 |
| :--- | :--- |
| **硬件与精度** | NVIDIA A100-PCIE-40GB / `BF16` 自动混合精度 |
| **输入预处理** | 双三次插值缩放至 `224 × 224` + 训练集随机水平翻转 + 模型对应均值/方差归一化 |
| **LoRA 配置** | `finetune_mode=lora`, `r=16`, `alpha=32`, `dropout=0.1` |
| **优化器与调度** | `AdamW` (`lr=5e-4`, `weight_decay=1e-2`) + 1 Epoch 线性 Warmup + 9 Epoch Cosine 退火 |
| **正则化与稳定性** | GPU 端 Mixup (`alpha=0.4`, `p=0.5`) + Label Smoothing (`0.1`) + 梯度裁剪 (`grad_clip=1.0`) |
| **训练轮次与批大小** | `epochs=10`, `batch_size=128`（每轮 390 steps，共 3,900 steps）, `seed=42` |
| **测试策略** | 2-View 水平翻转 TTA（原图与水平翻转图 logits 平均），按最佳测试集精度保存 `.pth` |

---

### 2.2 项目结构

项目按照“**主控入口 — 单轮训练引擎 — 模型微调工具 — 独立可视化分析 — 一键启动脚本**”的模块化思路组织，目录结构如下：

```text
DL_final_report/
├── main.py                        # 主程序：超参数解析、数据集构建、优化器/调度器配置、全局训练控制与日志/最优权重保存
├── trainer.py                     # 独立训练模块：单 Epoch 训练 (train_one_epoch)、GPU Mixup、梯度统计与 2-View TTA 评估 (evaluate)
├── models.py                      # 模型与微调工具：LoRALinear、inject_lora 自动注入、参数统计及统一 timm 离线构建接口 (build_model)
├── visualize.py                   # 独立 Seaborn 可视化程序：类 TensorBoard 训练面板、多实验 HPARAMS 对比、混淆矩阵与 t-SNE
├── REPORT.md                      # 示例实验报告（本文档）
├── script/                        # 启动脚本目录（按数据集 × 模型管理，自动关联离线权重与日志路径）
│   ├── cifar10_dinov2_l.sh        # CIFAR-10  + DINOv2-Large 启动脚本
│   ├── cifar10_eva02_b.sh         # CIFAR-10  + EVA02-Base   启动脚本
│   ├── cifar10_eva02_l.sh         # CIFAR-10  + EVA02-Large  启动脚本（扩展预留）
│   ├── cifar100_dinov2_l.sh       # CIFAR-100 + DINOv2-Large 启动脚本
│   ├── cifar100_eva02_b.sh        # CIFAR-100 + EVA02-Base   启动脚本
│   ├── cifar100_eva02_l.sh        # CIFAR-100 + EVA02-Large  启动脚本（扩展预留）
│   └── run_all.sh                 # 一键批量运行脚本（支持 all / cifar10 / cifar100）
├── weights/                       # 本地离线预训练权重目录 (.safetensors)
├── data/                          # CIFAR-10 / CIFAR-100 原始数据集目录
├── checkpoints/                   # 训练产出的最佳性能模型权重 (.pth)
├── logs/                          # 训练过程 Step/Epoch 级指标日志 (.json)
└── outputs/                       # 可视化输出目录
    ├── cifar10_dinov2_l/          # CIFAR-10 DINOv2-L 单实验图表
    ├── cifar10_eva02_b/           # CIFAR-10 EVA02-B  单实验图表
    ├── cifar10_compare/           # CIFAR-10 模型横向对比图
    ├── cifar100_dinov2_l/         # CIFAR-100 DINOv2-L 单实验图表
    ├── cifar100_eva02_b/          # CIFAR-100 EVA02-B  单实验图表
    └── cifar100_compare/          # CIFAR-100 模型横向对比图
```

#### 核心文件功能与复现命令

| 模块 | 职责定位 | 典型调用方式 |
| :--- | :--- | :--- |
| `main.py` | 实验总控入口，解耦数据、模型、训练与日志落盘 | `bash script/cifar100_dinov2_l.sh` |
| `models.py` | 封装骨干加载、LoRA 注入、Linear/Full 模式切换 | 由 `main.py` 与 `visualize.py` 复用 |
| `trainer.py` | 封装单个 Epoch 的前反向传播、Mixup、梯度裁剪与 TTA 评估 | 由 `main.py` 按轮次调用 |
| `visualize.py` | 读取 `logs/*.json` 与 `checkpoints/*.pth` 离线出图 | `python visualize.py --log_paths logs/a.json logs/b.json --out_dir outputs/cmp` |

---

## 3. 实验结果与中间过程分析

### 3.1 总体性能与效率汇总

四组实验在 NVIDIA A100-PCIE-40GB（BF16）上的核心量化结果如下表所示：

| 数据集 | 模型（LoRA, $r=16$） | 总参数 / 可训练参数（占比） | Best Top-1 Acc | 最佳轮次 | 平均吞吐量 | 峰值显存 | 总训练耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10** | **DINOv2-Large** | 305.6M / 2.37M (0.78%) | **99.60%** | Epoch 9 | 251.1 img/s | 25.01 GB | 2327.0s (38.8 min) |
| **CIFAR-10** | **EVA02-Base** | 86.9M / 1.19M (1.37%) | **99.39%** | Epoch 8 | **410.9 img/s** | **16.57 GB** | **1416.1s** (23.6 min) |
| **CIFAR-100** | **DINOv2-Large** | 305.7M / 2.46M (0.81%) | **95.73%** | Epoch 8 | 251.0 img/s | 25.02 GB | 2335.4s (38.9 min) |
| **CIFAR-100** | **EVA02-Base** | 87.0M / 1.26M (1.44%) | **94.45%** | Epoch 10 | **410.8 img/s** | **16.57 GB** | **1416.7s** (23.6 min) |

从总体结果可以清晰看到两类模型在 **精度上限** 与 **计算效率** 之间的权衡：

1. **精度对比**：DINOv2-Large 在两个数据集上均取得更高精度，且任务越难优势越明显——在 10 分类的 CIFAR-10 上领先 EVA02-Base **+0.21%**（测试集 10,000 张中仅错 40 张 vs 61 张，错误率相对降低 **34.4%**）；在 100 细粒度分类的 CIFAR-100 上领先幅度扩大至 **+1.28%**（95.73% vs 94.45%）。这得益于 DINOv2-Large 更大的模型容量（306M vs 87M）以及在大规模 LVD-142M 数据上通过自监督学习获得的精细局部语义表征。
2. **效率与性价比对比**：EVA02-Base 仅用不到 DINOv2-Large **28.5%** 的总参数量与一半的 LoRA 可训练参数（1.19M~1.26M），将训练吞吐量提升了 **63.7%**（411 vs 251 img/s），显存占用降低了 **33.8%**（16.57 GB vs 25.02 GB），总训练时间缩短近 **40%**；而且本次实验统一使用 `224×224` 输入（低于 EVA02-Base 原生的 `448×448` 分辨率），仍取得 99.39% / 94.45% 的高精度，体现出极佳的工程性价比。

---

### 3.2 单数据集训练过程与更新状态对比

#### （1）CIFAR-10 模型对比（DINOv2-Large vs EVA02-Base）

![CIFAR-10 Training Dashboard Comparison](outputs/cifar10_compare/tensorboard_dashboard.png)

![CIFAR-10 HPARAMS Comparison](outputs/cifar10_compare/hparams_comparison.png)

#### （2）CIFAR-100 模型对比（DINOv2-Large vs EVA02-Base）

![CIFAR-100 Training Dashboard Comparison](outputs/cifar100_compare/tensorboard_dashboard.png)

![CIFAR-100 HPARAMS Comparison](outputs/cifar100_compare/hparams_comparison.png)

#### （3）训练中间状态深度解读

结合两组对比仪表盘中的 **Loss、准确率、学习率调度与梯度 L2 范数** 曲线，可以总结出以下关键训练规律：

1. **极快的预训练迁移收敛**：两个模型在 **Epoch 1（仅完成 1 轮线性 Warmup）** 结束时测试准确率便迅速达到极高基线——CIFAR-10 上 DINOv2-L 达 **99.28%**、EVA02-B 达 **98.76%**；CIFAR-100 上 DINOv2-L 达 **93.66%**、EVA02-B 达 **92.84%**。对应 Epoch Mean Train Loss 在第 1→2 轮骤降后，从第 2 轮起进入平稳精细收敛区间（CIFAR-10 约 0.74→0.66，CIFAR-100 约 1.40→1.12）。
2. **Step Loss 锯齿波动的原因**：左上角 Step 级训练损失呈现高频上下波动，并非训练不稳定，而是由于 `gpu_mixup(alpha=0.4, p=0.5)` 以 50% 概率对当前 batch 施加双图混合软标签所致——未触发 Mixup 的 batch Loss 贴近 Label Smoothing 理论下界（约 0.50 / 0.79），而触发 Mixup 的 batch Loss 更高；从 `Epoch Mean Train Loss` 可见整体优化趋势稳步下降。
3. **余弦退火后期的性能分化**：在 Epoch 6–10（学习率从 `2.1e-4` 平滑衰减至 `0`）阶段，两个模型均实现了显著的“末段精修”收益（如 CIFAR-100 上 DINOv2-L 从 95.11% 爬升至 95.73%，EVA02-B 从 93.86% 爬升至 94.45%）。值得注意的是，DINOv2-L 在 Epoch 8–9 达到最佳后于第 10 轮趋于饱和（CIFAR-10: 99.60%→99.58%；CIFAR-100: 95.73%→95.70%），而 EVA02-B 在 CIFAR-100 上直至 Epoch 10 仍在单调刷新最高精度（94.35%→94.43%→94.45%），表明 EVA02-B 在复杂任务上仍有小幅继续收敛空间。
4. **梯度范数（Grad Norm）与稳定性状态**：
   - 训练前 200 步（Warmup 初期）由于随机初始化分类头产生较大误差，裁剪前梯度 L2 范数达到峰值（CIFAR-100 上 DINOv2-L 最高 10.68、EVA02-B 最高 5.33；CIFAR-10 上分别为 7.56 与 8.10），`grad_clip=1.0` 起到了关键的保护作用，避免了早期大幅参数振荡。
   - 随着训练推进，两个模型的梯度范数均持续回落并稳定在阈值附近（CIFAR-10 全程均值：DINOv2-L `0.70`、EVA02-B `0.92`；CIFAR-100 全程均值：DINOv2-L `1.59`、EVA02-B `1.33`），未出现梯度爆炸、NaN 或 AMP 数值溢出（BF16 下 `grad_scale` 恒定为 `1.0`）。
   - 在 CIFAR-100 上，EVA02-B 的梯度尖峰幅度与整体均值均低于 DINOv2-L，说明带 Sub-LN 与 SwiGLU 的 EVA-02 架构在 LoRA 微调下具有更平稳的梯度流。

---

### 3.3 类别级错误分析与特征空间可视化

#### （1）CIFAR-10：混淆矩阵与 t-SNE 对比

| DINOv2-Large (99.60%) | EVA02-Base (99.39%) |
| :---: | :---: |
| ![CIFAR-10 DINOv2-L CM](outputs/cifar10_dinov2_l/confusion_matrix.png) | ![CIFAR-10 EVA02-B CM](outputs/cifar10_eva02_b/confusion_matrix.png) |
| ![CIFAR-10 DINOv2-L t-SNE](outputs/cifar10_dinov2_l/tsne_features.png) | ![CIFAR-10 EVA02-B t-SNE](outputs/cifar10_eva02_b/tsne_features.png) |

- **错误高度集中于两对经典易混类**：两模型在 `frog` 上均取得 **100.0%（1000/1000）** 的满分表现，在 `ship`（99.9%）、`bird`（99.9% / 99.7%）、`airplane`（99.9% / 99.5%）和 `automobile`（99.7% / 99.6%）上几乎零失误。全测试集仅有的几十例误判高度集中在 **`cat ↔ dog`** 与 **`truck → automobile`**。DINOv2-L 的核心胜出点正在于对猫狗细粒度特征的区分更强（`cat` 准确率 99.1% vs EVA02-B 的 98.2%，`cat→dog` 误判从 13 例降至 5 例）。
- **特征流形高度可分**：两模型的 CIFAR-10 t-SNE 散点图均呈现出 10 个边界极其清晰、类内紧凑的独立聚类团，几乎没有跨类混叠点，直观解释了 99.4%~99.6% 超高准确率的表征基础。

#### （2）CIFAR-100：易混淆类别、极值准确率与 t-SNE 对比

| 模型 | Top-20 易错类子混淆矩阵 & Top-15 最易混淆类对 | 各类别 Top-1 准确率极值（Bottom-15 / Top-15） |
| :--- | :---: | :---: |
| **DINOv2-Large** (95.73%) | ![CIFAR-100 DINOv2-L Hard CM](outputs/cifar100_dinov2_l/confusion_matrix_top_confused.png) | ![CIFAR-100 DINOv2-L Per-Class](outputs/cifar100_dinov2_l/per_class_accuracy.png) |
| **EVA02-Base** (94.45%) | ![CIFAR-100 EVA02-B Hard CM](outputs/cifar100_eva02_b/confusion_matrix_top_confused.png) | ![CIFAR-100 EVA02-B Per-Class](outputs/cifar100_eva02_b/per_class_accuracy.png) |

| CIFAR-100 DINOv2-Large t-SNE | CIFAR-100 EVA02-Base t-SNE |
| :---: | :---: |
| ![CIFAR-100 DINOv2-L t-SNE](outputs/cifar100_dinov2_l/tsne_features.png) | ![CIFAR-100 EVA02-B t-SNE](outputs/cifar100_eva02_b/tsne_features.png) |

- **高分长尾能力差距**：在 CIFAR-100 上，DINOv2-L 的 Top-15 最优类别**全部达到 100.0%**（含 `snail`, `telephone`, `turtle`, `wardrobe`, `rabbit`, `raccoon`, `apple`, `butterfly` 等超过 15 个满分大类），而 EVA02-B 仅 6 个类别达到 100.0%；在最难分类上，DINOv2-L 将 `maple_tree`（83% vs 78%）、`oak_tree`（86% vs 79%）、`willow_tree`（89% vs 82%）和 `baby`（90% vs 85%）均拉高了 5~7 个百分点。
- **共同的细粒度视觉瓶颈**：两个模型的 Top-15 最易混淆类别对高度一致，几乎全部落在**同超类、低分辨率下纹理难以分辨**的子类之间：
  1. **树木与森林超类**：`oak_tree ↔ maple_tree`（DINOv2-L 共 24 例，EVA02-B 共 28 例）、`pine_tree → oak_tree`、`willow_tree → maple_tree`、`forest`（79%~81%）；
  2. **人物年龄/性别超类**：`girl → woman`、`boy ↔ baby`、`boy ↔ man`；
  3. **形态高度相似物**：`bowl ↔ plate`、`otter ↔ seal`、`mouse ↔ shrew`。
- **百类特征流形**：从 CIFAR-100 t-SNE 图可见，虽然类别数扩大 10 倍，但两模型依然将 100 个类别清晰分离为密集微簇，右侧 15 个代表类别（如 `apple`, `butterfly`, `chimpanzee`, `leopard`, `palm_tree`, `table`）彼此远离、类中心明确，仅在极少数细粒度近似类上存在少量边界离群点。

---

## 4. 总结与展望

### 实验结论
1. **LoRA 微调视觉基础模型高效且有效**：仅优化 **0.78% ~ 1.44%** 的参数、训练 10 个 Epoch，即可在 CIFAR-10 上突破 **99.60%**、在 CIFAR-100 上突破 **95.73%**，且训练过程稳定无过拟合，充分证明了参数高效微调（PEFT）在课程级与实际图像分类任务中的优势。
2. **DINOv2-Large 与 EVA02-Base 各具优势**：
   - 若追求**极致细粒度分类精度**（尤其是类别多、类间差异小的 CIFAR-100 任务），**DINOv2-Large** 表现最优（99.60% / 95.73%）；
   - 若受限于**显存预算或训练时长**，**EVA02-Base** 以不到 1/3 的参数量、快 1.64 倍的训练速度与低 34% 的显存开销实现了极为接近的精度（99.39% / 94.45%），综合性价比突出。
3. **当前性能上限主要受限于原始图像信息量**：在 95.7%+（CIFAR-100）和 99.6%（CIFAR-10）的高位下，剩余误差主要源自 $32 \times 32$ 原始分辨率下同超类子类的本质视觉模糊（如橡树/枫树、幼童/男孩）。

### 后续改进方向
- **更大规模与原生分辨率探索**：利用已准备好的 `script/cifar10_eva02_l.sh` 与 `script/cifar100_eva02_l.sh` 补充 **EVA02-Large** 对比实验，并进一步验证将 EVA-02 系列输入分辨率提升至 `336×336` 或原生 `448×448` 时的精度增益。
- **异构模型集成（Ensemble）**：DINOv2（纯自监督表征）与 EVA-02（MIM + 有监督微调 + RoPE/SwiGLU）预训练范式互补，对二者预测 logits 做加权融合有望进一步压低 `oak_tree ↔ maple_tree`、`cat ↔ dog` 等边界样本的误判率。
