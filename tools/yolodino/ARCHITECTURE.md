# YOLODINO 高精度工业实例分割系统架构说明

本文档面向算法调优与上位机部署工程师，详细说明 `tools/yolodino/` 套件的**分层设计、6 种 DINOv3 + YOLO26 结合架构原理、张量维度对齐、高精度分割超参机制**以及**工业 ONNX 部署契约**。

---

## 一、总体分层架构

套件采用 **配置层（`configs/`）→ 核心组件层（`core/`）→ 训练/评测/导出入口（`train_mode*.py`, `evaluate_compare.py`, `export_onnx.py`）** 三层解耦设计，不修改 `src/lightly_train` 核心框架源码，所有训练产物统一输出至 `out/yolodino/<mode_name>/`。

```mermaid
flowchart TB
    subgraph ConfigLayer["1. 基础继承配置层 (configs/)"]
        DS["dataset_l6_m10_square.yaml (512x512, FPC)"]
        BASE["base.yaml (vitb16 + yolo26m-seg, mask_ratio=1)"]
        MODES["mode1 ~ mode4c 专属 YAML"]
        DS --> BASE --> MODES
    end

    subgraph CoreLayer["2. 公共核心层 (core/)"]
        LOADER["config_loader.py (递归合并 / 路径校验 / 快照固化)"]
        TEACHER["dino_teacher.py (DINOv3FeatureExtractor, 冻结 + ImageNet归一化)"]
        LOSS["distill_losses.py (余弦对齐 + 32x32 空间亲和矩阵 + 余弦退火)"]
        TRAINER["online_distill_trainer.py (Mode 2/3 Hook 挂载, 零污染导出)"]
        DUAL["dual_backbone_model.py (Mode 4A GatedSpatialAdapter)"]
        PYR["dino_pyramid_model.py (Mode 4B DINOv3PyramidAdapter + 复用 Neck/Head)"]
        CAS["cascade_utils.py (Mode 4C ROI外扩裁剪 + 两级串联推理)"]
    end

    subgraph EntryLayer["3. 执行与闭环层"]
        T13["train_mode1 / mode2 / mode3 (纯原生 YOLO26 产物)"]
        T4AB["train_mode4a / mode4b (融合/金字塔端到端产物)"]
        T4C["train_mode4c (YOLO定位 + EoMT局部超清级联)"]
        EVAL["evaluate_compare.py (Mask mAP50/75/50-95, Dice, 延迟排行榜)"]
        ONNX["export_onnx.py (nhwc_e2e / ultralytics_nchw + ORT冒烟校验)"]
    end

    MODES --> LOADER
    LOADER --> T13 & T4AB & T4C
    TEACHER & LOSS --> TRAINER --> T13
    TEACHER --> DUAL & PYR --> T4AB
    CAS --> T4C
    T13 & T4AB & T4C --> EVAL
    T13 & T4AB --> ONNX
```

---

## 二、为什么是 `dinov3/vitb16` + `yolo26m-seg`？（512×512 空间对齐原理）

在默认输入尺寸 `imgsz = 512` 下，两个异构网络的空间分辨率天然 **1:1 对齐**，无需强行插值即可直接对齐或融合特征：

| 模块 / 网络层 | 空间步长 (Stride) | 输出特征图形状 (`yolo26m-seg` / `vitb16`) | 物理含义 |
| :--- | :---: | :--- | :--- |
| **DINOv3 (`vitb16`)** | `16` | `(B, 768, 32, 32)` | 全局抗反光语义与长程上下文特征 |
| **YOLO26 Layer `[4]` (P3)** | `8` | `(B, 512, 64, 64)` | 高频边缘、细微毛刺与局部轮廓 |
| **YOLO26 Layer `[6]` (Backbone P4)** | `16` | `(B, 512, 32, 32)` | **与 DINOv3 `32×32` 零插值 1:1 对齐** |
| **YOLO26 Layer `[10]` (Backbone P5)** | `32` | `(B, 512, 16, 16)` | 高层语义（由 DINOv3 `32×32` 池化/下采样对齐） |
| **YOLO26 Layer `[19]` (Neck P4)** | `16` | `(B, 512, 32, 32)` | **FPN-PAN 融合后的 P4 特征（与 DINOv3 `32×32` 对齐）** |
| **YOLO26 Layer `[23]` (`Segment26`)** | - | `one2many` + `one2one` + `proto(B, 32, 512, 512)` | 全分辨率掩膜原型回归（开启 `mask_ratio=1` 时） |

---

## 三、6 种结合架构详解与对比

### A 组：训练期蒸馏 · 推理期 100% 纯原生 YOLO26（零额外推理耗时）

#### 1. Mode 1：两阶段离线空间蒸馏 (`train_mode1_offline_distill.py`)
- **Stage 1（无标注预蒸馏）**：调用 `lightly_train.pretrain(method="distillationv3")`，用冻结 `dinov3/vitb16` 的全局 CLS 与 `32×32` 空间局部特征蒸馏 `yolo26m-seg` 骨干（`exported_last.pt`）。
- **Stage 2（有监督微调）**：加载 `exported_last.pt`，开启 `mask_ratio=1` 在标注集上微调。
- **适用**：手头有大量未标注产线图（配置 `offline_distill.extra_unlabeled_dirs`）时收益最大。

#### 2. Mode 2：在线多尺度特征联合蒸馏 (`train_mode2_online_distill.py`，小样本推荐)
- **核心机制**（`core/online_distill_trainer.py`）：在 `SegmentationTrainer` 训练前向时通过 Hook 捕获 YOLO 层 `[6, 10, 19]` 的特征图，送入 `MultiScaleFeatureDistiller` 与冻结的 DINOv3 实时计算两项对齐损失：
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{yolo\_seg}} + \alpha(t)\cdot\left(\lambda_{\text{cos}}\mathcal{L}_{\text{cos}} + \lambda_{\text{aff}}\mathcal{L}_{\text{affinity}}\right)$$
  - $\mathcal{L}_{\text{cos}}$：通过 `1×1 Conv` 投影对齐通道后计算的逐像素余弦方向损失；
  - $\mathcal{L}_{\text{affinity}}$：`32×32` 特征图内部 `1024×1024` 自相似亲和矩阵 MSE 损失，教会 CNN 区分反光干扰与主体；
  - $\alpha(t)$：余弦退火系数（默认 `1.0 → 0.15`），前期强语义引导，后期让分割头专注像素边界。
- **零污染导出**：DINOv3 与投影头仅挂在 `Trainer` 上，保存 checkpoint 前自动还原原生 `criterion`，产物 `weights/best.pt` 为 **100% 纯净原版 YOLO26**。

#### 3. Mode 3：混合双阶段防遗忘蒸馏 (`train_mode3_hybrid_distill.py`)
- 串联 **Mode 1（Stage 1 离线预蒸馏初始化骨干）+ Mode 2（Stage 2 低学习率 `lr0=0.00035` + 在线退火特征约束微调）**，解决两阶段法在 192 张小样本微调时容易遗忘预蒸馏特征的问题。

---

### B 组：推理期深度结合 · 极限边缘与抗干扰精度

#### 4. Mode 4A：双骨干门控特征融合 (`train_mode4a_dual_backbone.py`)
```mermaid
flowchart LR
    IMG["输入图像 (B, 3, 512, 512)"] --> YOLO_BB["YOLO26 CNN 主干 (层 0..10)"]
    IMG --> DINO["冻结 DINOv3 (抽取第 6, 12 层 -> 1536维 32x32)"]
    DINO --> AD6["GatedSpatialAdapter_P4 (零初始化 gate=0)"]
    DINO --> AD10["GatedSpatialAdapter_P5 (零初始化 gate=0)"]
    YOLO_BB -->|"P4 (32x32)"| ADD6((+))
    AD6 --> ADD6
    YOLO_BB -->|"P5 (16x16)"| ADD10((+))
    AD10 --> ADD10
    ADD6 & ADD10 --> NECK["YOLO26 Neck (11..22) + Segment26 (23)"]
```
- **零初始化门控 (`gate_init=0.0`)**：`output = yolo_feat + tanh(gate) * DepthwiseConv(dino_feat)`，训练第 0 步完全等价于原生预训练 YOLO26，随训练平滑吸收 DINOv3 全局抗反光语义。

#### 5. Mode 4B：DINOv3 金字塔主干 + YOLO26 头 (`train_mode4b_dino_yolo_head.py`)
- 抽取冻结 DINOv3 第 `[2, 5, 8, 11]` 层（`32×32×768`）：
  - 浅层 `[2, 5]` 经反卷积上采样至 `64×64` 构建 `P3`，并可选融合轻量 3 级 `3×3` 卷积高频边缘 Stem（`use_stem_highfreq: true`），弥补 ViT `patch=16` 像素细节；
  - 中层 `[8]` 投影为 `32×32` `P4`；深层 `[11]` 下采样为 `16×16` `P5`；
- 直接写入 `y[4], y[6], y[10]` 槽位驱动 **预训练好的 YOLO26 PAN-FPN Neck `[11..22]` 与 `Segment26` 头 `[23]`**，避免小样本从头训练解码头难以收敛。

#### 6. Mode 4C：粗细两级串联级联 (`train_mode4c_cascade_roi.py`)
- **Stage 1（全局快速定位）**：训练 `yolo26m-seg` 检出目标外接框。
- **Stage 2（局部 3~4 倍等效放大超清分割）**：`cascade_utils.build_roi_yolo_dataset` 围绕目标框外扩 `30%` 裁剪成正方形并缩放至 `512×512`，使用 `dinov3/vitb16-eomt-inst-coco` 训练局部精细分割；推理时 `CascadeSegPredictor` 串联贴回原图坐标系。

---

## 四、高精度分割核心参数说明 (`configs/base.yaml`)

1. **`mask_ratio: 1`**：Ultralytics 默认 `mask_ratio=4`（512 图只在 `128×128` 网格上回归原型掩膜，放大回 512 容易出现 4px 锯齿）。设为 `1` 后，原型特征图直接在 `512×512` 全分辨率生成，边缘贴合度显著提升。
2. **`overlap_mask: false`**：关闭多实例掩膜合并，每个实例单独保留完整掩膜张量计算 BCE/Dice 损失。
3. **`close_mosaic: 25`**：最后 25 轮关闭 4 图拼接增强，让模型在真实单图尺度和无拼接伪影分布下微调边缘。
4. **`retina_masks: true`**：验证与推理阶段直接输出原图分辨率高保真掩膜。

---

## 五、YAML 基础继承与命令行覆盖机制

`core/config_loader.py` 按以下优先级合并配置，并在启动训练时自动固化 `resolved_config.yaml` 与绝对路径 `resolved_dataset.yaml` 至输出目录：

`dataset_l6_m10_square.yaml` / `base.yaml` $\rightarrow$ `mode*.yaml` $\rightarrow$ `--set key.subkey=val` / `--epochs` / `--batch` / `--device`

常用命令行示例：
```powershell
$py = "C:\ProgramData\miniconda3\envs\lightly_train\python.exe"

# 1. 演练检查配置与数据集（不启动 GPU 训练）
& $py tools/yolodino/train_mode2_online_distill.py --dry-run

# 2. 动态覆盖参数（如加大蒸馏权重或修改轮数）
& $py tools/yolodino/train_mode2_online_distill.py --epochs 150 --set online_distill.lambda_cos=0.8

# 3. 复用 Stage 1 预蒸馏产物快速重跑 Stage 2
& $py tools/yolodino/train_mode3_hybrid_distill.py --skip-stage1
```

---

## 六、评测对比与 ONNX 上位机部署契约

### 1. 横向对比评测 (`evaluate_compare.py`)
自动扫描 `out/yolodino/` 下已训练完成的模式，在统一验证集上计算 **Mask mAP@50:95 / mAP@50 / mAP@75 / Mean IoU / Mean Dice / 平均耗时 (ms/img) / 显存峰值 (MB)**，输出：
- 排行榜报告：`out/yolodino/comparison/comparison_report.md` 与 `comparison_report.json`
- 并排视觉对比图：`out/yolodino/comparison/visuals/*_cmp.png`（GT 与各模式同屏对比）

### 2. ONNX 工业导出契约 (`export_onnx.py`)
支持将 Mode 1 / 2 / 3 与端到端融合 Mode 4A / 4B 导出为 ONNX，并自动生成 `export_meta.json` 与运行 `onnxruntime` 冒烟验证：

| 契约类型 (`--contract`) | 输入张量 | 输出张量 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`nhwc_e2e`**（默认） | `input`: `[B, 512, 512, 3]`<br>`float32`，RGB `0.0 ~ 255.0` | `labels`: `[B, K]` (`int64`)<br>`masks`: `[B, K, 512, 512]` (`uint8`, 0/1)<br>`scores`: `[B, K]` (`float32`) | **直接兼容现有 C#/C++/Python 上位机推理接口**，模型内部完成 `/255.0`、Top-K 筛选、原型乘法与二值化 |
| **`ultralytics_nchw`** | `images`: `[B, 3, 512, 512]`<br>`float32`，RGB `0.0 ~ 1.0` | 标准 Ultralytics 检测/原型双输出 | 自行在外部后处理做 NMS 与原型解码的通用推理框架 |

