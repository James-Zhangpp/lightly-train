# YOLODINO 高精度工业实例分割套件 (`tools/yolodino`)

围绕 **DINOv3 (`dinov3/vitb16`)** 与 **YOLO26 (`yolo26m-seg`)**，针对数据集 `tools/datasets/L6_M10_yolo_square`（`512×512`，`train=192, val=48`，单类 `FPC`）构建的 **6 种结合架构**、**统一横向评测** 与 **工业 ONNX 导出** 套件。

> 详细原理图、层维度对齐、6 种模式对比及 ONNX 上位机部署契约请查阅：[ARCHITECTURE.md](./ARCHITECTURE.md)

---

## 一、目录结构

```text
tools/yolodino/
├── configs/
│   ├── dataset_l6_m10_square.yaml    # 数据集定义
│   ├── base.yaml                     # 公共底座配置 (mask_ratio=1 全分辨率掩膜)
│   └── mode*.yaml                    # 6 种模式专属差异配置 (继承 base.yaml)
├── core/                             # 公共模块（配置加载、DINO教师、蒸馏损失、融合/金字塔/级联模型）
├── train_mode1_offline_distill.py    # Mode 1: 离线蒸馏 + 微调 (纯 YOLO26 推理)
├── train_mode2_online_distill.py     # Mode 2: 在线多尺度特征联合蒸馏 (小样本推荐，纯 YOLO26 推理)
├── train_mode3_hybrid_distill.py     # Mode 3: 离线预蒸馏 + 在线防遗忘联合微调 (纯 YOLO26 推理)
├── train_mode4a_dual_backbone.py     # Mode 4A: YOLO26 CNN + DINOv3 双骨干零门控特征融合
├── train_mode4b_dino_yolo_head.py    # Mode 4B: DINOv3 多层金字塔主干 + YOLO26 Neck/分割头
├── train_mode4c_cascade_roi.py       # Mode 4C: YOLO26 全局定位 + DINOv3-EoMT 局部超清分割级联
├── evaluate_compare.py               # 横向评测排行榜 + 并排掩膜边缘对比图
└── export_onnx.py                    # 工业部署 ONNX 导出 (nhwc_e2e / ultralytics_nchw)
```

---

## 二、快速使用（在 `lightly_train` Conda 环境下）

```powershell
$py = "C:\ProgramData\miniconda3\envs\lightly_train\python.exe"

# 1. 演练检查任意模式配置与数据路径（不启动训练）
& $py tools/yolodino/train_mode2_online_distill.py --dry-run

# 2. 启动训练（示例：Mode 2 在线联合蒸馏 / Mode 4A 双骨干融合）
& $py tools/yolodino/train_mode2_online_distill.py
& $py tools/yolodino/train_mode4a_dual_backbone.py

# 3. 覆盖参数示例（如调整轮数或学习率）
& $py tools/yolodino/train_mode2_online_distill.py --epochs 150 --set online_distill.lambda_cos=0.8

# 4. 横向对比所有已训练模型并生成对比图与排行榜 (out/yolodino/comparison/)
& $py tools/yolodino/evaluate_compare.py

# 5. 导出最优模型为上位机免预处理 NHWC ONNX
& $py tools/yolodino/export_onnx.py --mode mode2_online_distill
```

