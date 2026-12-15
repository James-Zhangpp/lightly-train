# -*- coding: utf-8 -*-
"""Mode 4C：粗细两级串联级联训练脚本 (YOLO26 全局定位 -> DINOv3-EoMT 局部超清分割)。

Stage 1: 训练 YOLO26-Seg 作为快速全局定位器；
Stage 2: 围绕每个实例裁剪并外扩 30% 上下文生成 512x512 局部高清 ROI 数据集，
         使用 LightlyTrain DINOv3-EoMT 训练局部亚像素精细分割模型。
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml
from ultralytics import YOLO

import core  # noqa: F401
import lightly_train
from core.cascade_utils import build_roi_yolo_dataset
from core.config_loader import (
    build_common_arg_parser,
    build_ultralytics_train_kwargs,
    load_experiment_config,
    print_config_banner,
    save_resolved_artifacts,
)


def main() -> None:
    parser = build_common_arg_parser(
        description="Mode 4C: YOLO26 全局定位 + DINOv3-EoMT 局部放大超清级联训练",
        default_config_name="mode4c_cascade_roi.yaml",
    )
    parser.add_argument("--skip-stage1", action="store_true", help="跳过 Stage 1 定位器训练（复用已有 best.pt）")
    args = parser.parse_args()

    cfg = load_experiment_config("mode4c_cascade_roi.yaml", args=args)
    out_dir = Path(cfg["_resolved"]["output_dir"])
    resolved_ds_yaml = save_resolved_artifacts(cfg, out_dir)
    print_config_banner(cfg)

    cas_cfg = cfg["cascade"]
    stage1_dir = out_dir / "stage1_locator"
    stage1_best = stage1_dir / "weights" / "best.pt"
    roi_dir = out_dir / "roi_dataset"
    stage2_dir = out_dir / "stage2_eomt"

    print(
        f"[Cascade] roi_pad_ratio={cas_cfg['roi_pad_ratio']}, roi_size={cas_cfg['roi_size']}, "
        f"stage2_model={cas_cfg['stage2_eomt_model']}, stage2_epochs={cas_cfg['stage2_epochs']}"
    )

    if args.dry_run:
        print("\n[OK] Mode 4C 演练校验通过 (--dry-run 开启，未启动实际训练)。")
        return

    # 1. Stage 1：训练全局 YOLO26 定位器
    if args.skip_stage1 and stage1_best.is_file():
        print(f"\n>>> [Stage 1] 检测到 --skip-stage1，直接复用: {stage1_best}")
    else:
        print("\n>>> [Stage 1] 启动 YOLO26 全局定位模型训练...")
        locator = YOLO(str(cfg["models"]["yolo_student"]))
        train_kwargs = build_ultralytics_train_kwargs(
            cfg=cfg,
            resolved_dataset_yaml=resolved_ds_yaml,
            project_dir=out_dir,
            run_name="stage1_locator",
        )
        locator.train(**train_kwargs)

    # 2. 构建局部高清 ROI 数据集
    print("\n>>> [Stage 2 Prep] 构建局部放大正方形 ROI 数据集...")
    roi_yaml = build_roi_yolo_dataset(
        src_dataset_yaml=resolved_ds_yaml,
        roi_out_dir=roi_dir,
        pad_ratio=float(cas_cfg["roi_pad_ratio"]),
        roi_size=int(cas_cfg["roi_size"]),
        min_roi_box_px=int(cas_cfg.get("min_roi_box_px", 32)),
    )

    with open(roi_yaml, "r", encoding="utf-8") as f:
        roi_cfg = yaml.safe_load(f)
    num_roi_train = len(list((roi_dir / "images" / "train").glob("*")))
    bs2 = int(cas_cfg["stage2_batch_size"])
    steps_per_epoch = max(1, math.ceil(num_roi_train / bs2))
    total_steps = max(800, steps_per_epoch * int(cas_cfg["stage2_epochs"]))
    val_every = max(80, min(steps_per_epoch * 2, 200))

    # 3. Stage 2：训练 DINOv3-EoMT 局部超清分割器
    print(f"\n>>> [Stage 2] 启动 DINOv3-EoMT 局部超清分割训练 (steps={total_steps})...")
    lightly_train.train_instance_segmentation(
        out=stage2_dir,
        model=str(cas_cfg["stage2_eomt_model"]),
        data={
            "format": "yolo",
            "path": str(roi_dir),
            "train": "images/train",
            "val": "images/val",
            "names": {int(k): str(v) for k, v in roi_cfg["names"].items()},
            "skip_if_label_file_missing": False,
        },
        steps=total_steps,
        batch_size=bs2,
        gradient_accumulation_steps=int(cas_cfg["stage2_grad_accum"]),
        num_workers=int(cfg["workers"]),
        precision="bf16-mixed",
        seed=int(cfg["seed"]),
        overwrite=True,
        model_args={
            "lr": float(cas_cfg["stage2_lr"]),
            "weight_decay": 0.05,
            "lr_warmup_steps": (max(20, int(total_steps * 0.05)), max(50, int(total_steps * 0.12))),
            "num_queries": int(cas_cfg["stage2_num_queries"]),
            "backbone_freeze": False,
            "loss_dice_coefficient": 6.0,
            "loss_class_coefficient": 4.0,
            "loss_no_object_coefficient": 0.2,
        },
        transform_args={
            "image_size": (int(cas_cfg["roi_size"]), int(cas_cfg["roi_size"])),
            "random_flip": {"horizontal_prob": 0.5, "vertical_prob": 0.5},
            "color_jitter": {"brightness": 0.15, "contrast": 0.15, "saturation": 0.15, "hue": 0.05, "prob": 0.5, "strength": 1.0},
            "scale_jitter": None,
            "normalize": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
        },
        logger_args={"val_every_num_steps": val_every},
        metric_args={"classwise": True},
        save_checkpoint_args={"save_every_num_steps": val_every, "save_last": True, "save_best": True},
    )

    print(f"\n[DONE] Mode 4C 级联训练完成！")
    print(f"  - Stage 1 定位器: {stage1_best}")
    print(f"  - Stage 2 超清分割器: {stage2_dir / 'exported_models' / 'exported_best.pt'}")


if __name__ == "__main__":
    main()

