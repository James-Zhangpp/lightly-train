# -*- coding: utf-8 -*-
"""DINOv3 + EoMT 实例分割统一训练脚本（YOLO 数据集格式）。

支持通过 --arch 在 EoMT 系列模型间一键切换：
  - vitt16 : dinov3/vitt16-eomt-inst-coco
  - vits16 : dinov3/vits16-eomt-inst-coco
  - vitb16 : dinov3/vitb16-eomt-inst-coco (默认，12GB 显存梯度累积优化)
  - vitl16 : dinov3/vitl16-eomt-inst-coco

用法示例：
  # 演练检查（不启动训练）
  python tools/instance_seg/train/train_eomt_yolo.py --arch vitb16 --dataset tools/DataSet/weldingseg-yolo --dry-run

  # ViT-S/16 + 1024 分辨率 + 忽略类别 0 + 旋转/尺度增强
  python tools/instance_seg/train/train_eomt_yolo.py --arch vits16 --size 1024 --dataset tools/DataSet/weldingseg-yolo --ignore-classes 0 --rotate --scale-jitter

  # 多 YOLO 数据集联合训练
  python tools/instance_seg/train/train_eomt_yolo.py --arch vitb16 --datasets tools/DataSet/Line1_yolo tools/DataSet/Line2_yolo --collection-name Merged_FPC_yolo
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from _yolo_train_utils import (
    PROJECT_ROOT,
    TOOLS_DIR,
    add_common_yolo_args,
    build_loader_args,
    resolve_dataset_and_schedule,
)
import lightly_train

DEFAULT_DATASET_ROOT = TOOLS_DIR / "datasets" / "L6_M10_yolo_square"

EOMT_PRESETS: Dict[str, Dict[str, Any]] = {
    "vitt16": {
        "model": "dinov3/vitt16-eomt-inst-coco",
        "size": 512,
        "batch_size": 8,
        "grad_accum": 1,
        "epochs": 30,
        "lr_full": 1.2e-4,
        "lr_frozen": 2e-4,
        "num_queries": 50,
        "loss_dice": 5.0,
        "loss_class": 5.0,
        "loss_no_object": 0.1,
        "min_steps_scratch": 800,
    },
    "vits16": {
        "model": "dinov3/vits16-eomt-inst-coco",
        "size": 512,
        "batch_size": 6,
        "grad_accum": 1,
        "epochs": 25,
        "lr_full": 1e-4,
        "lr_frozen": 2e-4,
        "num_queries": 50,
        "loss_dice": 8.0,
        "loss_class": 5.0,
        "loss_no_object": 0.1,
        "min_steps_scratch": 800,
    },
    "vitb16": {
        "model": "dinov3/vitb16-eomt-inst-coco",
        "size": 512,
        "batch_size": 4,
        "grad_accum": 2,
        "epochs": 50,
        "lr_full": 8e-5,
        "lr_frozen": 2e-4,
        "num_queries": 15,
        "loss_dice": 5.0,
        "loss_class": 4.0,
        "loss_no_object": 0.2,
        "min_steps_scratch": 1500,
    },
    "vitl16": {
        "model": "dinov3/vitl16-eomt-inst-coco",
        "size": 512,
        "batch_size": 1,
        "grad_accum": 8,
        "epochs": 50,
        "lr_full": 5e-5,
        "lr_frozen": 1.5e-4,
        "num_queries": 15,
        "loss_dice": 5.0,
        "loss_class": 4.0,
        "loss_no_object": 0.2,
        "min_steps_scratch": 1500,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DINOv3 + EoMT-Inst 统一训练脚本 (YOLO 格式)")
    parser.add_argument(
        "--arch",
        choices=list(EOMT_PRESETS.keys()),
        default="vitb16",
        help="EoMT 骨干规格预设 (默认: vitb16)",
    )
    add_common_yolo_args(parser, default_dataset=DEFAULT_DATASET_ROOT)
    parser.add_argument("--num-queries", type=int, default=None, help="EoMT Query 数量（默认按架构预设）")
    parser.add_argument("--loss-dice", type=float, default=None, help="Dice Loss 权重")
    parser.add_argument("--loss-class", type=float, default=None, help="Class Loss 权重")
    parser.add_argument("--loss-no-object", type=float, default=None, help="No-Object Loss 权重")
    parser.add_argument("--scale-jitter", action="store_true", help="开启 0.8~1.2 尺度抖动增强")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = EOMT_PRESETS[args.arch]

    size = args.size or preset["size"]
    batch_size = args.batch_size or preset["batch_size"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    epochs = args.epochs or preset["epochs"]
    num_queries = args.num_queries or preset["num_queries"]
    loss_dice = args.loss_dice if args.loss_dice is not None else preset["loss_dice"]
    loss_class = args.loss_class if args.loss_class is not None else preset["loss_class"]
    loss_no_object = args.loss_no_object if args.loss_no_object is not None else preset["loss_no_object"]

    if batch_size <= 0 or grad_accum <= 0 or num_queries <= 0 or size <= 0:
        raise ValueError("size / batch_size / grad_accum / num_queries 必须均大于 0")

    ds_tag = args.collection_name or args.dataset.name
    out_dir = (args.out or (PROJECT_ROOT / "out" / f"{ds_tag}_eomt_{args.arch}")).resolve()
    exported_best = out_dir / "exported_models" / "exported_best.pt"
    fine_tune_from_best = (not args.no_auto_finetune) and exported_best.is_file()

    sched = resolve_dataset_and_schedule(
        dataset=args.dataset,
        datasets=args.datasets,
        collection_name=args.collection_name,
        names_override=args.names,
        ignore_classes=args.ignore_classes,
        skip_missing_labels=args.skip_missing_labels,
        batch_size=batch_size,
        target_epochs=epochs,
        fine_tune=fine_tune_from_best,
        custom_steps=args.steps,
        custom_val_interval=args.val_interval,
        min_steps_scratch=preset["min_steps_scratch"],
        min_steps_finetune=800,
        finetune_epoch_scale=0.6,
        warmup_ratio_scratch=(0.05, 0.12),
        warmup_ratio_finetune=(0.04, 0.10),
    )

    base_lr = args.lr if args.lr is not None else (
        preset["lr_frozen"] if args.freeze_backbone else preset["lr_full"]
    )
    effective_lr = base_lr if not fine_tune_from_best else base_lr * 0.5
    steps = sched["total_steps"]
    lr_warmup = sched["lr_warmup_steps"]
    val_every_steps = sched["val_every_steps"]

    print("=" * 72)
    print(f"【EoMT-Inst YOLO 统一训练调度 | arch={args.arch}】")
    print("=" * 72)
    print(f"  - 模型权重: {preset['model']}")
    print(f"  - 数据集根目录: {sched['dataset_root']}")
    print(f"  - 样本数: train={sched['num_train_images']} 张, val={sched['num_val_images']} 张")
    print(f"  - 有效训练类别: {sched['active_classes']} (忽略: {sched['ignore_classes'] or '无'})")
    print(f"  - 输入分辨率: {size} x {size}")
    print(f"  - 批大小: {batch_size} × 梯度累积 {grad_accum} = 等效 {batch_size * grad_accum}")
    print(f"  - 学习率: {effective_lr} (Warmup: {lr_warmup[0]} ~ {lr_warmup[1]})")
    print(f"  - 调度步数: {sched['steps_per_epoch']} 步/轮 × {sched['actual_epochs']} 轮 = {steps} 步")
    print(f"  - 验证/保存间隔: 每 {val_every_steps} 步")
    print(f"  - Query 数: {num_queries} | Loss(Dice/Cls/NoObj): {loss_dice}/{loss_class}/{loss_no_object}")
    print(f"  - Backbone: {'冻结' if args.freeze_backbone else '全量微调'} | 模式: {'微调 exported_best' if fine_tune_from_best else '全新训练'}")
    print(f"  - 增强开关: rotate={args.rotate}, scale_jitter={args.scale_jitter}")
    print(f"  - 输出目录: {out_dir}")
    print("=" * 72)

    if args.dry_run:
        print("\n[OK] 演练完成 (--dry-run 开启，未启动 GPU 训练)。")
        return

    transform_args: Dict[str, Any] = {
        "image_size": (size, size),
        "random_flip": {"horizontal_prob": 0.5, "vertical_prob": 0.5},
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1,
            "prob": 0.5,
            "strength": 1.0,
        },
        "scale_jitter": (
            {"sizes": None, "min_scale": 0.8, "max_scale": 1.2, "num_scales": 5, "prob": 0.8, "divisible_by": None}
            if args.scale_jitter
            else None
        ),
        "normalize": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    }
    if args.rotate:
        transform_args["random_rotate_90"] = {"prob": 0.5}
        transform_args["random_rotate"] = {"prob": 0.5, "degrees": 15.0}

    lightly_train.train_instance_segmentation(
        out=out_dir,
        model=preset["model"],
        data=sched["data_cfg"],
        steps=steps,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_workers=args.num_workers,
        devices="auto",
        accelerator="auto",
        strategy="auto",
        precision="bf16-mixed",
        float32_matmul_precision="auto",
        num_nodes=1,
        seed=42,
        overwrite=not fine_tune_from_best,
        resume_interrupted=False,
        checkpoint=exported_best if fine_tune_from_best else None,
        model_args={
            "lr": effective_lr,
            "weight_decay": 0.05,
            "lr_warmup_steps": lr_warmup,
            "num_queries": num_queries,
            "backbone_freeze": args.freeze_backbone,
            "loss_dice_coefficient": loss_dice,
            "loss_class_coefficient": loss_class,
            "loss_no_object_coefficient": loss_no_object,
        },
        transform_args=transform_args,
        loader_args=build_loader_args(args.num_workers),
        logger_args={"val_every_num_steps": val_every_steps},
        metric_args={"classwise": True},
        save_checkpoint_args={
            "save_every_num_steps": val_every_steps,
            "save_last": True,
            "save_best": True,
        },
    )

    print(f"\n=== 训练完成 ===\n最优导出模型: {exported_best}")


if __name__ == "__main__":
    main()

