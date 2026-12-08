# -*- coding: utf-8 -*-
"""LTDETRv2-Seg 实例分割统一训练脚本（YOLO 数据集格式）。

支持通过 --arch 在 LTDETRv2 系列模型间一键切换：
  - s : ltdetrv2-seg-s-coco
  - m : ltdetrv2-seg-m-coco (默认，工业部署精度/速度均衡)
  - l : ltdetrv2-seg-l-coco
  - x : ltdetrv2-seg-x-coco

用法示例：
  # 演练检查（不启动训练）
  python tools/instance_seg/train/train_ltdetrv2_yolo.py --arch m --dataset tools/DataSet/weldingseg-yolo --dry-run

  # 启动 LTDETRv2-seg-m 训练（含旋转增强）
  python tools/instance_seg/train/train_ltdetrv2_yolo.py --arch m --dataset tools/DataSet/weldingseg-yolo --rotate

  # 切换为更大容量模型 l 或更轻量模型 s
  python tools/instance_seg/train/train_ltdetrv2_yolo.py --arch s --dataset tools/DataSet/weldingseg-yolo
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

DEFAULT_DATASET_ROOT = TOOLS_DIR / "DataSet" / "weldingseg-yolo"

LTDETRV2_PRESETS: Dict[str, Dict[str, Any]] = {
    "s": {
        "model": "ltdetrv2-seg-s-coco",
        "size": 512,
        "batch_size": 8,
        "grad_accum": 1,
        "epochs": 80,
        "lr_full": 2e-4,
        "lr_frozen": 3e-4,
    },
    "m": {
        "model": "ltdetrv2-seg-m-coco",
        "size": 512,
        "batch_size": 6,
        "grad_accum": 1,
        "epochs": 80,
        "lr_full": 2e-4,
        "lr_frozen": 3e-4,
    },
    "l": {
        "model": "ltdetrv2-seg-l-coco",
        "size": 512,
        "batch_size": 4,
        "grad_accum": 2,
        "epochs": 80,
        "lr_full": 1.5e-4,
        "lr_frozen": 2e-4,
    },
    "x": {
        "model": "ltdetrv2-seg-x-coco",
        "size": 512,
        "batch_size": 2,
        "grad_accum": 4,
        "epochs": 80,
        "lr_full": 1e-4,
        "lr_frozen": 2e-4,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LTDETRv2-Seg 统一训练脚本 (YOLO 格式)")
    parser.add_argument(
        "--arch",
        choices=list(LTDETRV2_PRESETS.keys()),
        default="m",
        help="LTDETRv2 模型规格预设 (默认: m)",
    )
    add_common_yolo_args(parser, default_dataset=DEFAULT_DATASET_ROOT)
    parser.add_argument("--no-ema", action="store_true", help="禁用 EMA 模型平滑（默认开启）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = LTDETRV2_PRESETS[args.arch]

    size = args.size or preset["size"]
    batch_size = args.batch_size or preset["batch_size"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    epochs = args.epochs or preset["epochs"]
    use_ema = not args.no_ema

    if batch_size <= 0 or grad_accum <= 0 or size <= 0:
        raise ValueError("size / batch_size / grad_accum 必须均大于 0")

    ds_tag = args.collection_name or args.dataset.name
    out_dir = (args.out or (PROJECT_ROOT / "out" / f"{ds_tag}_ltdetrv2_{args.arch}")).resolve()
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
        min_steps_scratch=800,
        min_steps_finetune=600,
        finetune_epoch_scale=0.75,
        warmup_ratio_scratch=(0.06, 0.12),
        warmup_ratio_finetune=(0.04, 0.08),
    )

    base_lr = args.lr if args.lr is not None else (
        preset["lr_frozen"] if args.freeze_backbone else preset["lr_full"]
    )
    effective_lr = base_lr if not fine_tune_from_best else base_lr * 0.5
    steps = sched["total_steps"]
    lr_warmup = sched["lr_warmup_steps"]
    val_every_steps = sched["val_every_steps"]

    print("=" * 72)
    print(f"【LTDETRv2-Seg YOLO 统一训练调度 | arch={args.arch}】")
    print("=" * 72)
    print(f"  - 模型权重: {preset['model']}")
    print(f"  - 数据集根目录: {sched['dataset_root']}")
    print(f"  - 样本数: train={sched['num_train_images']} 张, val={sched['num_val_images']} 张")
    print(f"  - 有效训练类别: {sched['active_classes']} (忽略: {sched['ignore_classes'] or '无'})")
    print(f"  - 输入分辨率: {size} x {size}")
    print(f"  - 批大小: {batch_size} × 梯度累积 {grad_accum} = 等效 {batch_size * grad_accum}")
    print(f"  - 学习率: {effective_lr} (Warmup 步数: {lr_warmup[1]})")
    print(f"  - 调度步数: {sched['steps_per_epoch']} 步/轮 × {sched['actual_epochs']} 轮 = {steps} 步")
    print(f"  - 验证/保存间隔: 每 {val_every_steps} 步")
    print(f"  - EMA: {'开启' if use_ema else '关闭'} | Backbone: {'冻结' if args.freeze_backbone else '全量训练'}")
    print(f"  - 模式: {'微调 exported_best' if fine_tune_from_best else '全新训练'} | 旋转增强: {args.rotate}")
    print(f"  - 输出目录: {out_dir}")
    print("=" * 72)

    if args.dry_run:
        print("\n[OK] 演练完成 (--dry-run 开启，未启动 GPU 训练)。")
        return

    transform_args: Dict[str, Any] = {
        "image_size": (size, size),
        "random_flip": {"horizontal_prob": 0.5, "vertical_prob": 0.5},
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
            "weight_decay": 1e-4,
            "lr_warmup_steps": lr_warmup[1],
            "backbone_freeze": args.freeze_backbone,
            "use_ema_model": use_ema,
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

