# -*- coding: utf-8 -*-
"""Mode 2：在线多尺度特征联合蒸馏训练脚本（推荐小样本高精度方案）。

在 YOLO26-Seg 有监督训练的同时挂接冻结 DINOv3 教师，同步优化：
  Total Loss = YOLO Seg Loss + 退火权重 * (余弦特征对齐 + 空间自相似亲和矩阵对齐)
训练产物为 100% 纯净原版 YOLO26 权重，推理零额外耗时。
"""

from __future__ import annotations

from pathlib import Path

import core  # noqa: F401
from core.config_loader import (
    build_common_arg_parser,
    build_ultralytics_train_kwargs,
    load_experiment_config,
    print_config_banner,
    save_resolved_artifacts,
)
from core.online_distill_trainer import OnlineDistillSegTrainer


def main() -> None:
    parser = build_common_arg_parser(
        description="Mode 2: DINOv3 -> YOLO26-Seg 在线多尺度联合蒸馏训练",
        default_config_name="mode2_online_distill.yaml",
    )
    args = parser.parse_args()

    cfg = load_experiment_config("mode2_online_distill.yaml", args=args)
    out_dir = Path(cfg["_resolved"]["output_dir"])
    resolved_ds_yaml = save_resolved_artifacts(cfg, out_dir)
    print_config_banner(cfg)

    on_cfg = cfg["online_distill"]
    print(
        f"[Online Distill] tap_layers={on_cfg['tap_layers']}, "
        f"lambda_cos={on_cfg['lambda_cos']}, lambda_affinity={on_cfg['lambda_affinity']}, "
        f"anneal={on_cfg['anneal_schedule']} -> {on_cfg['anneal_end_ratio']}"
    )

    if args.dry_run:
        print("\n[OK] Mode 2 演练校验通过 (--dry-run 开启，未启动实际训练)。")
        return

    train_kwargs = build_ultralytics_train_kwargs(
        cfg=cfg,
        resolved_dataset_yaml=resolved_ds_yaml,
        project_dir=out_dir.parent,
        run_name=out_dir.name,
    )
    train_kwargs["model"] = str(cfg["models"]["yolo_student"])

    trainer = OnlineDistillSegTrainer(
        distill_cfg=on_cfg,
        dino_model_name=str(cfg["models"]["dino_teacher"]),
        dino_weights=cfg["models"].get("dino_weights"),
        overrides=train_kwargs,
    )
    trainer.train()
    print(f"\n[DONE] Mode 2 训练完成，最优纯 YOLO26 权重: {out_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

