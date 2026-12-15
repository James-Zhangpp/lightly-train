# -*- coding: utf-8 -*-
"""Mode 4A：双骨干门控特征融合训练脚本 (YOLO26 CNN + 冻结 DINOv3 -> Gated P4/P5)。

保留 YOLO26 锐利 CNN 像素边缘，同时通过零初始化门控残差适配器融合 DINOv3 全局抗反光语义。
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
from core.dual_backbone_model import DualBackboneSegTrainer


def main() -> None:
    parser = build_common_arg_parser(
        description="Mode 4A: YOLO26 + DINOv3 双骨干门控融合训练",
        default_config_name="mode4a_dual_backbone.yaml",
    )
    args = parser.parse_args()

    cfg = load_experiment_config("mode4a_dual_backbone.yaml", args=args)
    out_dir = Path(cfg["_resolved"]["output_dir"])
    resolved_ds_yaml = save_resolved_artifacts(cfg, out_dir)
    print_config_banner(cfg)

    db_cfg = cfg["dual_backbone"]
    print(
        f"[Dual Backbone] dino_layers={db_cfg['dino_layers']}, "
        f"inject_layers={db_cfg['inject_layers']}, gate_init={db_cfg['gate_init']}"
    )

    if args.dry_run:
        print("\n[OK] Mode 4A 演练校验通过 (--dry-run 开启，未启动实际训练)。")
        return

    train_kwargs = build_ultralytics_train_kwargs(
        cfg=cfg,
        resolved_dataset_yaml=resolved_ds_yaml,
        project_dir=out_dir.parent,
        run_name=out_dir.name,
    )
    train_kwargs["model"] = str(cfg["models"]["yolo_arch_yaml"])

    trainer = DualBackboneSegTrainer(
        fusion_cfg=db_cfg,
        yolo_arch_yaml=str(cfg["models"]["yolo_arch_yaml"]),
        yolo_weights=str(cfg["models"]["yolo_student"]),
        dino_model_name=str(cfg["models"]["dino_teacher"]),
        dino_weights=cfg["models"].get("dino_weights"),
        overrides=train_kwargs,
    )
    trainer.train()
    print(f"\n[DONE] Mode 4A 训练完成，最优双骨干融合权重: {out_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

