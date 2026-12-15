# -*- coding: utf-8 -*-
"""Mode 4B：DINOv3 多层特征金字塔主干 + YOLO26 PAN-FPN Neck & Segment26 头训练脚本。

抽取冻结 DINOv3 第 3/6/9/12 层特征构建 P3/P4/P5 多尺度金字塔（辅以高频 Stem 边缘补偿），
直接驱动预训练的 YOLO26 Neck 与 Segment26 分割头。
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
from core.dino_pyramid_model import DINOYoloHeadSegTrainer


def main() -> None:
    parser = build_common_arg_parser(
        description="Mode 4B: DINOv3 金字塔主干 + YOLO26 分割头训练",
        default_config_name="mode4b_dino_yolo_head.yaml",
    )
    args = parser.parse_args()

    cfg = load_experiment_config("mode4b_dino_yolo_head.yaml", args=args)
    out_dir = Path(cfg["_resolved"]["output_dir"])
    resolved_ds_yaml = save_resolved_artifacts(cfg, out_dir)
    print_config_banner(cfg)

    pyr_cfg = cfg["dino_pyramid"]
    print(
        f"[DINO Pyramid] block_indices={pyr_cfg['block_indices']}, "
        f"freeze_dino={pyr_cfg['freeze_dino']}, use_stem_highfreq={pyr_cfg['use_stem_highfreq']}"
    )

    if args.dry_run:
        print("\n[OK] Mode 4B 演练校验通过 (--dry-run 开启，未启动实际训练)。")
        return

    train_kwargs = build_ultralytics_train_kwargs(
        cfg=cfg,
        resolved_dataset_yaml=resolved_ds_yaml,
        project_dir=out_dir.parent,
        run_name=out_dir.name,
    )
    train_kwargs["model"] = str(cfg["models"]["yolo_arch_yaml"])

    trainer = DINOYoloHeadSegTrainer(
        pyramid_cfg=pyr_cfg,
        yolo_arch_yaml=str(cfg["models"]["yolo_arch_yaml"]),
        yolo_weights=str(cfg["models"]["yolo_student"]),
        dino_model_name=str(cfg["models"]["dino_teacher"]),
        dino_weights=cfg["models"].get("dino_weights"),
        overrides=train_kwargs,
    )
    trainer.train()
    print(f"\n[DONE] Mode 4B 训练完成，最优权重: {out_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

