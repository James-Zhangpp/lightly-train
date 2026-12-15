# -*- coding: utf-8 -*-
"""Mode 3：混合双阶段防遗忘蒸馏训练脚本（离线预蒸馏 + 在线退火约束微调）。

Stage 1: 使用 DINOv3 离线空间蒸馏初始化 YOLO26 骨干；
Stage 2: 使用较低学习率 + 在线 DINOv3 特征退火约束微调，防止微调阶段遗忘预蒸馏语义，
         同时导出 100% 纯原生 YOLO26 单模型。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import core  # noqa: F401
import lightly_train
from core.config_loader import (
    build_common_arg_parser,
    build_ultralytics_train_kwargs,
    load_experiment_config,
    print_config_banner,
    resolve_project_path,
    save_resolved_artifacts,
)
from core.online_distill_trainer import OnlineDistillSegTrainer


def main() -> None:
    parser = build_common_arg_parser(
        description="Mode 3: 离线预蒸馏 + 在线防遗忘联合微调",
        default_config_name="mode3_hybrid_distill.yaml",
    )
    parser.add_argument("--skip-stage1", action="store_true", help="跳过 Stage 1 预蒸馏（复用已有 exported_last.pt）")
    args = parser.parse_args()

    cfg = load_experiment_config("mode3_hybrid_distill.yaml", args=args)
    out_dir = Path(cfg["_resolved"]["output_dir"])
    resolved_ds_yaml = save_resolved_artifacts(cfg, out_dir)
    print_config_banner(cfg)

    off_cfg = cfg["offline_distill"]
    on_cfg = cfg["online_distill"]
    stage1_dir = out_dir / "stage1_distill"
    stage1_exported = stage1_dir / "exported_models" / "exported_last.pt"

    unlabeled_dirs: List[str] = [cfg["_resolved"]["train_img_dir"]]
    for extra in off_cfg.get("extra_unlabeled_dirs", []):
        p = resolve_project_path(extra)
        if p.is_dir():
            unlabeled_dirs.append(str(p))

    print(f"[Stage 1] 预蒸馏: method={off_cfg['method']}, epochs={off_cfg['epochs']}")
    print(f"[Stage 2] 在线防遗忘微调: tap_layers={on_cfg['tap_layers']}, lr0={cfg['train']['lr0']}")

    if args.dry_run:
        print("\n[OK] Mode 3 演练校验通过 (--dry-run 开启，未启动实际训练)。")
        return

    # 1. Stage 1：离线预蒸馏
    if args.skip_stage1 and stage1_exported.is_file():
        print(f"\n>>> [Stage 1] 检测到 --skip-stage1，直接复用: {stage1_exported}")
    else:
        print("\n>>> [Stage 1] 启动 DINOv3 -> YOLO26 离线预蒸馏...")
        student_name = cfg["models"]["yolo_student"]
        if not student_name.startswith("ultralytics/"):
            student_name = f"ultralytics/{student_name}"

        lightly_train.pretrain(
            out=stage1_dir,
            data=unlabeled_dirs if len(unlabeled_dirs) > 1 else unlabeled_dirs[0],
            model=student_name,
            method=str(off_cfg["method"]),
            method_args={
                "teacher": str(cfg["models"]["dino_teacher"]),
                "teacher_weights": cfg["models"].get("dino_weights"),
                "loss_local_weight": float(off_cfg.get("loss_local_weight", 1.0)),
            },
            epochs=int(off_cfg["epochs"]),
            batch_size=int(off_cfg["batch_size"]),
            gradient_accumulation_steps=int(off_cfg.get("grad_accum", 1)),
            precision=str(off_cfg.get("precision", "bf16-mixed")),
            num_workers=int(cfg["workers"]),
            seed=int(cfg["seed"]),
            overwrite=True,
            transform_args={"image_size": (int(cfg["train"]["imgsz"]), int(cfg["train"]["imgsz"]))},
        )

    if not stage1_exported.is_file():
        raise FileNotFoundError(f"Stage 1 预蒸馏权重未生成: {stage1_exported}")

    # 2. Stage 2：加载预蒸馏权重 + 在线退火特征约束微调
    print(f"\n>>> [Stage 2] 加载预蒸馏权重启动在线防遗忘联合微调: {stage1_exported}")
    train_kwargs = build_ultralytics_train_kwargs(
        cfg=cfg,
        resolved_dataset_yaml=resolved_ds_yaml,
        project_dir=out_dir.parent,
        run_name=out_dir.name,
    )
    train_kwargs["model"] = str(stage1_exported)

    trainer = OnlineDistillSegTrainer(
        distill_cfg=on_cfg,
        dino_model_name=str(cfg["models"]["dino_teacher"]),
        dino_weights=cfg["models"].get("dino_weights"),
        overrides=train_kwargs,
    )
    trainer.train()
    print(f"\n[DONE] Mode 3 训练完成，最优纯 YOLO26 权重: {out_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

