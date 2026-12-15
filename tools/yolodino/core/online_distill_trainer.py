# -*- coding: utf-8 -*-
"""Mode 2 / Mode 3 在线多尺度特征联合蒸馏 Trainer（零污染导出纯原生 YOLO26）。"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
from torch import Tensor
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model

from core.dino_teacher import DINOv3FeatureExtractor
from core.distill_losses import MultiScaleFeatureDistiller, compute_anneal_factor


class _OnlineDistillCriterionWrapper(nn.Module):
    """包装 YOLO 原生 criterion，在计算分割损失时同步附加 DINOv3 在线特征蒸馏损失。"""

    def __init__(
        self,
        base_criterion: nn.Module,
        trainer_ref: "OnlineDistillSegTrainer",
    ) -> None:
        super().__init__()
        self.base_criterion = base_criterion
        # 使用列表包裹避免 PyTorch 将 trainer 注册为子模块
        self._trainer_ref = [trainer_ref]

    def forward(self, preds: Any, batch: Dict[str, Any]) -> tuple[Tensor, Dict[str, Tensor]]:
        loss, loss_items = self.base_criterion(preds, batch)
        trainer = self._trainer_ref[0]

        if trainer.model.training and trainer.distiller is not None and trainer._captured_feats:
            scale_factor = compute_anneal_factor(
                epoch=trainer.epoch,
                total_epochs=trainer.epochs,
                schedule=trainer.distill_cfg.get("anneal_schedule", "cosine"),
                end_ratio=float(trainer.distill_cfg.get("anneal_end_ratio", 0.15)),
            )
            with torch.no_grad():
                teacher_feat = trainer.dino_teacher.extract_final_features(batch["img"])

            student_feats = [trainer._captured_feats[idx] for idx in trainer.tap_layers]
            distill_loss, metrics = trainer.distiller(
                student_feats=student_feats,
                teacher_feat=teacher_feat,
                scale_factor=scale_factor,
            )
            trainer._last_distill_metrics = metrics
            # 将标量蒸馏损失按当前 batch 梯度尺度叠加到总 loss 上（不篡改 loss_items 键结构，保证 Validator 兼容）
            loss = loss + distill_loss * float(batch["img"].shape[0])

        trainer._captured_feats.clear()
        return loss, loss_items

    def update(self) -> None:
        if hasattr(self.base_criterion, "update"):
            self.base_criterion.update()


class OnlineDistillSegTrainer(SegmentationTrainer):
    """在 Ultralytics SegmentationTrainer 训练期挂接 DINOv3 在线蒸馏，产物仍是纯原生 YOLO26。"""

    def __init__(
        self,
        distill_cfg: Dict[str, Any],
        dino_model_name: str = "dinov3/vitb16",
        dino_weights: str | None = None,
        overrides: Dict[str, Any] | None = None,
        _callbacks: Any = None,
    ) -> None:
        self.distill_cfg = dict(distill_cfg)
        self.dino_model_name = dino_model_name
        self.dino_weights = dino_weights
        self.tap_layers: List[int] = [int(i) for i in self.distill_cfg.get("tap_layers", [6, 10, 19])]
        self.tap_weights: List[float] = [float(w) for w in self.distill_cfg.get("tap_weights", [0.45, 0.20, 0.35])]

        self.dino_teacher: DINOv3FeatureExtractor | None = None
        self.distiller: MultiScaleFeatureDistiller | None = None
        self._captured_feats: Dict[int, Tensor] = {}
        self._hook_handles: List[Any] = []
        self._base_criterion: nn.Module | None = None
        self._last_distill_metrics: Dict[str, float] = {}

        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def _infer_tap_channels(self, model: nn.Module, imgsz: int) -> List[int]:
        """用一次无梯度前向探测 tap_layers 各自的真实输出通道数。"""
        probe_feats: Dict[int, Tensor] = {}
        handles = []
        for idx in self.tap_layers:
            def _probe_hook(_mod: nn.Module, _inp: Any, out: Tensor, layer_idx: int = idx) -> None:
                probe_feats[layer_idx] = out
            handles.append(model.model[idx].register_forward_hook(_probe_hook))

        was_training = model.training
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, imgsz, imgsz, device=self.device)
            model(dummy)
        if was_training:
            model.train()
        for h in handles:
            h.remove()

        return [int(probe_feats[idx].shape[1]) for idx in self.tap_layers]

    def _register_distill_hooks(self, model: nn.Module) -> None:
        """在目标层注册训练期特征捕获 Hook。"""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        for idx in self.tap_layers:
            def _capture_hook(_mod: nn.Module, _inp: Any, out: Tensor, layer_idx: int = idx) -> None:
                if self.model.training:
                    self._captured_feats[layer_idx] = out
            self._hook_handles.append(model.model[idx].register_forward_hook(_capture_hook))

    def _setup_train(self) -> None:
        super()._setup_train()
        base_model = unwrap_model(self.model)

        # 1. 初始化冻结的 DINOv3 教师（不挂在 self.model 上，不污染权重导出）
        self.dino_teacher = DINOv3FeatureExtractor(
            model_name=self.dino_model_name,
            weights_path=self.dino_weights,
            freeze=True,
        ).to(self.device)

        # 2. 探测学生各层通道数并构建可训练投影头
        tap_channels = self._infer_tap_channels(base_model, imgsz=int(self.args.imgsz))
        self.distiller = MultiScaleFeatureDistiller(
            student_channels=tap_channels,
            teacher_dim=self.dino_teacher.embed_dim,
            tap_weights=self.tap_weights,
            lambda_cos=float(self.distill_cfg.get("lambda_cos", 0.60)),
            lambda_affinity=float(self.distill_cfg.get("lambda_affinity", 0.25)),
        ).to(self.device)

        # 3. 将投影头参数追加到优化器中
        proj_lr = float(self.args.lr0) * float(self.distill_cfg.get("projector_lr_mult", 2.0))
        self.optimizer.add_param_group(
            {
                "params": list(self.distiller.parameters()),
                "lr": proj_lr,
                "initial_lr": proj_lr,
                "weight_decay": 1e-4,
            }
        )

        # 4. 注册特征捕获 Hook 与 criterion 包装器
        self._register_distill_hooks(base_model)
        if getattr(base_model, "criterion", None) is None:
            base_model.criterion = base_model.init_criterion()
        self._base_criterion = base_model.criterion
        base_model.criterion = _OnlineDistillCriterionWrapper(self._base_criterion, self)

        LOGGER.info(
            f"[YOLODINO] 在线蒸馏已挂载: teacher={self.dino_model_name} ({self.dino_teacher.embed_dim}d), "
            f"tap_layers={self.tap_layers}, tap_channels={tap_channels}"
        )

    def save_model(self) -> bool:
        """保存前临时还原原生 criterion，确保导出的 .pt 为 100% 纯净原版 YOLO26。"""
        base_model = unwrap_model(self.model)
        wrapped_crit = getattr(base_model, "criterion", None)
        if self._base_criterion is not None:
            base_model.criterion = self._base_criterion
        try:
            return super().save_model()
        finally:
            if wrapped_crit is not None:
                base_model.criterion = wrapped_crit

