# -*- coding: utf-8 -*-
"""冻结 DINOv3 视觉特征提取器（同时服务于在线蒸馏与融合/金字塔主干）。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import torch
import torch.nn as nn
from torch import Tensor

import core  # noqa: F401  确保 src/ 在 sys.path 中
from lightly_train._models import package_helpers

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3FeatureExtractor(nn.Module):
    """封装 DINOv3 视觉教师/骨干，提供单层最终特征与多层中间空间特征提取。

    约定输入 x 为 [0.0, 1.0] 范围的 RGB Tensor，形状 (B, 3, H, W)。
    内部自动执行 ImageNet mean/std 归一化，保证与 DINOv3 预训练分布完全一致。
    """

    def __init__(
        self,
        model_name: str = "dinov3/vitb16",
        weights_path: str | Path | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze

        wrapped = package_helpers.get_wrapped_model(
            model=model_name,
            num_input_channels=3,
            load_weights=True,
        )
        if hasattr(wrapped, "make_teacher"):
            wrapped.make_teacher()

        self.wrapped = wrapped
        self.backbone = wrapped.get_model()
        self.embed_dim = int(wrapped.feature_dim())
        self.patch_size = int(getattr(self.backbone, "patch_size", 16))

        if weights_path is not None and str(weights_path).strip():
            w_path = Path(weights_path)
            if not w_path.is_file():
                raise FileNotFoundError(f"指定的 DINO 权重文件不存在: {w_path}")
            state_dict = torch.load(w_path, weights_only=True, map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=False)

        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

        if self.freeze:
            self.eval()
            for param in self.parameters():
                param.requires_grad_(False)

    def train(self, mode: bool = True) -> "DINOv3FeatureExtractor":
        """若启用冻结，则始终锁定为 eval 模式（保护归一化统计与内部 Dropout）。"""
        if self.freeze:
            return super().train(False)
        return super().train(mode)

    def normalize(self, x_rgb_01: Tensor) -> Tensor:
        """将 [0, 1] RGB 图像转换为 ImageNet 分布。"""
        return (x_rgb_01.float() - self.mean) / self.std

    def extract_final_features(self, x_rgb_01: Tensor) -> Tensor:
        """提取末层空间特征图，返回形状 (B, D, H/16, W/16)。"""
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            x_norm = self.normalize(x_rgb_01)
            out = self.wrapped.forward_features(x_norm)
            return out["features"]

    def extract_intermediate_features(
        self,
        x_rgb_01: Tensor,
        block_indices: Sequence[int],
    ) -> List[Tensor]:
        """提取指定 Transformer Block 的空间特征图列表，每个形状为 (B, D, H/16, W/16)。"""
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            x_norm = self.normalize(x_rgb_01)
            if hasattr(self.backbone, "get_intermediate_layers"):
                feats = self.backbone.get_intermediate_layers(
                    x_norm,
                    n=list(block_indices),
                    reshape=True,
                    norm=True,
                )
                return list(feats)
            # 回退：若非 ViT 架构则返回末层特征复制
            final_feat = self.wrapped.forward_features(x_norm)["features"]
            return [final_feat for _ in block_indices]

