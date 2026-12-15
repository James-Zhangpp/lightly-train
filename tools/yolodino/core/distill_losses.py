# -*- coding: utf-8 -*-
"""多尺度空间特征蒸馏损失与余弦退火调度器（用于 Mode 2 / Mode 3）。"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiScaleFeatureDistiller(nn.Module):
    """将 YOLO26 多层空间特征对齐至 DINOv3 教师特征空间。

    包含两项互补蒸馏损失：
      1. 像素级余弦方向对齐 (Cosine Alignment)：逐网格约束局部语义方向；
      2. 空间自相似亲和矩阵对齐 (Spatial Affinity / Gram Loss)：对齐 patch 间长程关系，
         帮助 CNN 学生区分反光背景与真实目标主体。
    """

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_dim: int,
        tap_weights: Sequence[float],
        lambda_cos: float = 0.60,
        lambda_affinity: float = 0.25,
    ) -> None:
        super().__init__()
        if len(student_channels) != len(tap_weights):
            raise ValueError("student_channels 与 tap_weights 长度必须一致")

        self.teacher_dim = int(teacher_dim)
        self.tap_weights = [float(w) for w in tap_weights]
        self.lambda_cos = float(lambda_cos)
        self.lambda_affinity = float(lambda_affinity)

        self.projectors = nn.ModuleList(
            [
                nn.Conv2d(int(c_in), self.teacher_dim, kernel_size=1, bias=False)
                for c_in in student_channels
            ]
        )

    @staticmethod
    def _spatial_affinity_loss(s_norm: Tensor, t_norm: Tensor) -> Tensor:
        """计算特征图空间 patch 自相似矩阵 (N, N) 的 L1/MSE 差异（限制最大边长 <= 32 省显存）。"""
        if s_norm.shape[-1] > 32 or s_norm.shape[-2] > 32:
            s_norm = F.adaptive_avg_pool2d(s_norm, output_size=(32, 32))
            t_norm = F.adaptive_avg_pool2d(t_norm, output_size=(32, 32))
            s_norm = F.normalize(s_norm, dim=1, p=2)
            t_norm = F.normalize(t_norm, dim=1, p=2)

        b, c, h, w = s_norm.shape
        s_flat = s_norm.view(b, c, h * w)          # (B, C, N)
        t_flat = t_norm.view(b, c, h * w)          # (B, C, N)
        s_sim = torch.bmm(s_flat.transpose(1, 2), s_flat)  # (B, N, N)
        t_sim = torch.bmm(t_flat.transpose(1, 2), t_flat)  # (B, N, N)
        return F.mse_loss(s_sim, t_sim)

    def forward(
        self,
        student_feats: Sequence[Tensor],
        teacher_feat: Tensor,
        scale_factor: float = 1.0,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """计算加权总蒸馏损失及各分项日志字典。"""
        device = teacher_feat.device
        total_cos = torch.zeros((), device=device, dtype=torch.float32)
        total_aff = torch.zeros((), device=device, dtype=torch.float32)
        weight_sum = sum(self.tap_weights) or 1.0

        for idx, (s_feat, proj, w) in enumerate(
            zip(student_feats, self.projectors, self.tap_weights)
        ):
            s_proj = proj(s_feat.float())
            if s_proj.shape[-2:] == teacher_feat.shape[-2:]:
                t_aligned = teacher_feat.float()
            else:
                t_aligned = F.adaptive_avg_pool2d(teacher_feat.float(), output_size=s_proj.shape[-2:])

            s_norm = F.normalize(s_proj, dim=1, p=2)
            t_norm = F.normalize(t_aligned, dim=1, p=2)

            # 1 - cosine_similarity 在通道维度求均值
            cos_loss = (1.0 - (s_norm * t_norm).sum(dim=1)).mean()
            total_cos = total_cos + (w / weight_sum) * cos_loss

            # 仅对最精细的或第一个空间对齐层计算 Affinity 矩阵损失，兼顾精度与速度
            if self.lambda_affinity > 0 and idx == 0:
                total_aff = total_aff + self._spatial_affinity_loss(s_norm, t_norm)

        distill_loss = scale_factor * (
            self.lambda_cos * total_cos + self.lambda_affinity * total_aff
        )
        metrics = {
            "distill_cos": float(total_cos.detach().item()),
            "distill_aff": float(total_aff.detach().item()),
            "distill_scale": float(scale_factor),
        }
        return distill_loss, metrics


def compute_anneal_factor(
    epoch: int,
    total_epochs: int,
    schedule: str = "cosine",
    end_ratio: float = 0.15,
) -> float:
    """计算蒸馏损失权重退火系数：前期高权重引导，后期平滑衰减至 end_ratio。"""
    if total_epochs <= 1 or schedule == "constant":
        return 1.0
    progress = min(max(float(epoch) / float(max(total_epochs - 1, 1)), 0.0), 1.0)
    if schedule == "linear":
        return 1.0 - (1.0 - end_ratio) * progress
    # cosine
    return end_ratio + 0.5 * (1.0 - end_ratio) * (1.0 + math.cos(math.pi * progress))

