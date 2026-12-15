# -*- coding: utf-8 -*-
"""Mode 4A：双骨干门控特征融合模型 (YOLO26 CNN + 冻结 DINOv3 -> Gated P4/P5 融合)。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import LOGGER

from core.dino_teacher import DINOv3FeatureExtractor


class GatedSpatialAdapter(nn.Module):
    """零初始化深度可分离门控残差适配器。

    初始 gate=0 时输出恒为 0，100% 保留 YOLO26 原预训练表征；
    随训练进行，通过 tanh(gate) 平滑引入 DINOv3 的语义与抗反光特征。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
            nn.BatchNorm2d(out_dim),
        )
        self.gate = nn.Parameter(torch.full((1, out_dim, 1, 1), float(gate_init)))

    def forward(self, dino_feat: Tensor, target_hw: tuple[int, int]) -> Tensor:
        feat = dino_feat
        if feat.shape[-2:] != target_hw:
            feat = F.adaptive_avg_pool2d(feat, output_size=target_hw)
        return torch.tanh(self.gate) * self.proj(feat)


class DualBackboneSegmentationModel(SegmentationModel):
    """双骨干门控融合分割模型：YOLO26 CNN 骨干 + 冻结 DINOv3 语义分支。"""

    def __init__(
        self,
        cfg: str | Dict[str, Any] = "yolo26m-seg.yaml",
        ch: int = 3,
        nc: int | None = None,
        verbose: bool = True,
        dino_model_name: str = "dinov3/vitb16",
        dino_weights: str | None = None,
        dino_layers: Sequence[int] = (5, 11),
        inject_layers: Sequence[int] = (6, 10),
        gate_init: float = 0.0,
    ) -> None:
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.dino_layers = [int(i) for i in dino_layers]
        self.inject_layers = [int(i) for i in inject_layers]

        self.dino_branch = DINOv3FeatureExtractor(
            model_name=dino_model_name,
            weights_path=dino_weights,
            freeze=True,
        )
        dino_concat_dim = self.dino_branch.embed_dim * len(self.dino_layers)

        # 探测注入层通道数以构建对应适配器
        layer_channels = self._probe_inject_channels()
        self.dino_adapters = nn.ModuleDict(
            {
                str(idx): GatedSpatialAdapter(
                    in_dim=dino_concat_dim,
                    out_dim=layer_channels[idx],
                    gate_init=gate_init,
                )
                for idx in self.inject_layers
            }
        )

    def _probe_inject_channels(self) -> Dict[int, int]:
        """探测目标注入层的输出通道数。"""
        channels: Dict[int, int] = {}
        hooks = []
        for idx in self.inject_layers:
            def _hk(_mod: nn.Module, _inp: Any, out: Tensor, layer_idx: int = idx) -> None:
                channels[layer_idx] = int(out.shape[1])
            hooks.append(self.model[idx].register_forward_hook(_hk))

        was_training = self.training
        self.eval()
        with torch.no_grad():
            super()._predict_once(torch.zeros(1, 3, 256, 256))
        if was_training:
            self.train()
        for h in hooks:
            h.remove()
        return channels

    def _extract_dino_concat(self, x_rgb_01: Tensor) -> Tensor:
        feats = self.dino_branch.extract_intermediate_features(x_rgb_01, self.dino_layers)
        return torch.cat(feats, dim=1)

    def _predict_once(
        self,
        x: Tensor,
        profile: bool = False,
        visualize: bool = False,
        embed: list | int | None = None,
    ) -> Any:
        # super().__init__() 内部会触发一次 stride 探测前向，此时子模块尚未挂载
        if not hasattr(self, "dino_adapters"):
            return super()._predict_once(x, profile=profile, embed=embed)

        dino_concat = self._extract_dino_concat(x)

        y, dt, embeddings = [], [], []
        n = embed if isinstance(embed, int) else 0
        embed_set = frozenset(range(len(self.model))[i] for i in embed) if embed and not n else {-1}
        max_idx = max(embed_set)

        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)

            # 在指定的 Backbone P4 / P5 层注入门控 DINOv3 语义特征
            layer_key = str(m.i)
            if layer_key in self.dino_adapters:
                x = x + self.dino_adapters[layer_key](dino_concat.to(dtype=x.dtype), target_hw=x.shape[-2:])

            y.append(x if m.i in self.save else None)
            if m.i in embed_set:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return (*(x if isinstance(x, tuple) else (x,)), *(y[j] for j in m.f[:n])) if n else x


class DualBackboneSegTrainer(SegmentationTrainer):
    """Mode 4A 专用训练器：构建 DualBackboneSegmentationModel 并加载 YOLO26 预训练权重。"""

    def __init__(
        self,
        fusion_cfg: Dict[str, Any],
        yolo_arch_yaml: str = "yolo26m-seg.yaml",
        yolo_weights: str = "yolo26m-seg.pt",
        dino_model_name: str = "dinov3/vitb16",
        dino_weights: str | None = None,
        overrides: Dict[str, Any] | None = None,
        _callbacks: Any = None,
    ) -> None:
        self.fusion_cfg = dict(fusion_cfg)
        self.yolo_arch_yaml = yolo_arch_yaml
        self.yolo_weights = yolo_weights
        self.dino_model_name = dino_model_name
        self.dino_weights = dino_weights
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def get_model(
        self,
        cfg: dict | str | None = None,
        weights: torch.nn.Module | None = None,
        verbose: bool = True,
    ) -> DualBackboneSegmentationModel:
        nc = int(self.data["nc"])
        model = DualBackboneSegmentationModel(
            cfg=self.yolo_arch_yaml,
            nc=nc,
            verbose=verbose,
            dino_model_name=self.dino_model_name,
            dino_weights=self.dino_weights,
            dino_layers=self.fusion_cfg.get("dino_layers", [5, 11]),
            inject_layers=self.fusion_cfg.get("inject_layers", [6, 10]),
            gate_init=float(self.fusion_cfg.get("gate_init", 0.0)),
        )

        # 加载 YOLO26 预训练权重（若类别数不同则跳过 Head 类别分支，保留骨干与 Neck 权重）
        if self.yolo_weights and Path(self.yolo_weights).suffix == ".pt":
            try:
                pre_yolo = YOLO(self.yolo_weights)
                pre_sd = pre_yolo.model.state_dict()
                cur_sd = model.state_dict()
                matched = {
                    k: v for k, v in pre_sd.items()
                    if k in cur_sd and cur_sd[k].shape == v.shape
                }
                model.load_state_dict(matched, strict=False)
                LOGGER.info(
                    f"[YOLODINO-4A] 已迁移 YOLO26 预训练权重 {len(matched)}/{len(pre_sd)} 个张量"
                )
            except Exception as e:
                LOGGER.warning(f"[YOLODINO-4A] 加载预训练权重 {self.yolo_weights} 失败，将使用随机初始化: {e}")

        return model

