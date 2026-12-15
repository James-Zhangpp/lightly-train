# -*- coding: utf-8 -*-
"""Mode 4B：DINOv3 多层特征金字塔主干 + YOLO26 PAN-FPN Neck & Segment26 头。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import LOGGER

from core.dino_teacher import DINOv3FeatureExtractor


class DINOv3PyramidAdapter(nn.Module):
    """将 DINOv3 的 4 个中间块特征 (全为 32x32) 转换为 P3(64x64), P4(32x32), P5(16x16) 金字塔。"""

    def __init__(
        self,
        dino_dim: int,
        p3_ch: int,
        p4_ch: int,
        p5_ch: int,
        use_stem_highfreq: bool = True,
    ) -> None:
        super().__init__()
        self.use_stem_highfreq = use_stem_highfreq

        # 浅层 (block 2, 5) 2x 反卷积升采样至 64x64，保留细粒度空间几何
        self.p3_up = nn.Sequential(
            nn.Conv2d(dino_dim * 2, p3_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(p3_ch),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(p3_ch, p3_ch, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(p3_ch),
            nn.SiLU(inplace=True),
        )
        # 可选：轻量级 3x3 CNN 高频边缘补偿支路 (stride=8 -> 64x64) 弥补 ViT patch=16 像素锐度
        if self.use_stem_highfreq:
            self.hf_stem = nn.Sequential(
                nn.Conv2d(3, p3_ch // 4, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(p3_ch // 4),
                nn.SiLU(inplace=True),
                nn.Conv2d(p3_ch // 4, p3_ch // 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(p3_ch // 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(p3_ch // 2, p3_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(p3_ch),
                nn.SiLU(inplace=True),
            )
            self.p3_fuse = nn.Sequential(
                nn.Conv2d(p3_ch, p3_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(p3_ch),
                nn.SiLU(inplace=True),
            )

        # 中层 (block 8) 直接 1:1 投影为 P4 (32x32)
        self.p4_proj = nn.Sequential(
            nn.Conv2d(dino_dim, p4_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(p4_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(p4_ch, p4_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(p4_ch),
            nn.SiLU(inplace=True),
        )

        # 深层 (block 11) 2x 下采样投影为 P5 (16x16)
        self.p5_down = nn.Sequential(
            nn.Conv2d(dino_dim, p5_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(p5_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(p5_ch, p5_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(p5_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x_img: Tensor, dino_feats: Sequence[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        f_b2, f_b5, f_b8, f_b11 = dino_feats
        p3 = self.p3_up(torch.cat([f_b2, f_b5], dim=1))
        if self.use_stem_highfreq:
            hf = self.hf_stem(x_img.float())
            if hf.shape[-2:] != p3.shape[-2:]:
                hf = F.interpolate(hf, size=p3.shape[-2:], mode="bilinear", align_corners=False)
            p3 = self.p3_fuse(p3 + hf)
        p4 = self.p4_proj(f_b8)
        p5 = self.p5_down(f_b11)
        return p3, p4, p5


class DINOBackboneYoloSegModel(SegmentationModel):
    """用 DINOv3 金字塔替换 YOLO26 Backbone (层 0..10)，完整复用 Neck (11..22) 与 Segment26 头 (23)。"""

    NECK_START_IDX = 11
    BACKBONE_SLOT_INDICES = (4, 6, 10)  # P3(64x64), P4(32x32), P5(16x16)

    def __init__(
        self,
        cfg: str | Dict[str, Any] = "yolo26m-seg.yaml",
        ch: int = 3,
        nc: int | None = None,
        verbose: bool = True,
        dino_model_name: str = "dinov3/vitb16",
        dino_weights: str | None = None,
        block_indices: Sequence[int] = (2, 5, 8, 11),
        freeze_dino: bool = True,
        use_stem_highfreq: bool = True,
    ) -> None:
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.block_indices = [int(i) for i in block_indices]
        if len(self.block_indices) != 4:
            raise ValueError(f"block_indices 必须包含 4 个层索引，当前为: {self.block_indices}")

        slot_channels = self._probe_backbone_slot_channels()
        self.dino_backbone = DINOv3FeatureExtractor(
            model_name=dino_model_name,
            weights_path=dino_weights,
            freeze=freeze_dino,
        )
        self.pyramid_adapter = DINOv3PyramidAdapter(
            dino_dim=self.dino_backbone.embed_dim,
            p3_ch=slot_channels[4],
            p4_ch=slot_channels[6],
            p5_ch=slot_channels[10],
            use_stem_highfreq=use_stem_highfreq,
        )

        # 冻结原 YOLO CNN Backbone (0..10) 避免产生无用梯度与占用优化器状态
        for idx in range(self.NECK_START_IDX):
            for p in self.model[idx].parameters():
                p.requires_grad_(False)

    def _probe_backbone_slot_channels(self) -> Dict[int, int]:
        channels: Dict[int, int] = {}
        hooks = []
        for idx in self.BACKBONE_SLOT_INDICES:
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

    def _predict_once(
        self,
        x: Tensor,
        profile: bool = False,
        visualize: bool = False,
        embed: list | int | None = None,
    ) -> Any:
        # super().__init__() 内部会触发一次 stride 探测前向，此时金字塔适配器尚未挂载
        if not hasattr(self, "pyramid_adapter"):
            return super()._predict_once(x, profile=profile, embed=embed)

        # 1. 用 DINOv3 + 金字塔适配器生成 P3, P4, P5
        dino_feats = self.dino_backbone.extract_intermediate_features(x, self.block_indices)
        p3, p4, p5 = self.pyramid_adapter(
            x, [f.to(dtype=x.dtype) for f in dino_feats]
        )

        # 2. 直接构造 y[0..10] 特征槽位并从 Neck 第 11 层开始前向传播
        y: list[Any] = [None] * self.NECK_START_IDX
        y[4] = p3
        y[6] = p4
        y[10] = p5
        x_cur: Any = p5

        dt, embeddings = [], []
        n = embed if isinstance(embed, int) else 0
        embed_set = frozenset(range(len(self.model))[i] for i in embed) if embed and not n else {-1}
        max_idx = max(embed_set)

        for m in self.model[self.NECK_START_IDX:]:
            if m.f != -1:
                x_cur = y[m.f] if isinstance(m.f, int) else [x_cur if j == -1 else y[j] for j in m.f]
            if profile:
                self._profile_one_layer(m, x_cur, dt)
            x_cur = m(x_cur)
            y.append(x_cur if m.i in self.save else None)
            if m.i in embed_set:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x_cur, (1, 1)).squeeze(-1).squeeze(-1))
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return (*(x_cur if isinstance(x_cur, tuple) else (x_cur,)), *(y[j] for j in m.f[:n])) if n else x_cur


class DINOYoloHeadSegTrainer(SegmentationTrainer):
    """Mode 4B 专用训练器：DINOv3 金字塔主干 + 预训练 YOLO26 Neck/Segment26 头。"""

    def __init__(
        self,
        pyramid_cfg: Dict[str, Any],
        yolo_arch_yaml: str = "yolo26m-seg.yaml",
        yolo_weights: str = "yolo26m-seg.pt",
        dino_model_name: str = "dinov3/vitb16",
        dino_weights: str | None = None,
        overrides: Dict[str, Any] | None = None,
        _callbacks: Any = None,
    ) -> None:
        self.pyramid_cfg = dict(pyramid_cfg)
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
    ) -> DINOBackboneYoloSegModel:
        nc = int(self.data["nc"])
        model = DINOBackboneYoloSegModel(
            cfg=self.yolo_arch_yaml,
            nc=nc,
            verbose=verbose,
            dino_model_name=self.dino_model_name,
            dino_weights=self.dino_weights,
            block_indices=self.pyramid_cfg.get("block_indices", [2, 5, 8, 11]),
            freeze_dino=bool(self.pyramid_cfg.get("freeze_dino", True)),
            use_stem_highfreq=bool(self.pyramid_cfg.get("use_stem_highfreq", True)),
        )

        # 加载 YOLO26 Neck (11..22) 与 Segment26 头 (23) 的预训练权重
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
                    f"[YOLODINO-4B] 已迁移 YOLO26 Neck/Head 预训练权重 {len(matched)}/{len(pre_sd)} 个张量"
                )
            except Exception as e:
                LOGGER.warning(f"[YOLODINO-4B] 加载预训练权重失败，使用随机初始化: {e}")

        return model

