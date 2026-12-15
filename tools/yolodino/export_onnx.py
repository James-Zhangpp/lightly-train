# -*- coding: utf-8 -*-
"""YOLODINO 工业级 ONNX 导出脚本（支持标准 NCHW 与上位机 NHWC 端到端契约）。

支持模式：
  - Mode 1 / 2 / 3（纯原生 YOLO26-Seg 单模型）
  - Mode 4A / 4B（双骨干门控融合 / DINOv3 金字塔单模型端到端）

输出契约 (--contract):
  1. nhwc_e2e (默认，兼容现有 C#/C++/Python 上位机):
     - 输入: input [B, H, W, 3] float32 (0~255 RGB)
     - 输出: labels [B, K] int64, masks [B, K, H, W] uint8 (0/1), scores [B, K] float32
  2. ultralytics_nchw:
     - 标准 Ultralytics NCHW ONNX 导出
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.utils.tal import dist2bbox, make_anchors

import core  # noqa: F401
import core.dino_pyramid_model  # noqa: F401
import core.dual_backbone_model  # noqa: F401
from core.config_loader import CONFIGS_DIR, resolve_project_path


class YOLO26NHWCE2EWrapper(nn.Module):
    """将 YOLO26 / 融合 SegmentationModel 封装为上位机 NHWC 端到端分割模型。"""

    def __init__(
        self,
        seg_model: nn.Module,
        imgsz: int = 512,
        top_k: int = 30,
        mask_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.model = copy.deepcopy(seg_model).float().eval()
        self.imgsz = int(imgsz)
        self.top_k = int(top_k)
        self.mask_threshold = float(mask_threshold)

        head = self.model.model[-1]
        head.export = True
        self.nc = int(head.nc)
        self.nm = int(head.nm)

        # 预计算锚点与步长，避免动态形状分支
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.imgsz, self.imgsz)
            preds, proto = self.model(dummy)
            if isinstance(preds, tuple):
                preds = preds[0]
            self.num_anchors = int(preds.shape[-1])

    def forward(self, x_nhwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. [B, H, W, 3] (0~255) -> [B, 3, H, W] (0~1)
        x = x_nhwc.permute(0, 3, 1, 2).contiguous() / 255.0

        # 2. 前向得到原始检测头输出与 32 维掩膜原型
        outputs, proto = self.model(x)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        # outputs: [B, 4 + nc + nm, N]
        cls_scores = outputs[:, 4 : 4 + self.nc, :]          # [B, nc, N]
        mask_coeffs = outputs[:, 4 + self.nc :, :]           # [B, nm, N]

        # 3. 取每个 anchor 的最高类别分与类别 ID，并筛选 Top-K 候选
        max_scores, class_ids = cls_scores.max(dim=1)        # [B, N]
        k = min(self.top_k, max_scores.shape[1])
        top_scores, top_idx = torch.topk(max_scores, k=k, dim=1)  # [B, K]
        top_labels = torch.gather(class_ids, dim=1, index=top_idx).to(torch.int64)  # [B, K]

        idx_coeff = top_idx.unsqueeze(1).expand(-1, self.nm, -1)  # [B, nm, K]
        top_coeffs = torch.gather(mask_coeffs, dim=2, index=idx_coeff).transpose(1, 2)  # [B, K, nm]

        # 4. 原型矩阵乘法解码掩膜 -> 双线性插值还原至输入尺寸 -> 二值化
        b, nm, hp, wp = proto.shape
        proto_flat = proto.view(b, nm, hp * wp)                   # [B, nm, hp*wp]
        masks_low = torch.bmm(top_coeffs, proto_flat).view(b, k, hp, wp)  # [B, K, hp, wp]
        masks_prob = torch.sigmoid(masks_low)
        masks_full = F.interpolate(
            masks_prob,
            size=(self.imgsz, self.imgsz),
            mode="bilinear",
            align_corners=False,
        )
        masks_bin = (masks_full > self.mask_threshold).to(torch.uint8)
        return top_labels, masks_bin, top_scores


def export_nhwc_e2e(
    weights_path: Path,
    out_onnx: Path,
    imgsz: int,
    opset: int,
    top_k: int,
    mask_threshold: float,
    classes: Dict[int, str],
) -> None:
    """导出 NHWC 端到端 ONNX、写出 export_meta.json 并做 ORT 冒烟验证。"""
    yolo = YOLO(str(weights_path))
    wrapper = YOLO26NHWCE2EWrapper(
        seg_model=yolo.model,
        imgsz=imgsz,
        top_k=top_k,
        mask_threshold=mask_threshold,
    ).cpu().eval()

    dummy = torch.randint(0, 256, (1, imgsz, imgsz, 3), dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        opset_version=opset,
        input_names=["input"],
        output_names=["labels", "masks", "scores"],
        dynamic_axes={
            "input": {0: "batch"},
            "labels": {0: "batch"},
            "masks": {0: "batch"},
            "scores": {0: "batch"},
        },
        do_constant_folding=True,
    )

    meta = {
        "contract": "nhwc_e2e",
        "source_weights": str(weights_path),
        "input_shape": [1, imgsz, imgsz, 3],
        "input_dtype": "float32",
        "input_range": [0.0, 255.0],
        "classes": {str(k): v for k, v in classes.items()},
        "top_k": top_k,
        "mask_threshold": mask_threshold,
    }
    meta_path = out_onnx.parent / "export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # ORT 冒烟校验
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    test_inp = np.random.randint(0, 255, size=(1, imgsz, imgsz, 3)).astype(np.float32)
    labels, masks, scores = sess.run(None, {"input": test_inp})
    assert labels.shape == (1, top_k), f"labels shape 异常: {labels.shape}"
    assert masks.shape == (1, top_k, imgsz, imgsz), f"masks shape 异常: {masks.shape}"
    assert scores.shape == (1, top_k), f"scores shape 异常: {scores.shape}"
    assert np.all(np.isfinite(scores)), "scores 存在非有限数值"

    print(f"[OK] NHWC E2E ONNX 导出并冒烟验证通过: {out_onnx}")
    print(f"[OK] 元数据已保存: {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLODINO 模型 ONNX 导出脚本")
    parser.add_argument("--mode", type=str, default="mode2_online_distill", help="out/yolodino 下的模式目录名")
    parser.add_argument("--weights", type=Path, default=None, help="直接指定权重 .pt 路径（覆盖 --mode）")
    parser.add_argument("--out", type=Path, default=None, help="自定义导出 ONNX 路径")
    parser.add_argument(
        "--contract",
        choices=["nhwc_e2e", "ultralytics_nchw"],
        default="nhwc_e2e",
        help="导出契约类型 (默认: nhwc_e2e 上位机直连格式)",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="输入分辨率边长 (默认读取 base.yaml)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX Opset 版本")
    parser.add_argument("--top-k", type=int, default=30, help="nhwc_e2e 保留最高分候选数")
    args = parser.parse_args()

    base_cfg = yaml.safe_load((CONFIGS_DIR / "base.yaml").read_text(encoding="utf-8"))
    exp_root = resolve_project_path(base_cfg["experiment_root"])
    ds_cfg = yaml.safe_load(resolve_project_path(base_cfg["dataset_yaml"]).read_text(encoding="utf-8"))
    classes = {int(k): str(v) for k, v in ds_cfg.get("names", {0: "FPC"}).items()}

    imgsz = int(args.imgsz or base_cfg["train"]["imgsz"])
    weights_path = args.weights.resolve() if args.weights else (exp_root / args.mode / "weights" / "best.pt")
    if not weights_path.is_file():
        raise FileNotFoundError(f"未找到待导出权重: {weights_path}")

    if args.contract == "ultralytics_nchw":
        yolo = YOLO(str(weights_path))
        exported = yolo.export(format="onnx", imgsz=imgsz, opset=args.opset, simplify=True)
        print(f"[OK] Ultralytics NCHW ONNX 导出完成: {exported}")
        return

    out_onnx = args.out.resolve() if args.out else (weights_path.parent / "yolodino_nhwc.onnx")
    export_nhwc_e2e(
        weights_path=weights_path,
        out_onnx=out_onnx,
        imgsz=imgsz,
        opset=args.opset,
        top_k=args.top_k,
        mask_threshold=float(base_cfg["export"]["mask_binarize_threshold"]),
        classes=classes,
    )


if __name__ == "__main__":
    main()

