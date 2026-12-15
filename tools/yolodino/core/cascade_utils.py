# -*- coding: utf-8 -*-
"""Mode 4C：粗细两级串联级联工具（ROI 局部放大数据集构建 + 串联推理器）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

import core  # noqa: F401
from ultralytics import YOLO

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def imread_unicode_bgr(path: Path) -> np.ndarray:
    """安全读取含中文路径图像为 BGR。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图像: {path}")
    return bgr


def imwrite_unicode_bgr(path: Path, bgr: np.ndarray) -> None:
    """安全保存含中文路径 BGR 图像。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, enc = cv2.imencode(ext, bgr)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    enc.tofile(str(path))


def compute_padded_square_roi(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.30,
    min_side: int = 32,
) -> Tuple[int, int, int, int]:
    """根据目标外接框计算外扩正方形 ROI 框 (rx1, ry1, rx2, ry2)，边界安全截断。"""
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    side = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
    side = max(side, float(min_side))
    side = min(side, float(min(img_w, img_h)))

    half = 0.5 * side
    rx1 = int(round(cx - half))
    ry1 = int(round(cy - half))
    rx2 = rx1 + int(round(side))
    ry2 = ry1 + int(round(side))

    if rx1 < 0:
        rx2 -= rx1
        rx1 = 0
    if ry1 < 0:
        ry2 -= ry1
        ry1 = 0
    if rx2 > img_w:
        shift = rx2 - img_w
        rx1 = max(0, rx1 - shift)
        rx2 = img_w
    if ry2 > img_h:
        shift = ry2 - img_h
        ry1 = max(0, ry1 - shift)
        ry2 = img_h

    return rx1, ry1, rx2, ry2


def _parse_yolo_polygons(lbl_path: Path, img_w: int, img_h: int) -> List[Tuple[int, np.ndarray]]:
    """读取 YOLO-seg 标签为 (cls_id, pixel_pts[N,2]) 列表。"""
    if not lbl_path.is_file():
        return []
    items: List[Tuple[int, np.ndarray]] = []
    for raw in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= float(img_w)
        pts[:, 1] *= float(img_h)
        items.append((cls_id, pts))
    return items


def build_roi_yolo_dataset(
    src_dataset_yaml: Path,
    roi_out_dir: Path,
    pad_ratio: float = 0.30,
    roi_size: int = 512,
    min_roi_box_px: int = 32,
) -> Path:
    """围绕原数据集每个实例裁剪局部高清正方形 ROI，用于 Stage 2 DINOv3-EoMT 局部超清分割训练。"""
    with open(src_dataset_yaml, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f) or {}

    src_root = Path(ds_cfg["path"])
    roi_out_dir = roi_out_dir.resolve()

    stats: Dict[str, int] = {"train": 0, "val": 0}
    for split, rel_key in (("train", "train"), ("val", "val")):
        src_img_dir = (src_root / ds_cfg[rel_key]).resolve()
        src_lbl_dir = (src_root / "labels" / Path(ds_cfg[rel_key]).name).resolve()
        out_img_dir = roi_out_dir / "images" / split
        out_lbl_dir = roi_out_dir / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        for img_path in img_files:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
            polys = _parse_yolo_polygons(src_lbl_dir / f"{img_path.stem}.txt", img_w, img_h)
            if not polys:
                continue

            bgr = imread_unicode_bgr(img_path)
            for inst_idx, (cls_id, pts) in enumerate(polys):
                x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                rx1, ry1, rx2, ry2 = compute_padded_square_roi(
                    x1, y1, x2, y2, img_w, img_h, pad_ratio=pad_ratio, min_side=min_roi_box_px
                )
                rw = max(rx2 - rx1, 1)
                rh = max(ry2 - ry1, 1)

                crop = bgr[ry1:ry2, rx1:rx2]
                resized = cv2.resize(crop, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)

                stem = f"{img_path.stem}__roi{inst_idx}"
                imwrite_unicode_bgr(out_img_dir / f"{stem}.png", resized)

                # 重映射主目标多边形坐标到局部 ROI 归一化空间 [0, 1]
                local_pts = pts.copy()
                local_pts[:, 0] = np.clip((local_pts[:, 0] - rx1) / float(rw), 0.0, 1.0)
                local_pts[:, 1] = np.clip((local_pts[:, 1] - ry1) / float(rh), 0.0, 1.0)
                flat = " ".join(f"{v:.6f}" for v in local_pts.reshape(-1))
                (out_lbl_dir / f"{stem}.txt").write_text(f"{cls_id} {flat}\n", encoding="utf-8")
                stats[split] += 1

    roi_yaml = roi_out_dir / "data.yaml"
    roi_yaml_data = {
        "path": roi_out_dir.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": ds_cfg.get("names", {0: "FPC"}),
    }
    roi_yaml.write_text(yaml.safe_dump(roi_yaml_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[YOLODINO-4C] ROI 局部高清数据集已生成: {roi_yaml} (train={stats['train']}, val={stats['val']})")
    return roi_yaml


class CascadeSegPredictor:
    """Mode 4C 两级串联级联推理器：Stage1 YOLO26 框定位 -> Stage2 EoMT 局部高清掩膜贴回原图。"""

    def __init__(
        self,
        stage1_weights: Path,
        stage2_pt: Path,
        roi_pad_ratio: float = 0.30,
        roi_size: int = 512,
        stage1_conf: float = 0.35,
        stage2_conf: float = 0.40,
        device: str = "0",
    ) -> None:
        self.stage1 = YOLO(str(stage1_weights))
        self.device = "cuda:0" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        self.stage2_ckpt = torch.load(str(stage2_pt), map_location=self.device, weights_only=False)
        self.roi_pad_ratio = roi_pad_ratio
        self.roi_size = roi_size
        self.stage1_conf = stage1_conf
        self.stage2_conf = stage2_conf

        # 直接使用 lightly_train 导出的 EoMT 模型做局部 ROI 推理
        import lightly_train
        self.stage2_predictor = lightly_train.load_model(str(stage2_pt))
        self.stage2_predictor.to(self.device).eval()

    @torch.no_grad()
    def predict_masks(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """对单张 BGR 原图执行级联分割，返回 [{'mask': bool[H,W], 'score': float, 'cls': int}]。"""
        img_h, img_w = img_bgr.shape[:2]
        res1 = self.stage1.predict(
            img_bgr, conf=self.stage1_conf, imgsz=max(img_h, img_w), verbose=False
        )[0]
        if res1.boxes is None or len(res1.boxes) == 0:
            return []

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        outputs: List[Dict[str, Any]] = []
        boxes_xyxy = res1.boxes.xyxy.cpu().numpy()
        boxes_conf = res1.boxes.conf.cpu().numpy()
        boxes_cls = res1.boxes.cls.cpu().numpy()

        for (x1, y1, x2, y2), det_score, det_cls in zip(boxes_xyxy, boxes_conf, boxes_cls):
            rx1, ry1, rx2, ry2 = compute_padded_square_roi(
                float(x1), float(y1), float(x2), float(y2),
                img_w, img_h, pad_ratio=self.roi_pad_ratio,
            )
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw <= 2 or rh <= 2:
                continue

            crop_rgb = cv2.cvtColor(img_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2RGB)
            crop_resized = cv2.resize(crop_rgb, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(crop_resized).to(self.device).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            tensor = (tensor - mean) / std

            pred2 = self.stage2_predictor.predict_step(tensor)
            labels2 = pred2["labels"][0].cpu().numpy()
            scores2 = pred2["scores"][0].cpu().numpy()
            masks2 = pred2["masks"][0].cpu().numpy()

            valid = np.where(scores2 >= self.stage2_conf)[0]
            if len(valid) == 0:
                continue
            best_i = valid[int(np.argmax(scores2[valid]))]
            local_mask = (masks2[best_i] > 0).astype(np.uint8)
            restored_roi = cv2.resize(local_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)

            full_mask = np.zeros((img_h, img_w), dtype=bool)
            full_mask[ry1:ry2, rx1:rx2] = restored_roi > 0
            outputs.append(
                {
                    "mask": full_mask,
                    "score": float(det_score * 0.5 + scores2[best_i] * 0.5),
                    "cls": int(det_cls),
                }
            )
        return outputs

