# -*- coding: utf-8 -*-
"""YOLODINO 全模式横向对比评测与掩膜边缘可视化脚本。

功能：
  1. 自动扫描 out/yolodino/ 下已完成训练的模式（Mode 1, 2, 3, 4A, 4B, 4C）；
  2. 在同一验证集 (L6_M10_yolo_square/images/val) 上采用完全统一的像素级口径测算：
     - Mask mAP@50:95, Mask mAP@50, Mask mAP@75
     - Mean IoU, Mean Dice
     - 单图平均推理耗时 (ms/img) 与 GPU 显存峰值 (MB)
  3. 输出 out/yolodino/comparison/comparison_report.md 与 comparison_report.json；
  4. 生成 GT vs 各模式并排掩膜边缘对比图 (visuals/)。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

import core  # noqa: F401
import core.dino_pyramid_model  # noqa: F401  确保自定义类反序列化可见
import core.dual_backbone_model  # noqa: F401
from core.cascade_utils import CascadeSegPredictor, imread_unicode_bgr, imwrite_unicode_bgr
from core.config_loader import CONFIGS_DIR, resolve_project_path

from ultralytics import YOLO

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

MODE_REGISTRY = [
    ("mode1_offline_distill", "Mode 1 (离线蒸馏+微调)", "yolo"),
    ("mode2_online_distill", "Mode 2 (在线联合蒸馏)", "yolo"),
    ("mode3_hybrid_distill", "Mode 3 (混合双阶段蒸馏)", "yolo"),
    ("mode4a_dual_backbone", "Mode 4A (双骨干门控融合)", "yolo"),
    ("mode4b_dino_yolo_head", "Mode 4B (DINO金字塔+YOLO头)", "yolo"),
    ("mode4c_cascade_roi", "Mode 4C (YOLO+EoMT级联)", "cascade"),
]


def load_gt_masks(val_img_dir: Path, val_lbl_dir: Path) -> List[Dict[str, Any]]:
    """加载验证集图像路径与像素级真值掩膜列表。"""
    records: List[Dict[str, Any]] = []
    for img_path in sorted(p for p in val_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
        with Image.open(img_path) as im:
            w, h = im.size
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        masks: List[np.ndarray] = []
        classes: List[int] = []
        if lbl_path.is_file():
            for raw in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 7:
                    continue
                cls_id = int(float(parts[0]))
                coords = [float(v) for v in parts[1:]]
                if len(coords) % 2 != 0:
                    coords = coords[:-1]
                pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= float(w)
                pts[:, 1] *= float(h)
                canvas = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(canvas, [pts.astype(np.int32)], 1)
                masks.append(canvas > 0)
                classes.append(cls_id)
        records.append(
            {"path": img_path, "width": w, "height": h, "gt_masks": masks, "gt_classes": classes}
        )
    return records


def compute_mask_iou_matrix(pred_masks: List[np.ndarray], gt_masks: List[np.ndarray]) -> np.ndarray:
    """计算 (N_pred, N_gt) 二值掩膜 IoU 矩阵。"""
    if not pred_masks or not gt_masks:
        return np.zeros((len(pred_masks), len(gt_masks)), dtype=np.float32)
    p_stack = np.stack([m.astype(bool) for m in pred_masks], axis=0)  # (P, H, W)
    g_stack = np.stack([m.astype(bool) for m in gt_masks], axis=0)    # (G, H, W)
    p_flat = p_stack.reshape(len(pred_masks), -1)
    g_flat = g_stack.reshape(len(gt_masks), -1)
    inter = (p_flat[:, None, :] & g_flat[None, :, :]).sum(axis=-1).astype(np.float32)
    union = (p_flat[:, None, :] | g_flat[None, :, :]).sum(axis=-1).astype(np.float32)
    return np.where(union > 0, inter / union, 0.0)


def compute_ap_at_iou(
    all_preds: List[List[Dict[str, Any]]],
    all_gts: List[List[np.ndarray]],
    iou_thr: float,
) -> float:
    """按 COCO 101-point 插值计算单类别在指定 IoU 阈值下的 Mask AP。"""
    flat_preds: List[Tuple[int, float, np.ndarray]] = []
    total_gt = sum(len(g) for g in all_gts)
    if total_gt == 0:
        return 0.0

    for img_idx, preds in enumerate(all_preds):
        for p in preds:
            flat_preds.append((img_idx, float(p["score"]), p["mask"]))

    if not flat_preds:
        return 0.0
    flat_preds.sort(key=lambda x: x[1], reverse=True)

    matched = [np.zeros(len(g), dtype=bool) for g in all_gts]
    tp = np.zeros(len(flat_preds), dtype=np.float32)
    fp = np.zeros(len(flat_preds), dtype=np.float32)

    for idx, (img_idx, _score, p_mask) in enumerate(flat_preds):
        gts = all_gts[img_idx]
        if not gts:
            fp[idx] = 1.0
            continue
        ious = compute_mask_iou_matrix([p_mask], gts)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thr and not matched[img_idx][best_gt]:
            tp[idx] = 1.0
            matched[img_idx][best_gt] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # 101-point COCO interpolation
    recall_levels = np.linspace(0.0, 1.0, 101)
    ap_vals = [
        float(np.max(precisions[recalls >= r])) if np.any(recalls >= r) else 0.0
        for r in recall_levels
    ]
    return float(np.mean(ap_vals))


def evaluate_predictions(
    all_preds: List[List[Dict[str, Any]]],
    gt_records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """计算 Mask mAP@50, mAP@75, mAP@50:95, Mean IoU, Mean Dice。"""
    all_gts = [r["gt_masks"] for r in gt_records]
    iou_thresholds = [0.50 + 0.05 * i for i in range(10)]
    aps = [compute_ap_at_iou(all_preds, all_gts, thr) for thr in iou_thresholds]

    best_ious: List[float] = []
    best_dices: List[float] = []
    for preds, gts in zip(all_preds, all_gts):
        if not gts:
            continue
        p_masks = [p["mask"] for p in preds]
        if not p_masks:
            best_ious.extend([0.0] * len(gts))
            best_dices.extend([0.0] * len(gts))
            continue
        iou_mat = compute_mask_iou_matrix(p_masks, gts)
        for gi in range(len(gts)):
            max_iou = float(np.max(iou_mat[:, gi]))
            best_ious.append(max_iou)
            # Dice = 2*IoU / (1 + IoU)
            best_dices.append((2.0 * max_iou / (1.0 + max_iou)) if max_iou > 0 else 0.0)

    return {
        "map50": round(aps[0], 4),
        "map75": round(aps[5], 4),
        "map50_95": round(float(np.mean(aps)), 4),
        "mean_iou": round(float(np.mean(best_ious)) if best_ious else 0.0, 4),
        "mean_dice": round(float(np.mean(best_dices)) if best_dices else 0.0, 4),
    }


def run_yolo_model_eval(
    weights_path: Path,
    gt_records: List[Dict[str, Any]],
    imgsz: int,
    conf_thr: float,
    device: str,
) -> Tuple[List[List[Dict[str, Any]]], float, float]:
    """运行 YOLO / 融合模型推理并返回预测掩膜、平均耗时(ms)、显存峰值(MB)。"""
    model = YOLO(str(weights_path))
    use_cuda = device != "cpu" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    # 预热 3 张
    for rec in gt_records[: min(3, len(gt_records))]:
        bgr = imread_unicode_bgr(rec["path"])
        model.predict(bgr, imgsz=imgsz, conf=conf_thr, retina_masks=True, device=device, verbose=False)

    all_preds: List[List[Dict[str, Any]]] = []
    times_ms: List[float] = []
    for rec in gt_records:
        bgr = imread_unicode_bgr(rec["path"])
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(bgr, imgsz=imgsz, conf=conf_thr, retina_masks=True, device=device, verbose=False)[0]
        if use_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        preds: List[Dict[str, Any]] = []
        if res.masks is not None and res.boxes is not None:
            masks_np = res.masks.data.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for m, sc, cl in zip(masks_np, confs, clss):
                if m.shape != (rec["height"], rec["width"]):
                    m = cv2.resize(m.astype(np.float32), (rec["width"], rec["height"]), interpolation=cv2.INTER_LINEAR)
                preds.append({"mask": m > 0.5, "score": float(sc), "cls": int(cl)})
        all_preds.append(preds)

    max_mem_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if use_cuda else 0.0
    return all_preds, round(float(np.mean(times_ms)), 2), round(max_mem_mb, 1)


def run_cascade_eval(
    mode_dir: Path,
    gt_records: List[Dict[str, Any]],
    device: str,
) -> Tuple[List[List[Dict[str, Any]]], float, float]:
    """运行 Mode 4C 级联推理评测。"""
    cfg_path = mode_dir / "resolved_config.yaml"
    cas_cfg = {}
    if cfg_path.is_file():
        cas_cfg = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("cascade", {})

    stage1_w = mode_dir / "stage1_locator" / "weights" / "best.pt"
    stage2_w = mode_dir / "stage2_eomt" / "exported_models" / "exported_best.pt"
    predictor = CascadeSegPredictor(
        stage1_weights=stage1_w,
        stage2_pt=stage2_w,
        roi_pad_ratio=float(cas_cfg.get("roi_pad_ratio", 0.30)),
        roi_size=int(cas_cfg.get("roi_size", 512)),
        stage1_conf=float(cas_cfg.get("stage1_conf", 0.35)),
        device=device,
    )

    use_cuda = device != "cpu" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    for rec in gt_records[: min(2, len(gt_records))]:
        predictor.predict_masks(imread_unicode_bgr(rec["path"]))

    all_preds: List[List[Dict[str, Any]]] = []
    times_ms: List[float] = []
    for rec in gt_records:
        bgr = imread_unicode_bgr(rec["path"])
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = predictor.predict_masks(bgr)
        if use_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        all_preds.append(preds)

    max_mem_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if use_cuda else 0.0
    return all_preds, round(float(np.mean(times_ms)), 2), round(max_mem_mb, 1)


def _draw_mask_panel(bgr: np.ndarray, masks: List[np.ndarray], title: str) -> np.ndarray:
    canvas = bgr.copy()
    overlay = bgr.copy()
    color = (0, 255, 128)
    for m in masks:
        overlay[m] = color
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (0, 220, 255), 2)
    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
    header = np.zeros((34, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def save_comparison_visuals(
    gt_records: List[Dict[str, Any]],
    mode_preds: Dict[str, List[List[Dict[str, Any]]]],
    vis_dir: Path,
    max_samples: int = 12,
) -> None:
    """保存 GT 与各已训练模式的并排掩膜对比图。"""
    vis_dir.mkdir(parents=True, exist_ok=True)
    for idx, rec in enumerate(gt_records[:max_samples]):
        bgr = imread_unicode_bgr(rec["path"])
        panels = [_draw_mask_panel(bgr, rec["gt_masks"], f"GT ({len(rec['gt_masks'])})")]
        for mode_name, preds_list in mode_preds.items():
            masks = [p["mask"] for p in preds_list[idx]]
            panels.append(_draw_mask_panel(bgr, masks, f"{mode_name} ({len(masks)})"))
        sep = np.full((panels[0].shape[0], 4, 3), 60, dtype=np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.hstack([row, sep, p])
        imwrite_unicode_bgr(vis_dir / f"{idx + 1:02d}_{rec['path'].stem}_cmp.png", row)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLODINO 6 种架构横向对比评测脚本")
    parser.add_argument("--base-config", type=Path, default=CONFIGS_DIR / "base.yaml", help="基础 YAML 路径")
    parser.add_argument("--modes", nargs="*", default=None, help="指定评测的模式目录名（默认自动发现全部已训模式）")
    parser.add_argument("--device", type=str, default=None, help="推理设备号，如 '0' 或 'cpu'")
    args = parser.parse_args()

    base_cfg = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    exp_root = resolve_project_path(base_cfg["experiment_root"])
    ds_yaml = resolve_project_path(base_cfg["dataset_yaml"])
    ds_cfg = yaml.safe_load(ds_yaml.read_text(encoding="utf-8"))
    ds_root = resolve_project_path(ds_cfg["path"])

    val_img_dir = ds_root / ds_cfg["val"]
    val_lbl_dir = ds_root / "labels" / Path(ds_cfg["val"]).name
    gt_records = load_gt_masks(val_img_dir, val_lbl_dir)
    if not gt_records:
        raise RuntimeError(f"验证集未找到图像: {val_img_dir}")

    imgsz = int(base_cfg["train"]["imgsz"])
    conf_thr = float(base_cfg["eval"]["conf_threshold"])
    device = str(args.device or base_cfg["device"])

    results: List[Dict[str, Any]] = []
    mode_preds: Dict[str, List[List[Dict[str, Any]]]] = {}

    for mode_key, label, runner_type in MODE_REGISTRY:
        if args.modes and mode_key not in args.modes:
            continue
        mode_dir = exp_root / mode_key
        if runner_type == "yolo":
            w_path = mode_dir / "weights" / "best.pt"
            if not w_path.is_file():
                continue
            print(f">>> 正在评测 {label} ({w_path}) ...")
            preds, avg_ms, mem_mb = run_yolo_model_eval(w_path, gt_records, imgsz, conf_thr, device)
        else:
            s1 = mode_dir / "stage1_locator" / "weights" / "best.pt"
            s2 = mode_dir / "stage2_eomt" / "exported_models" / "exported_best.pt"
            if not s1.is_file() or not s2.is_file():
                continue
            print(f">>> 正在评测 {label} ...")
            preds, avg_ms, mem_mb = run_cascade_eval(mode_dir, gt_records, device)

        metrics = evaluate_predictions(preds, gt_records)
        mode_preds[mode_key] = preds
        results.append(
            {
                "mode": mode_key,
                "label": label,
                **metrics,
                "latency_ms": avg_ms,
                "max_mem_mb": mem_mb,
            }
        )

    if not results:
        print("[提示] 暂未在 out/yolodino/ 下发现已完成训练的模型权重，请先运行任意 train_mode*.py。")
        return

    results.sort(key=lambda r: (r["map50_95"], r["mean_dice"]), reverse=True)
    cmp_dir = exp_root / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_visuals(
        gt_records, mode_preds, cmp_dir / "visuals", max_samples=int(base_cfg["eval"].get("max_vis_samples", 12))
    )

    md_lines = [
        "# YOLODINO 横向对比评测报告",
        "",
        f"- **验证集**: `{ds_root}` ({len(gt_records)} 张)",
        f"- **评测尺寸 / 置信度**: `{imgsz}x{imgsz}`, `conf >= {conf_thr}`",
        "",
        "| 排名 | 架构模式 | Mask mAP@50:95 | Mask mAP@50 | Mask mAP@75 | Mean IoU | Mean Dice | 耗时 (ms/图) | 显存峰值 (MB) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, 1):
        md_lines.append(
            f"| {rank} | {r['label']} | **{r['map50_95']:.4f}** | {r['map50']:.4f} | "
            f"{r['map75']:.4f} | {r['mean_iou']:.4f} | {r['mean_dice']:.4f} | {r['latency_ms']:.2f} | {r['max_mem_mb']:.1f} |"
        )

    md_path = cmp_dir / "comparison_report.md"
    json_path = cmp_dir / "comparison_report.json"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    print(f"\n[OK] 评测报告已保存至: {md_path}")
    print(f"[OK] 并排对比图已保存至: {cmp_dir / 'visuals'}")


if __name__ == "__main__":
    main()

