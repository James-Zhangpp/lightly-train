# -*- coding: utf-8 -*-
"""语义分割 Mask 转实例分割数据集脚本 (Mask to Instance Segmentation Converter)。

输入布局：
  <src-dir>/
    img_dir/{train,val,...}/   # 原图
    ann_dir/{train,val,...}/   # 语义分割 Mask（0=背景，1,2,...=前景类别；兼容 0/255 二值图）

输出格式（通过 --format 控制）：
  - yolo : images/{train,val,test}, labels/{train,val,test}, data.yaml（默认，直接对接 train_eomt_yolo.py / train_ltdetrv2_yolo.py）
  - coco : {train,valid,test}/_annotations.coco.json + 图像
  - both : 同时导出 YOLO（<out-dir>/yolo_format）与 COCO（<out-dir>/coco_format）

功能特性：
  1. 多类别支持：按 Mask 像素 ID 提取连通域实例，支持 --classes "1:OK,2:NG" 及 0/255 自动映射；
  2. 灵活划分：支持 --split 7:2:1 重新随机划分，或 --split keep 保留原始 img_dir/{train,val} 划分；
  3. 路径与重名安全：全链路兼容 Windows 中文路径，使用相对子路径防止 train/val 下同名文件覆盖；
  4. 重跑隔离：自动清理目标输出目录中的旧 split 残留；
  5. 质检可视化：支持 --num-vis 抽检左右对比图（传 0 可完全关闭）。
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

# 保证 Windows 命令行控制台输出 utf-8 编码兼容
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Any, desc: str = "", **kwargs: Any) -> Any:
        return iterable


TOOLS_DIR = next(
    (p for p in Path(__file__).resolve().parents if p.name == "tools"),
    Path(__file__).resolve().parents[1],
)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

PALETTE_BGR = [
    (0, 255, 128),   # 荧光绿
    (0, 165, 255),   # 亮橙
    (255, 144, 30),  # 鲜蓝
    (0, 235, 255),   # 明黄
    (255, 0, 255),   # 洋红
    (180, 105, 255), # 亮粉
]


def imread_unicode(file_path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """安全读取包含中文字符路径的图像。"""
    try:
        data = np.fromfile(str(file_path), dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(file_path: Path, img: np.ndarray) -> bool:
    """安全保存包含中文字符路径的图像。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        return False
    encoded.tofile(str(file_path))
    return True


def parse_classes_arg(raw: Optional[str]) -> Dict[int, str]:
    """解析类别映射参数，如 '1:OK,2:NG'；未指定时默认 {1: 'FPC'}。"""
    if not raw or not raw.strip():
        return {1: "FPC"}
    result: Dict[int, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"类别映射格式错误: '{item}'，期望格式如 '1:OK,2:NG'")
        k_str, v_str = item.split(":", 1)
        cid = int(k_str.strip())
        if cid <= 0:
            raise ValueError(f"前景类别像素 ID 必须大于 0（0 为背景），当前为: {cid}")
        result[cid] = v_str.strip()
    if not result:
        raise ValueError("类别映射不能为空")
    return result


def parse_split_ratios(split_arg: str) -> Optional[Tuple[float, float, float]]:
    """解析划分比例；若为 'keep' 则返回 None 表示保留原目录划分。"""
    if split_arg.strip().lower() == "keep":
        return None
    normalized = split_arg.replace("/", ":").replace(",", ":").replace(" ", ":")
    parts = [float(x.strip()) for x in normalized.split(":") if x.strip()]
    if len(parts) == 2:
        parts.append(0.0)
    if len(parts) != 3:
        raise ValueError(f"划分比例参数格式错误: '{split_arg}'，期望 '7:2:1'、'8:2' 或 'keep'")
    total = sum(parts)
    if total <= 0:
        raise ValueError("划分比例之和必须大于 0")
    return (parts[0] / total, parts[1] / total, parts[2] / total)


def normalize_mask_matrix(mask: np.ndarray, class_ids: set[int]) -> np.ndarray:
    """将 Mask 统一为单通道 uint8，若仅含 0/255 二值图且 255 不在类别中则映射为最小前景 ID。"""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if 255 not in class_ids and np.any(mask == 255):
        unique_vals = set(int(v) for v in np.unique(mask))
        if unique_vals <= {0, 255}:
            target_id = min(class_ids)
            out = np.zeros_like(mask, dtype=np.uint8)
            out[mask == 255] = target_id
            return out
    return mask.astype(np.uint8, copy=False)


def simplify_contour(cnt: np.ndarray, *, epsilon_ratio: float = 0.002) -> np.ndarray:
    """对轮廓进行微量多边形逼近，保留精细边界并去除冗余共线点。"""
    peri = cv2.arcLength(cnt, True)
    eps = max(epsilon_ratio * peri, 1.0)
    return cv2.approxPolyDP(cnt, eps, True)


def extract_instances_from_mask(
    mask: np.ndarray,
    class_map: Dict[int, str],
    min_area: int = 16,
) -> List[Dict[str, Any]]:
    """按前景类别像素值分别提取连通域实例的多边形与边界框。"""
    norm_mask = normalize_mask_matrix(mask, set(class_map.keys()))
    instances: List[Dict[str, Any]] = []

    for cid in sorted(class_map.keys()):
        binary = (norm_mask == cid).astype(np.uint8)
        if binary.sum() == 0:
            continue

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            comp_mask = (labels == label_id).astype(np.uint8)
            contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            cnt = max(contours, key=cv2.contourArea)
            cnt = simplify_contour(cnt)
            if cnt.shape[0] < 3:
                continue

            pts = cnt.squeeze(1)
            if pts.ndim != 2 or len(pts) < 3:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            poly = pts.flatten().astype(float).tolist()
            if len(poly) < 6:
                continue

            c_area = float(cv2.contourArea(cnt))
            if c_area < 1.0:
                c_area = float(area)

            instances.append(
                {
                    "category_id": cid,
                    "class_name": class_map[cid],
                    "pts": pts.astype(float).tolist(),
                    "segmentation": [poly],
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": c_area,
                }
            )

    return instances


def collect_dataset_pairs(src_dir: Path) -> List[Tuple[str, str, Path, Path]]:
    """扫描 img_dir 与 ann_dir 并严格配对，使用相对路径防止不同子目录下同名文件覆盖。

    返回列表元素: (origin_split, safe_stem, img_path, mask_path)
    """
    img_dir = src_dir / "img_dir"
    ann_dir = src_dir / "ann_dir"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"源数据集中找不到 img_dir 或 ann_dir: {src_dir}")

    img_files: Dict[str, Path] = {}
    for p in img_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            rel_key = p.relative_to(img_dir).with_suffix("").as_posix()
            img_files[rel_key] = p

    ann_files: Dict[str, Path] = {}
    for p in ann_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            rel_key = p.relative_to(ann_dir).with_suffix("").as_posix()
            ann_files[rel_key] = p

    matched_keys = sorted(set(img_files.keys()) & set(ann_files.keys()))
    missing_ann = set(img_files.keys()) - set(ann_files.keys())
    missing_img = set(ann_files.keys()) - set(img_files.keys())

    if missing_ann:
        print(f"[WARN] 发现 {len(missing_ann)} 张图像缺少对应 Mask，将被忽略！")
    if missing_img:
        print(f"[WARN] 发现 {len(missing_img)} 个 Mask 缺少对应原图，将被忽略！")

    # 检测是否存在跨子目录同名 stem，若冲突则自动附加父目录前缀
    stem_counts: Dict[str, int] = defaultdict(int)
    for k in matched_keys:
        stem_counts[Path(k).name] += 1

    pairs: List[Tuple[str, str, Path, Path]] = []
    for k in matched_keys:
        rel_path = Path(k)
        origin_split = rel_path.parts[0] if len(rel_path.parts) > 1 else "train"
        if origin_split == "valid":
            origin_split = "val"
        if stem_counts[rel_path.name] > 1:
            safe_stem = "__".join(rel_path.parts)
        else:
            safe_stem = rel_path.name
        pairs.append((origin_split, safe_stem, img_files[k], ann_files[k]))
    return pairs


def split_dataset(
    pairs: List[Tuple[str, str, Path, Path]],
    ratios: Optional[Tuple[float, float, float]],
    seed: int = 42,
) -> Dict[str, List[Tuple[str, Path, Path]]]:
    """按比例随机划分或保留原始目录划分，统一返回 train / val / test。"""
    if ratios is None:
        splits: Dict[str, List[Tuple[str, Path, Path]]] = {"train": [], "val": [], "test": []}
        for origin_split, safe_stem, img_p, mask_p in pairs:
            target = origin_split if origin_split in splits else "train"
            splits[target].append((safe_stem, img_p, mask_p))
        return splits

    train_r, val_r, _ = ratios
    total = len(pairs)
    indices = list(range(total))
    random.Random(seed).shuffle(indices)

    num_train = int(round(total * train_r))
    num_val = int(round(total * val_r))
    if num_train + num_val > total:
        num_val = max(0, total - num_train)

    return {
        "train": [(pairs[i][1], pairs[i][2], pairs[i][3]) for i in indices[:num_train]],
        "val": [(pairs[i][1], pairs[i][2], pairs[i][3]) for i in indices[num_train : num_train + num_val]],
        "test": [(pairs[i][1], pairs[i][2], pairs[i][3]) for i in indices[num_train + num_val :]],
    }


def _export_yolo_split(
    split_name: str,
    split_pairs: List[Tuple[str, Path, Path]],
    yolo_root: Path,
    class_map: Dict[int, str],
    yolo_id_map: Dict[int, int],
    extracted_cache: Dict[Path, Tuple[int, int, List[Dict[str, Any]]]],
) -> Dict[str, Any]:
    """导出单个 split 的 YOLO-seg 格式（images/<split> + labels/<split>）。"""
    img_out_dir = yolo_root / "images" / split_name
    lbl_out_dir = yolo_root / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    inst_count = 0
    empty_count = 0
    for safe_stem, img_path, mask_path in tqdm(split_pairs, desc=f"YOLO [{split_name}]"):
        w, h, instances = extracted_cache[img_path]
        shutil.copy2(img_path, img_out_dir / f"{safe_stem}{img_path.suffix}")

        lines: List[str] = []
        for inst in instances:
            yolo_cls = yolo_id_map[inst["category_id"]]
            coords = []
            for px, py in inst["pts"]:
                coords.append(f"{px / w:.6f}")
                coords.append(f"{py / h:.6f}")
            lines.append(f"{yolo_cls} " + " ".join(coords))

        lbl_path = lbl_out_dir / f"{safe_stem}.txt"
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if not instances:
            empty_count += 1
        else:
            inst_count += len(instances)

    return {
        "image_count": len(split_pairs),
        "instance_count": inst_count,
        "empty_image_count": empty_count,
    }


def _export_coco_split(
    split_name: str,
    split_pairs: List[Tuple[str, Path, Path]],
    coco_root: Path,
    class_map: Dict[int, str],
    extracted_cache: Dict[Path, Tuple[int, int, List[Dict[str, Any]]]],
    start_ann_id: int,
) -> Tuple[Dict[str, Any], int]:
    """导出单个 split 的 COCO 实例分割格式。"""
    coco_split_name = "valid" if split_name == "val" else split_name
    split_dir = coco_root / coco_split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": cid, "name": cname, "supercategory": "none"}
        for cid, cname in sorted(class_map.items())
    ]
    coco_data: Dict[str, Any] = {
        "info": {
            "description": f"Mask to Instance Segmentation Dataset ({coco_split_name})",
            "version": "1.0",
            "year": datetime.datetime.now().year,
            "contributor": "Lightly-Train",
            "date_created": datetime.date.today().isoformat(),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": categories,
    }

    ann_id = start_ann_id
    inst_count = 0
    empty_count = 0

    for image_id, (safe_stem, img_path, _) in enumerate(
        tqdm(split_pairs, desc=f"COCO [{coco_split_name}]"), start=1
    ):
        w, h, instances = extracted_cache[img_path]
        out_name = f"{safe_stem}{img_path.suffix}"
        shutil.copy2(img_path, split_dir / out_name)

        coco_data["images"].append(
            {"id": image_id, "file_name": out_name, "width": w, "height": h}
        )

        if not instances:
            empty_count += 1
        else:
            for inst in instances:
                coco_data["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": inst["category_id"],
                        "segmentation": inst["segmentation"],
                        "area": inst["area"],
                        "bbox": inst["bbox"],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
                inst_count += 1

    json_path = split_dir / "_annotations.coco.json"
    json_path.write_text(json.dumps(coco_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "image_count": len(split_pairs),
        "instance_count": inst_count,
        "empty_image_count": empty_count,
        "json_path": str(json_path),
    }, ann_id


def generate_visualizations(
    splits: Dict[str, List[Tuple[str, Path, Path]]],
    extracted_cache: Dict[Path, Tuple[int, int, List[Dict[str, Any]]]],
    class_map: Dict[int, str],
    out_dir: Path,
    num_samples: int = 30,
    seed: int = 42,
) -> Optional[Path]:
    """随机抽取样本生成左右对比质检图；num_samples <= 0 时跳过。"""
    if num_samples <= 0:
        return None

    vis_dir = out_dir / "visualizations"
    if vis_dir.exists():
        shutil.rmtree(vis_dir, ignore_errors=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Tuple[str, Path, List[Dict[str, Any]]]] = []
    for split_name, split_pairs in splits.items():
        for safe_stem, img_path, _ in split_pairs:
            _, _, instances = extracted_cache[img_path]
            all_records.append((safe_stem, img_path, instances))

    if not all_records:
        return vis_dir

    rnd = random.Random(seed)
    with_inst = [r for r in all_records if len(r[2]) > 0]
    without_inst = [r for r in all_records if len(r[2]) == 0]
    rnd.shuffle(with_inst)
    rnd.shuffle(without_inst)

    num_neg = min(len(without_inst), max(0, min(4, num_samples // 6)))
    num_pos = min(len(with_inst), num_samples - num_neg)
    selected = with_inst[:num_pos] + without_inst[:num_samples - num_pos]
    rnd.shuffle(selected)
    selected = selected[:num_samples]

    cid_list = sorted(class_map.keys())
    for idx, (safe_stem, img_path, instances) in enumerate(
        tqdm(selected, desc="Generating Visualizations"), start=1
    ):
        raw_bgr = imread_unicode(img_path, cv2.IMREAD_COLOR)
        if raw_bgr is None:
            continue

        h, w = raw_bgr.shape[:2]
        vis_overlay = raw_bgr.copy()
        mask_overlay = np.zeros_like(raw_bgr, dtype=np.uint8)

        for inst in instances:
            cid = inst["category_id"]
            color = PALETTE_BGR[cid_list.index(cid) % len(PALETTE_BGR)]
            pts = np.array(inst["pts"], dtype=np.int32)
            cv2.fillPoly(mask_overlay, [pts], color)
            cv2.polylines(vis_overlay, [pts], True, color, 2)

            bx, by, bw, bh = [int(v) for v in inst["bbox"]]
            cv2.rectangle(vis_overlay, (bx, by), (bx + bw, by + bh), color, 2)
            label_text = f"{inst['class_name']} ({int(inst['area'])})"
            (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y = max(by, th + 4)
            cv2.rectangle(vis_overlay, (bx, label_y - th - 4), (bx + tw + 4, label_y + baseline), (0, 0, 0), -1)
            cv2.putText(vis_overlay, label_text, (bx + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        mask_bool = np.any(mask_overlay > 0, axis=-1)
        vis_overlay[mask_bool] = cv2.addWeighted(vis_overlay, 0.65, mask_overlay, 0.35, 0)[mask_bool]

        header_h = 36
        banner_left = np.zeros((header_h, w, 3), dtype=np.uint8)
        banner_right = np.zeros((header_h, w, 3), dtype=np.uint8)
        cv2.putText(banner_left, f"[ORIGINAL] {safe_stem}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        status_text = f"[InSeg] {len(instances)} instance(s)" if instances else "[InSeg] Background (0)"
        cv2.putText(banner_right, status_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128) if instances else (180, 180, 180), 1, cv2.LINE_AA)

        combined = np.hstack([
            np.vstack([banner_left, raw_bgr]),
            np.full((h + header_h, 4, 3), 60, dtype=np.uint8),
            np.vstack([banner_right, vis_overlay]),
        ])
        imwrite_unicode(vis_dir / f"{idx:03d}_{safe_stem}_vis.png", combined)

    print(f"[OK] 已生成 {len(selected)} 张抽检对比可视化图片至: {vis_dir}")
    return vis_dir


def _clean_previous_outputs(out_dir: Path) -> None:
    """清理旧输出残留目录，避免多次转换混合数据。"""
    for sub in ("images", "labels", "annotations", "train", "valid", "val", "test", "yolo_format", "coco_format"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    for fname in ("data.yaml",):
        f = out_dir / fname
        if f.is_file():
            f.unlink()


def convert_and_export(
    *,
    src_dir: Path,
    out_dir: Path,
    export_format: str,
    class_map: Dict[int, str],
    ratios: Optional[Tuple[float, float, float]],
    min_area: int,
    seed: int,
    num_vis: int,
) -> Dict[str, Any]:
    """执行语义分割 Mask 到实例分割数据集的转换与导出。"""
    src_dir = src_dir.resolve()
    out_dir = out_dir.resolve()

    print("=" * 72)
    print(f"【语义 Mask -> 实例分割转换 | 格式={export_format}】")
    print(f"  - 源目录: {src_dir}")
    print(f"  - 输出目录: {out_dir}")
    print(f"  - 前景类别映射: {class_map} | 最小连通域面积: {min_area} px")
    print(f"  - 划分策略: {'保留原 train/val 目录' if ratios is None else f'{ratios[0]:.2f}:{ratios[1]:.2f}:{ratios[2]:.2f} (seed={seed})'}")
    print("=" * 72)

    pairs = collect_dataset_pairs(src_dir)
    if not pairs:
        raise ValueError(f"未在 {src_dir} 中找到有效配对的原图与 Mask！")
    print(f"[OK] 扫描并配对成功: {len(pairs)} 组")

    splits = split_dataset(pairs, ratios=ratios, seed=seed)
    active_splits = {k: v for k, v in splits.items() if len(v) > 0}
    for sname, spairs in active_splits.items():
        print(f"  - {sname}: {len(spairs)} 张")

    # 预先提取所有图像尺寸与连通域实例（both 模式下避免重复计算）
    extracted_cache: Dict[Path, Tuple[int, int, List[Dict[str, Any]]]] = {}
    for _, _, img_path, mask_path in tqdm(pairs, desc="Extracting Mask Instances"):
        with Image.open(img_path) as im:
            w, h = im.size
        mask_mat = imread_unicode(mask_path, cv2.IMREAD_UNCHANGED)
        if mask_mat is None:
            print(f"[WARN] 读取 Mask 失败: {mask_path}，按空标注处理")
            instances: List[Dict[str, Any]] = []
        else:
            instances = extract_instances_from_mask(mask_mat, class_map=class_map, min_area=min_area)
        extracted_cache[img_path] = (int(w), int(h), instances)

    out_dir.mkdir(parents=True, exist_ok=True)
    _clean_previous_outputs(out_dir)

    summary: Dict[str, Any] = {}

    if export_format in ("yolo", "both"):
        yolo_root = out_dir if export_format == "yolo" else (out_dir / "yolo_format")
        sorted_cids = sorted(class_map.keys())
        yolo_id_map = {cid: idx for idx, cid in enumerate(sorted_cids)}
        yolo_names = {idx: class_map[cid] for idx, cid in enumerate(sorted_cids)}

        yolo_stats: Dict[str, Any] = {}
        for split_name, split_pairs in active_splits.items():
            yolo_stats[split_name] = _export_yolo_split(
                split_name, split_pairs, yolo_root, class_map, yolo_id_map, extracted_cache
            )

        yaml_payload: Dict[str, Any] = {
            "path": yolo_root.as_posix(),
            "train": "images/train",
            "val": "images/val" if "val" in active_splits else "images/train",
            "names": yolo_names,
        }
        if "test" in active_splits:
            yaml_payload["test"] = "images/test"

        data_yaml = yolo_root / "data.yaml"
        data_yaml.write_text(yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
        summary["yolo"] = {"root": str(yolo_root), "data_yaml": str(data_yaml), "splits": yolo_stats}

    if export_format in ("coco", "both"):
        coco_root = out_dir if export_format == "coco" else (out_dir / "coco_format")
        coco_stats: Dict[str, Any] = {}
        ann_id = 1
        for split_name, split_pairs in active_splits.items():
            st, ann_id = _export_coco_split(
                split_name, split_pairs, coco_root, class_map, extracted_cache, ann_id
            )
            coco_stats[split_name] = st
        summary["coco"] = {"root": str(coco_root), "splits": coco_stats}

    vis_dir = generate_visualizations(
        splits=active_splits,
        extracted_cache=extracted_cache,
        class_map=class_map,
        out_dir=out_dir,
        num_samples=num_vis,
        seed=seed,
    )
    if vis_dir is not None:
        summary["vis_dir"] = str(vis_dir)

    return summary


def parse_args() -> argparse.Namespace:
    default_datasets_dir = TOOLS_DIR / "datasets"
    parser = argparse.ArgumentParser(description="语义分割 Mask 转实例分割数据集 (支持 YOLO / COCO / Both)")
    parser.add_argument("--src-dir", type=Path, default=default_datasets_dir / "FPC_QK_140", help="源数据集目录（含 img_dir 与 ann_dir）")
    parser.add_argument("--out-dir", type=Path, default=default_datasets_dir / "FPC_QK_140_InSeg", help="输出数据集目录")
    parser.add_argument("--format", choices=["yolo", "coco", "both"], default="yolo", help="输出格式 (默认: yolo)")
    parser.add_argument("--classes", type=str, default=None, help="前景像素类别映射，如 '1:OK,2:NG'（默认: '1:FPC'）")
    parser.add_argument("--split", type=str, default="7:2:1", help="划分比例如 '7:2:1'，或 'keep' 保留原划分 (默认: 7:2:1)")
    parser.add_argument("--min-area", type=int, default=16, help="最小连通域面积阈值 (默认: 16)")
    parser.add_argument("--seed", type=int, default=42, help="随机划分种子 (默认: 42)")
    parser.add_argument("--num-vis", type=int, default=30, help="抽检可视化数量，<=0 则不生成 (默认: 30)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_map = parse_classes_arg(args.classes)
    ratios = parse_split_ratios(args.split)

    summary = convert_and_export(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        export_format=args.format,
        class_map=class_map,
        ratios=ratios,
        min_area=args.min_area,
        seed=args.seed,
        num_vis=args.num_vis,
    )

    print("\n" + "=" * 72)
    print("[SUCCESS] 转换完成！汇总如下：")
    if "yolo" in summary:
        print(f"  [YOLO] data.yaml: {summary['yolo']['data_yaml']}")
        for s, st in summary["yolo"]["splits"].items():
            print(f"    - {s}: 图像 {st['image_count']} 张, 实例 {st['instance_count']} 个, 背景图 {st['empty_image_count']} 张")
    if "coco" in summary:
        print(f"  [COCO] 根目录: {summary['coco']['root']}")
        for s, st in summary["coco"]["splits"].items():
            print(f"    - {s}: 图像 {st['image_count']} 张, 实例 {st['instance_count']} 个, 背景图 {st['empty_image_count']} 张")
    print("=" * 72)


if __name__ == "__main__":
    main()

