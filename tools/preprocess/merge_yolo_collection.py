# -*- coding: utf-8 -*-
"""YOLO 实例分割多数据集集合（Dataset Collection）合并与构建工具。

功能特性：
1. 支持多路径与通配符（Glob）输入，自动识别多个 YOLO-seg 子数据集；
2. 类别按类别名称 (names) 自动对齐统一，自动重映射每个 .txt 标注首列的 class_id；
3. 图像与标注文件名防重：自动附加子数据集别名前缀，杜绝同名文件覆盖；
4. Windows 存储优化：优先采用硬链接（os.link）避免占用双倍磁盘空间，跨盘自动回退拷贝；
5. 自动聚合 train、val（兼容 valid）、test 划分，生成标准 YOLO 目录结构与 data.yaml；
6. 产出合并统计报告（collection_summary.json），既可独立运行，也可被训练脚本导入调用。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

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


PROJECT_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists() or (p / ".git").exists()),
    Path(__file__).resolve().parents[2],
)
DEFAULT_DATASET_BASE = PROJECT_ROOT / "tools" / "DataSet"

SUPPORTED_SPLITS = ("train", "val", "test")
SPLIT_ALIASES = {"train": ("train",), "val": ("val", "valid"), "test": ("test",)}
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sanitize_tag(name: str) -> str:
    """清洗数据集目录名，生成合法的简明文件名前缀。"""
    cleaned = re.sub(r"[^\w\-]", "_", name)
    return cleaned.strip("_") or "ds"


def link_or_copy_file(src: Path, dst: Path, link_mode: str = "auto") -> str:
    """创建文件硬链接或复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "skipped"

    if link_mode in ("auto", "link"):
        try:
            os.link(src, dst)
            return "linked"
        except (OSError, NotImplementedError):
            if link_mode == "link":
                raise
    shutil.copy2(src, dst)
    return "copied"


def _has_yolo_images_dir(dataset_dir: Path) -> bool:
    """判断目录是否为有效 YOLO 数据集根目录（含 images/train 或 images/val）。"""
    images_dir = dataset_dir / "images"
    if not images_dir.is_dir():
        return False
    return any((images_dir / alias).is_dir() for aliases in SPLIT_ALIASES.values() for alias in aliases)


def resolve_yolo_dataset_paths(input_paths: Sequence[str | Path]) -> List[Path]:
    """解析并展开命令行传入的多路径与通配符，去重并过滤有效 YOLO 目录。"""
    resolved_paths: List[Path] = []
    seen: Set[str] = set()

    for item in input_paths:
        item_str = str(item).strip()
        if not item_str:
            continue

        if any(char in item_str for char in ("*", "?", "[")):
            candidate_paths = [Path(m) for m in glob.glob(item_str)]
        else:
            candidate_paths = [Path(item_str)]

        for path in candidate_paths:
            resolved = path.resolve()
            if str(resolved) not in seen and resolved.is_dir() and _has_yolo_images_dir(resolved):
                seen.add(str(resolved))
                resolved_paths.append(resolved)

    return sorted(resolved_paths, key=lambda p: p.name)


def parse_yolo_names(dataset_dir: Path) -> Dict[int, str]:
    """从子数据集的 data.yaml 读取类别映射；若不存在则返回空字典。"""
    for yaml_name in ("data.yaml", "dataset.yaml"):
        yaml_path = dataset_dir / yaml_name
        if yaml_path.is_file():
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            raw_names = cfg.get("names")
            if isinstance(raw_names, dict):
                return {int(k): str(v) for k, v in raw_names.items()}
            if isinstance(raw_names, list):
                return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def _find_split_dirs(dataset_dir: Path, split: str) -> Tuple[Optional[Path], Optional[Path]]:
    """查找子数据集对应 split 的 images 与 labels 目录（兼容 val / valid）。"""
    for alias in SPLIT_ALIASES[split]:
        img_dir = dataset_dir / "images" / alias
        if img_dir.is_dir():
            lbl_dir = dataset_dir / "labels" / alias
            return img_dir, (lbl_dir if lbl_dir.is_dir() else None)
    return None, None


def _remap_label_file(
    src_label: Path,
    dst_label: Path,
    id_remap: Optional[Dict[int, int]],
) -> int:
    """读取并重映射 YOLO-seg 标签文件的 class_id 后写出，返回写入实例行数。"""
    dst_label.parent.mkdir(parents=True, exist_ok=True)
    with open(src_label, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    out_lines: List[str] = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        try:
            old_cls = int(float(parts[0]))
        except ValueError:
            continue
        new_cls = id_remap.get(old_cls, old_cls) if id_remap is not None else old_cls
        out_lines.append(f"{new_cls} " + " ".join(parts[1:]))

    with open(dst_label, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
    return len(out_lines)


def merge_yolo_datasets(
    datasets: Sequence[str | Path],
    collection_name: Optional[str] = None,
    out_dir: Optional[Path] = None,
    link_mode: str = "auto",
    verbose: bool = True,
) -> Path:
    """合并多个 YOLO-seg 数据集为统一集合目录，返回集合根目录路径。"""
    dataset_dirs = resolve_yolo_dataset_paths(datasets)
    if not dataset_dirs:
        raise FileNotFoundError(
            f"未找到任何有效的 YOLO 数据集目录（需包含 images/train 等），输入参数: {datasets}"
        )

    if not collection_name:
        if len(dataset_dirs) == 1:
            collection_name = f"{dataset_dirs[0].name}_collection"
        else:
            joined = "_".join(sanitize_tag(d.name) for d in dataset_dirs[:3])
            if len(dataset_dirs) > 3:
                joined += f"_plus{len(dataset_dirs) - 3}"
            collection_name = f"Merged_{joined}_yolo"

    target_root = (out_dir or (DEFAULT_DATASET_BASE / collection_name)).resolve()

    # 1. 对齐全局类别表（按类别名称去重并保持首次出现顺序）
    global_name_to_id: Dict[str, int] = {}
    per_ds_remap: Dict[Path, Optional[Dict[int, int]]] = {}

    for ds_dir in dataset_dirs:
        local_names = parse_yolo_names(ds_dir)
        if not local_names:
            per_ds_remap[ds_dir] = None
            continue
        remap: Dict[int, int] = {}
        for local_id, cls_name in sorted(local_names.items()):
            if cls_name not in global_name_to_id:
                global_name_to_id[cls_name] = len(global_name_to_id)
            remap[local_id] = global_name_to_id[cls_name]
        per_ds_remap[ds_dir] = remap

    global_names: Dict[int, str] = {idx: name for name, idx in global_name_to_id.items()}

    if verbose:
        print("=" * 70)
        print(f"【YOLO 多数据集集合合并】目标目录: {target_root}")
        print(f"  - 检测到 {len(dataset_dirs)} 个子数据集:")
        for d in dataset_dirs:
            print(f"    * {d.name} ({d})")
        if global_names:
            print(f"  - 对齐后全局类别: {global_names}")
        print("=" * 70)

    # 2. 清理并重建目标目录结构（避免旧集合残留）
    for split in SUPPORTED_SPLITS:
        split_img_dir = target_root / "images" / split
        split_lbl_dir = target_root / "labels" / split
        if split_img_dir.exists():
            shutil.rmtree(split_img_dir)
        if split_lbl_dir.exists():
            shutil.rmtree(split_lbl_dir)

    stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"images": 0, "instances": 0, "missing_labels": 0})
    tag_counts: Dict[str, int] = defaultdict(int)

    for ds_dir in dataset_dirs:
        base_tag = sanitize_tag(ds_dir.name)
        tag_counts[base_tag] += 1
        tag = base_tag if tag_counts[base_tag] == 1 else f"{base_tag}_{tag_counts[base_tag]}"
        id_remap = per_ds_remap[ds_dir]

        for split in SUPPORTED_SPLITS:
            src_img_dir, src_lbl_dir = _find_split_dirs(ds_dir, split)
            if src_img_dir is None:
                continue

            img_files = sorted(
                p for p in src_img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
            )
            iterator = tqdm(img_files, desc=f"合并 {tag} [{split}]") if verbose else img_files

            for img_path in iterator:
                new_stem = f"{tag}__{img_path.stem}"
                dst_img = target_root / "images" / split / f"{new_stem}{img_path.suffix}"
                link_or_copy_file(img_path, dst_img, link_mode=link_mode)
                stats[split]["images"] += 1

                if src_lbl_dir is not None:
                    src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
                    if src_lbl.is_file():
                        dst_lbl = target_root / "labels" / split / f"{new_stem}.txt"
                        inst_cnt = _remap_label_file(src_lbl, dst_lbl, id_remap)
                        stats[split]["instances"] += inst_cnt
                    else:
                        stats[split]["missing_labels"] += 1

    # 3. 写出 data.yaml 与 collection_summary.json
    yaml_payload: Dict[str, Any] = {
        "path": target_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
    }
    if (target_root / "images" / "test").is_dir():
        yaml_payload["test"] = "images/test"
    if global_names:
        yaml_payload["names"] = global_names

    data_yaml_path = target_root / "data.yaml"
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_payload, f, allow_unicode=True, sort_keys=False)

    summary = {
        "collection_name": collection_name,
        "source_datasets": [str(d) for d in dataset_dirs],
        "names": global_names,
        "splits": dict(stats),
    }
    with open(target_root / "collection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"[成功] YOLO 集合构建完成: {data_yaml_path}")
        for split, s in stats.items():
            print(f"  - [{split}] 图片: {s['images']} 张, 实例: {s['instances']} 个, 无标签图: {s['missing_labels']} 张")

    return target_root


def main() -> None:
    parser = argparse.ArgumentParser(description="合并多个 YOLO-seg 数据集为统一集合目录")
    parser.add_argument("--datasets", nargs="+", required=True, help="多个 YOLO 数据集目录或通配符")
    parser.add_argument("--collection-name", type=str, default=None, help="合并后的集合目录名称")
    parser.add_argument("--out-dir", type=Path, default=None, help="自定义输出目录（可选）")
    parser.add_argument(
        "--link-mode",
        choices=["auto", "link", "copy"],
        default="auto",
        help="图像文件处理方式：auto(硬链接优先)、link、copy",
    )
    args = parser.parse_args()

    merge_yolo_datasets(
        datasets=args.datasets,
        collection_name=args.collection_name,
        out_dir=args.out_dir,
        link_mode=args.link_mode,
        verbose=True,
    )


if __name__ == "__main__":
    main()

