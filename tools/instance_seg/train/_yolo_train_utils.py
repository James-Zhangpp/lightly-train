# -*- coding: utf-8 -*-
"""YOLO 实例分割训练脚本公共工具模块（供 train_eomt_yolo.py 与 train_ltdetrv2_yolo.py 共用）。"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

# 关闭 oneDNN 浮点警告与降低 TF 日志等级
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# 保证 Windows 命令行控制台输出 utf-8 编码兼容
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists() or (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
TOOLS_DIR = next(
    (p for p in Path(__file__).resolve().parents if p.name == "tools"),
    Path(__file__).resolve().parents[2],
)
PREPROCESS_DIR = TOOLS_DIR / "preprocess"

for _extra_path in (PROJECT_ROOT / "src", PREPROCESS_DIR):
    _path_str = str(_extra_path)
    if _extra_path.is_dir() and _path_str not in sys.path:
        sys.path.insert(0, _path_str)

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_names_override(raw: Optional[str]) -> Optional[Dict[int, str]]:
    """解析 CLI 传入的类别映射字符串。

    支持两种写法：
      - "0:ignore,1:OK,2:NG"
      - "OK,NG"（按 0, 1, ... 自动编号）
    """
    if not raw or not raw.strip():
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        return None

    names: Dict[int, str] = {}
    for idx, item in enumerate(items):
        if ":" in item:
            k_str, v_str = item.split(":", 1)
            names[int(k_str.strip())] = v_str.strip()
        else:
            names[idx] = item
    return names


def load_yolo_names_from_yaml(dataset_root: Path) -> Dict[int, str]:
    """从数据集根目录的 data.yaml 或 dataset.yaml 读取类别 names。"""
    for yaml_name in ("data.yaml", "dataset.yaml"):
        yaml_path = dataset_root / yaml_name
        if yaml_path.is_file():
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            raw_names = cfg.get("names")
            if isinstance(raw_names, dict):
                return {int(k): str(v) for k, v in raw_names.items()}
            if isinstance(raw_names, list):
                return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def resolve_yolo_splits(dataset_root: Path) -> Tuple[str, str]:
    """校验并返回 YOLO train / val 相对路径（必须包含 images 目录以符合 lightly_train 校验）。"""
    train_rel = "images/train"
    train_img_dir = dataset_root / train_rel
    train_lbl_dir = dataset_root / "labels" / "train"
    if not train_img_dir.is_dir():
        raise FileNotFoundError(f"训练集图像目录不存在: {train_img_dir}")
    if not train_lbl_dir.is_dir():
        raise FileNotFoundError(f"训练集标注目录不存在: {train_lbl_dir}")

    val_rel: Optional[str] = None
    for candidate in ("val", "valid"):
        if (dataset_root / "images" / candidate).is_dir() and (dataset_root / "labels" / candidate).is_dir():
            val_rel = f"images/{candidate}"
            break

    if val_rel is None:
        raise FileNotFoundError(
            f"验证集目录不存在，期望 {dataset_root / 'images' / 'val'} (或 valid) 及对应的 labels 目录"
        )

    return train_rel, val_rel


def count_images_in_dir(img_dir: Path) -> int:
    """统计目录下的有效图像文件数量。"""
    return sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


def resolve_dataset_and_schedule(
    *,
    dataset: Path,
    datasets: Optional[Sequence[str]],
    collection_name: Optional[str],
    names_override: Optional[str],
    ignore_classes: Optional[Sequence[int]],
    skip_missing_labels: bool,
    batch_size: int,
    target_epochs: int,
    fine_tune: bool,
    custom_steps: Optional[int],
    custom_val_interval: Optional[int],
    min_steps_scratch: int = 800,
    min_steps_finetune: int = 600,
    finetune_epoch_scale: float = 0.7,
    warmup_ratio_scratch: Tuple[float, float] = (0.08, 0.16),
    warmup_ratio_finetune: Tuple[float, float] = (0.04, 0.10),
) -> Dict[str, Any]:
    """解析单/多 YOLO 数据集并自适应推算训练调度参数。"""
    if datasets:
        from merge_yolo_collection import merge_yolo_datasets

        dataset_root = merge_yolo_datasets(
            datasets=datasets,
            collection_name=collection_name,
            verbose=True,
        )
    else:
        dataset_root = dataset.resolve()

    train_rel, val_rel = resolve_yolo_splits(dataset_root)
    num_train_images = count_images_in_dir(dataset_root / train_rel)
    num_val_images = count_images_in_dir(dataset_root / val_rel)
    if num_train_images == 0:
        raise ValueError(f"训练集中未检测到有效图像文件: {dataset_root / train_rel}")

    class_names = parse_names_override(names_override) or load_yolo_names_from_yaml(dataset_root)
    if not class_names:
        raise ValueError(
            f"未找到类别映射：请在 {dataset_root / 'data.yaml'} 中配置 names，或通过 --names 传入（如 --names 0:FPC）"
        )

    ignore_set: Set[int] = set(ignore_classes) if ignore_classes else set()
    active_classes = {cid: cname for cid, cname in class_names.items() if cid not in ignore_set}
    if not active_classes:
        raise ValueError(f"忽略类别 {ignore_set} 后没有剩余有效训练类别！当前 names={class_names}")

    # 1. 计算单个 Epoch 步数（按单步 batch_size 计算）
    steps_per_epoch = max(1, math.ceil(num_train_images / batch_size))

    # 2. 计算总训练步数
    if custom_steps is not None and custom_steps > 0:
        total_steps = custom_steps
    else:
        raw_steps = steps_per_epoch * target_epochs
        if fine_tune:
            total_steps = max(min_steps_finetune, int(raw_steps * finetune_epoch_scale))
        else:
            total_steps = max(min_steps_scratch, int(raw_steps))
    actual_epochs = round(total_steps / steps_per_epoch, 2)

    # 3. 计算 Warmup 步数区间
    r_start, r_end = warmup_ratio_finetune if fine_tune else warmup_ratio_scratch
    warmup_start = max(20, int(total_steps * r_start))
    warmup_end = max(warmup_start + 10, int(total_steps * r_end))
    lr_warmup_steps = (warmup_start, warmup_end)

    # 4. 计算验证与保存间隔（优先对齐 1~2 个 Epoch，限制在 [100, 300] 避免小样本频繁验证/存盘）
    if custom_val_interval is not None and custom_val_interval > 0:
        val_every_steps = custom_val_interval
    else:
        val_steps = steps_per_epoch if steps_per_epoch >= 100 else steps_per_epoch * 2
        val_every_steps = max(100, min(val_steps, 300))

    data_cfg: Dict[str, Any] = {
        "format": "yolo",
        "path": str(dataset_root),
        "train": train_rel,
        "val": val_rel,
        "names": class_names,
        "skip_if_label_file_missing": skip_missing_labels,
    }
    if ignore_set:
        data_cfg["ignore_classes"] = ignore_set

    return {
        "dataset_root": dataset_root,
        "data_cfg": data_cfg,
        "num_train_images": num_train_images,
        "num_val_images": num_val_images,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "actual_epochs": actual_epochs,
        "lr_warmup_steps": lr_warmup_steps,
        "val_every_steps": val_every_steps,
        "class_names": class_names,
        "active_classes": active_classes,
        "ignore_classes": ignore_set,
    }


def build_loader_args(num_workers: int) -> Dict[str, Any]:
    """构建 DataLoader 加速参数（不开启 persistent_workers，避免 lightly_train 保存 ckpt 时无法 pickle）。"""
    if num_workers > 0:
        return {
            "pin_memory": True,
            "prefetch_factor": 2,
        }
    return {"pin_memory": True}


def add_common_yolo_args(parser: argparse.ArgumentParser, default_dataset: Path) -> None:
    """为 EoMT / LTDETRv2 训练脚本注册统一的 YOLO 数据与调度 CLI 参数。"""
    parser.add_argument("--dataset", type=Path, default=default_dataset, help="单个 YOLO 数据集根目录")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="多个 YOLO 数据集根目录或通配符（自动合并为集合训练）",
    )
    parser.add_argument("--collection-name", type=str, default=None, help="多数据集集合输出目录名")
    parser.add_argument("--names", type=str, default=None, help="手动覆盖类别映射，如 '0:ignore,1:OK,2:NG'")
    parser.add_argument("--ignore-classes", type=int, nargs="*", default=None, help="训练时忽略的类别 ID 列表")
    parser.add_argument(
        "--skip-missing-labels",
        action="store_true",
        help="允许无对应 .txt 标签文件的图片作为纯背景负样本跳过报错",
    )
    parser.add_argument("--out", type=Path, default=None, help="训练产物输出目录（默认按模型架构自动隔离）")
    parser.add_argument("--size", type=int, default=None, help="输入图像边长（默认按架构预设）")
    parser.add_argument("--batch-size", type=int, default=None, help="单步 Batch Size（默认按架构预设）")
    parser.add_argument("--grad-accum", type=int, default=None, help="梯度累积步数（默认按架构预设）")
    parser.add_argument("--lr", type=float, default=None, help="基础学习率（默认按架构与冻结状态自动匹配）")
    parser.add_argument("--epochs", type=int, default=None, help="目标训练轮数（用于自适应步数计算）")
    parser.add_argument("--steps", type=int, default=None, help="手动覆盖总训练步数")
    parser.add_argument("--val-interval", type=int, default=None, help="手动覆盖验证与保存步数间隔")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader 工作进程数 (默认: 4)")
    parser.add_argument("--freeze-backbone", action="store_true", help="冻结骨干网络，仅训练分割/检测头")
    parser.add_argument("--no-auto-finetune", action="store_true", help="即使存在 exported_best.pt 也强制从头训练")
    parser.add_argument("--rotate", action="store_true", help="开启 90° 随机旋转与 ±15° 小角度旋转增强")
    parser.add_argument("--dry-run", action="store_true", help="仅检查数据集与调度参数，不启动 GPU 训练")

