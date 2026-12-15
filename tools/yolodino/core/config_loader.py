# -*- coding: utf-8 -*-
"""YAML 递归继承加载器、路径解析与配置校验工具。"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from core import PROJECT_ROOT

YOLODINO_DIR = Path(__file__).resolve().parents[1]
CONFIGS_DIR = YOLODINO_DIR / "configs"


def deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归深度合并两个字典，override 中的值优先。"""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge_dict(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def resolve_project_path(raw_path: str | Path) -> Path:
    """将相对路径基于项目根目录解析为绝对路径。"""
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _load_yaml_recursive(yaml_path: Path, visited: set[Path] | None = None) -> Dict[str, Any]:
    """递归读取 YAML 并处理 base_config 继承。"""
    yaml_path = yaml_path.resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

    visited = visited or set()
    if yaml_path in visited:
        raise ValueError(f"检测到循环继承 base_config: {yaml_path}")
    visited.add(yaml_path)

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    base_ref = data.pop("base_config", None)
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (yaml_path.parent / base_path).resolve()
        base_data = _load_yaml_recursive(base_path, visited)
        return deep_merge_dict(base_data, data)
    return data


def apply_dot_overrides(cfg: Dict[str, Any], overrides: Sequence[str] | None) -> Dict[str, Any]:
    """应用命令行 --set key.subkey=value 覆盖。"""
    if not overrides:
        return cfg
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set 参数格式错误: '{item}'，期望 key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        parsed_val = yaml.safe_load(raw_val)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"--set 键名无效: '{item}'")
        cursor = out
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = parsed_val
    return out


def validate_and_resolve_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """校验数据集 YAML 与图片/标签目录完整性，并注入绝对路径信息。"""
    ds_yaml_path = resolve_project_path(cfg["dataset_yaml"])
    if not ds_yaml_path.is_file():
        raise FileNotFoundError(f"数据集 YAML 不存在: {ds_yaml_path}")

    with open(ds_yaml_path, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f) or {}

    ds_root = resolve_project_path(ds_cfg["path"])
    train_rel = ds_cfg.get("train", "images/train")
    val_rel = ds_cfg.get("val", "images/val")
    train_img_dir = (ds_root / train_rel).resolve()
    val_img_dir = (ds_root / val_rel).resolve()

    if not train_img_dir.is_dir():
        raise FileNotFoundError(f"训练集图像目录不存在: {train_img_dir}")
    if not val_img_dir.is_dir():
        raise FileNotFoundError(f"验证集图像目录不存在: {val_img_dir}")

    imgsz = int(cfg["train"]["imgsz"])
    if imgsz <= 0 or imgsz % 16 != 0:
        raise ValueError(f"imgsz 必须为 16 的正整数倍以对齐 DINOv3 patch=16，当前为: {imgsz}")

    resolved_ds = copy.deepcopy(ds_cfg)
    resolved_ds["path"] = ds_root.as_posix()
    resolved_ds["train"] = str(train_rel)
    resolved_ds["val"] = str(val_rel)

    cfg["_resolved"] = {
        "dataset_yaml_src": str(ds_yaml_path),
        "dataset_root": str(ds_root),
        "train_img_dir": str(train_img_dir),
        "val_img_dir": str(val_img_dir),
        "dataset_dict": resolved_ds,
        "num_classes": len(resolved_ds.get("names", {})),
        "experiment_root": str(resolve_project_path(cfg["experiment_root"])),
        "output_dir": str((resolve_project_path(cfg["experiment_root"]) / cfg["mode_name"]).resolve()),
    }
    return cfg


def load_experiment_config(
    default_config_name: str,
    args: argparse.Namespace | None = None,
) -> Dict[str, Any]:
    """加载、合并、覆盖并校验 YOLODINO 实验配置。"""
    cfg_path = Path(args.config) if (args and getattr(args, "config", None)) else (CONFIGS_DIR / default_config_name)
    if not cfg_path.is_absolute():
        cfg_path = resolve_project_path(cfg_path)

    cfg = _load_yaml_recursive(cfg_path)
    if args is not None:
        if getattr(args, "set", None):
            cfg = apply_dot_overrides(cfg, args.set)
        if getattr(args, "epochs", None) is not None:
            cfg["train"]["epochs"] = int(args.epochs)
        if getattr(args, "batch", None) is not None:
            cfg["train"]["batch"] = int(args.batch)
        if getattr(args, "device", None) is not None:
            cfg["device"] = str(args.device)

    return validate_and_resolve_dataset(cfg)


def save_resolved_artifacts(cfg: Dict[str, Any], out_dir: Path) -> Path:
    """将解析后的完整配置与绝对路径数据集 YAML 固化保存到输出目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_out_yaml = out_dir / "resolved_dataset.yaml"
    ds_out_yaml.write_text(
        yaml.safe_dump(cfg["_resolved"]["dataset_dict"], allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    clean_cfg = {k: v for k, v in cfg.items() if k != "_resolved"}
    clean_cfg["_resolved_paths"] = {
        "dataset_yaml": str(ds_out_yaml),
        "dataset_root": cfg["_resolved"]["dataset_root"],
        "output_dir": str(out_dir),
    }
    cfg_out_yaml = out_dir / "resolved_config.yaml"
    cfg_out_yaml.write_text(
        yaml.safe_dump(clean_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return ds_out_yaml


def build_common_arg_parser(description: str, default_config_name: str) -> argparse.ArgumentParser:
    """构建 6 个训练脚本共用的标准 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default=str(CONFIGS_DIR / default_config_name),
        help=f"实验 YAML 配置文件路径 (默认: configs/{default_config_name})",
    )
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="覆盖批大小")
    parser.add_argument("--device", type=str, default=None, help="覆盖 GPU 设备号，如 '0' 或 'cpu'")
    parser.add_argument(
        "--set",
        nargs="*",
        default=None,
        help="覆盖任意配置项，例如 --set train.lr0=0.0003 online_distill.lambda_cos=0.8",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅检查配置、数据集与模型结构，不启动实际训练")
    return parser


def print_config_banner(cfg: Dict[str, Any]) -> None:
    """打印清晰的配置摘要面板。"""
    res = cfg["_resolved"]
    tr = cfg["train"]
    md = cfg["models"]
    print("=" * 74)
    print(f"【YOLODINO 训练面板 | {cfg['mode_name']}】")
    print(f"  - 说明: {cfg.get('description', '')}")
    print(f"  - 教师/主干: {md['dino_teacher']} | 学生/分割头: {md['yolo_student']}")
    print(f"  - 数据集: {res['dataset_root']} (类别数: {res['num_classes']})")
    print(
        f"  - 训练参数: imgsz={tr['imgsz']}, epochs={tr['epochs']}, batch={tr['batch']}, "
        f"lr0={tr['lr0']}, mask_ratio={tr['mask_ratio']}, close_mosaic={tr['close_mosaic']}"
    )
    print(f"  - 设备: {cfg['device']} | 输出目录: {res['output_dir']}")
    print("=" * 74)


def build_ultralytics_train_kwargs(
    cfg: Dict[str, Any],
    resolved_dataset_yaml: Path,
    project_dir: Path,
    run_name: str,
) -> Dict[str, Any]:
    """从配置字典提取标准的 Ultralytics SegmentationTrainer 训练参数。"""
    tr = cfg["train"]
    return {
        "data": str(resolved_dataset_yaml),
        "imgsz": int(tr["imgsz"]),
        "epochs": int(tr["epochs"]),
        "batch": int(tr["batch"]),
        "patience": int(tr["patience"]),
        "optimizer": str(tr["optimizer"]),
        "lr0": float(tr["lr0"]),
        "lrf": float(tr["lrf"]),
        "weight_decay": float(tr["weight_decay"]),
        "cos_lr": bool(tr["cos_lr"]),
        "warmup_epochs": float(tr["warmup_epochs"]),
        "amp": bool(tr["amp"]),
        "mask_ratio": int(tr["mask_ratio"]),
        "overlap_mask": bool(tr["overlap_mask"]),
        "retina_masks": bool(tr["retina_masks"]),
        "close_mosaic": int(tr["close_mosaic"]),
        "mosaic": float(tr["mosaic"]),
        "fliplr": float(tr["fliplr"]),
        "flipud": float(tr["flipud"]),
        "degrees": float(tr["degrees"]),
        "scale": float(tr["scale"]),
        "hsv_h": float(tr["hsv_h"]),
        "hsv_s": float(tr["hsv_s"]),
        "hsv_v": float(tr["hsv_v"]),
        "device": str(cfg["device"]),
        "workers": int(cfg["workers"]),
        "seed": int(cfg["seed"]),
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
    }

