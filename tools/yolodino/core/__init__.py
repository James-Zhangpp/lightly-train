# -*- coding: utf-8 -*-
"""YOLODINO 核心模块包。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 兼容 Windows GBK 控制台输出（防止 PyTorch Lightning / Ultralytics 输出 emoji 触发 UnicodeEncodeError）
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# 兼容 Windows GBK 下 lightly_train._logging.LightlyTrainRotatingFileHandler 默认 encoding=None 写文件报错
try:
    from lightly_train._logging import LightlyTrainRotatingFileHandler

    _orig_lt_rfh_init = LightlyTrainRotatingFileHandler.__init__

    def _utf8_lt_rfh_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if kwargs.get("encoding") is None:
            kwargs["encoding"] = "utf-8"
        if kwargs.get("errors") is None:
            kwargs["errors"] = "replace"
        return _orig_lt_rfh_init(self, *args, **kwargs)

    LightlyTrainRotatingFileHandler.__init__ = _utf8_lt_rfh_init  # type: ignore[method-assign]
except Exception:
    pass

PROJECT_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists() or (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

