"""scripts/ 下各 CLI 共用的辅助函数。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict


REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_src_on_path() -> None:
    """让 ``python scripts/foo.py`` 在没有 ``pip install`` 的情况下也能找到包。"""
    src = REPO_ROOT / "src"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def load_paths_config(explicit: str | os.PathLike | None) -> Dict[str, Any]:
    """加载 configs/paths.yaml（或显式指定的路径）。

    找不到 ``paths.yaml`` 时回退到 ``paths.example.yaml`` 并打印告警，便于第一次
    使用时也能跑起来。
    """
    import yaml

    if explicit is not None:
        path = Path(explicit)
    else:
        primary = REPO_ROOT / "configs" / "paths.yaml"
        path = primary if primary.exists() else REPO_ROOT / "configs" / "paths.example.yaml"
        if path.name == "paths.example.yaml":
            print(
                f"[警告] 未找到 configs/paths.yaml，临时回退到 {path.name}。"
                "请先复制为 paths.yaml 并按本机情况修改后再正式运行。",
                file=sys.stderr,
            )

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
