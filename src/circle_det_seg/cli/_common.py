"""CLI 共用的辅助函数：定位项目根、加载 paths.yaml。

设计上假设用户在仓库根目录下运行命令（无论是否 ``pip install``），通过
``Path.cwd()`` 来定位 ``configs/``。这样 ``uv run circle-train-det``、
``python -m circle_det_seg.cli.train_det`` 两种调用方式都能正常工作。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict


def project_root() -> Path:
    """返回当前工作目录作为项目根；要求用户在仓库根目录下运行命令。"""
    return Path.cwd()


def configs_dir() -> Path:
    """返回 ``<project_root>/configs``，不存在时给出清晰的错误信息。"""
    d = project_root() / "configs"
    if not d.is_dir():
        raise SystemExit(
            f"未找到 configs 目录: {d}\n"
            "请在仓库根目录下运行命令，或先建立 configs/"
            "（参考 configs/paths.example.yaml）。"
        )
    return d


def load_paths_config(explicit: str | os.PathLike | None) -> Dict[str, Any]:
    """加载 configs/paths.yaml（或显式指定的路径）。

    找不到 ``paths.yaml`` 时回退到 ``paths.example.yaml`` 并打印告警，便于第一次
    使用时也能跑起来。
    """
    import yaml

    if explicit is not None:
        path = Path(explicit)
    else:
        cfg_dir = configs_dir()
        primary = cfg_dir / "paths.yaml"
        path = primary if primary.exists() else cfg_dir / "paths.example.yaml"
        if path.name == "paths.example.yaml":
            print(
                f"[警告] 未找到 configs/paths.yaml，临时回退到 {path.name}。"
                "请先复制为 paths.yaml 并按本机情况修改后再正式运行。",
                file=sys.stderr,
            )

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
