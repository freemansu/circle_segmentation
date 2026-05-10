"""YAML 配置加载，以及 Ultralytics 数据集 YAML 的运行时渲染。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def render_dataset_yaml(template_path: str | os.PathLike, data_root: str, out_path: str | os.PathLike) -> Path:
    """从模板渲染一份 Ultralytics 数据集 YAML，把 ``data_root`` 注入到 ``path`` 字段。

    渲染结果会写到 ``out_path`` 并返回该路径。Ultralytics 必须读到磁盘上的
    真实 YAML，所以这里通过运行时渲染让模板里不出现任何与机器相关的路径。
    """
    cfg = load_yaml(template_path)
    cfg["path"] = str(data_root)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out_path
