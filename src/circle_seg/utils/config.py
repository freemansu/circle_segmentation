"""YAML config loading and Ultralytics dataset YAML rendering."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def render_dataset_yaml(template_path: str | os.PathLike, data_root: str, out_path: str | os.PathLike) -> Path:
    """Render an Ultralytics dataset YAML from a template by injecting ``data_root``.

    The template's ``path`` field is replaced with ``data_root``. The result is
    written to ``out_path`` and the path is returned. Ultralytics needs an
    on-disk YAML, so this exists to keep the templates user-path-free.
    """
    cfg = load_yaml(template_path)
    cfg["path"] = str(data_root)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out_path
