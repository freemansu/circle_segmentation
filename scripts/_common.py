"""Shared helpers for the CLI scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict


REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_src_on_path() -> None:
    """Allow `python scripts/foo.py` without installing the package."""
    src = REPO_ROOT / "src"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def load_paths_config(explicit: str | os.PathLike | None) -> Dict[str, Any]:
    """Load configs/paths.yaml (or the explicit override). Falls back to the
    example file with a warning so first-time users still get something."""
    import yaml

    if explicit is not None:
        path = Path(explicit)
    else:
        primary = REPO_ROOT / "configs" / "paths.yaml"
        path = primary if primary.exists() else REPO_ROOT / "configs" / "paths.example.yaml"
        if path.name == "paths.example.yaml":
            print(
                f"[warn] configs/paths.yaml not found, using {path.name}. "
                "Copy it to paths.yaml and edit before running on your data.",
                file=sys.stderr,
            )

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
