"""Thin wrapper around ultralytics YOLO training for det / seg tasks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from ultralytics import YOLO


Task = Literal["detect", "segment"]


def train(
    task: Task,
    data_yaml: str | os.PathLike,
    weights: str = "yolov8s.pt",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    workers: int = 4,
    project: str | os.PathLike = "runs",
    name: Optional[str] = None,
    extra_args: Optional[Dict[str, Any]] = None,
) -> YOLO:
    """Train a YOLOv8 detection or segmentation model.

    The default ``weights`` is the detection model. Pass ``yolov8s-seg.pt`` (or
    a fine-tuned ``.pt`` file) for segmentation.
    """
    if task not in ("detect", "segment"):
        raise ValueError(f"Unknown task: {task!r}")

    model = YOLO(weights)
    run_name = name or f"circle_{task}"
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        workers=workers,
        project=str(project),
        name=run_name,
        save=True,
        **(extra_args or {}),
    )
    return model


def best_weights(run_dir: str | os.PathLike) -> Path:
    """Return ``<run_dir>/weights/best.pt`` if it exists."""
    p = Path(run_dir) / "weights" / "best.pt"
    if not p.exists():
        raise FileNotFoundError(f"best.pt not found under {run_dir}")
    return p
