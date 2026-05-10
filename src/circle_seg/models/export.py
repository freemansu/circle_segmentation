"""Export trained YOLO weights to ONNX (and other supported formats)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO


def export_onnx(
    weights: str | os.PathLike,
    imgsz: int = 640,
    opset: int = 12,
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    extra_args: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a YOLOv8 ``.pt`` checkpoint to ONNX. Returns the produced file path."""
    model = YOLO(str(weights))
    out = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
        **(extra_args or {}),
    )
    return Path(out)
