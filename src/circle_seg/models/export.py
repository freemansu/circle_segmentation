"""把训练好的 YOLO 权重导出为 ONNX（也兼容 ultralytics 其他导出格式）。"""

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
    """把 YOLOv8 ``.pt`` 检查点导出为 ONNX，返回生成文件的路径。"""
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
