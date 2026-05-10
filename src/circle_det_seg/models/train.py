"""对 ultralytics YOLO 训练的轻量封装，支持检测 / 分割两种任务。"""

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
    """训练一个 YOLOv8 检测或分割模型。

    ``weights`` 默认是检测模型；要训练分割请传入 ``yolov8s-seg.pt``（或自己
    微调过的 ``.pt`` 文件）。
    """
    if task not in ("detect", "segment"):
        raise ValueError(f"未知任务类型: {task!r}")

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
    """返回 ``<run_dir>/weights/best.pt``；不存在时抛 ``FileNotFoundError``。"""
    p = Path(run_dir) / "weights" / "best.pt"
    if not p.exists():
        raise FileNotFoundError(f"在 {run_dir} 下找不到 best.pt")
    return p
