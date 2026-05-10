"""圆数据集相关的纯几何工具函数。"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def generate_circle_polygon(
    center_x: float,
    center_y: float,
    radius: float,
    num_sides: int = 108,
) -> List[Tuple[float, float]]:
    """用 ``num_sides`` 个多边形顶点近似一个圆，返回顶点坐标列表。"""
    angles = np.linspace(0, 2 * np.pi, num_sides, endpoint=False)
    return [
        (center_x + radius * float(np.cos(a)), center_y + radius * float(np.sin(a)))
        for a in angles
    ]


def make_padded_bbox(
    cx: float, cy: float, radius: float, padding: float
) -> Tuple[float, float, float, float]:
    """返回围绕圆心、外扩 ``padding`` 的正方形 bbox ``(x1, y1, x2, y2)``。"""
    r = radius + padding
    return cx - r, cy - r, cx + r, cy + r
