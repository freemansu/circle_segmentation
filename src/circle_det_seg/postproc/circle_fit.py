"""基于 Taubin SVD 的亚像素圆拟合（输入为二值掩膜）。"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from circle_fit import taubinSVD


def fit_circle_taubin(
    binary_mask: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
) -> Tuple[float, float, float, float]:
    """对 ``binary_mask`` 拟合圆，返回 ``(xc, yc, r, sigma)``。

    ``binary_mask`` 必须是单通道 ``uint8`` 图像。先用 Canny 取边缘点，再用
    Taubin SVD 拟合；``sigma`` 是拟合残差。
    """
    if binary_mask.ndim != 2:
        raise ValueError("binary_mask 必须是单通道图像")

    edges = cv2.Canny(binary_mask, canny_low, canny_high)
    edge_points = np.argwhere(edges > 0)
    if edge_points.size == 0:
        raise ValueError("掩膜中找不到边缘点")

    # taubinSVD 需要 (x, y) 顺序；argwhere 返回 (row, col) = (y, x)，要交换。
    edge_points_xy = edge_points[:, [1, 0]]
    xc, yc, r, sigma = taubinSVD(edge_points_xy)
    return float(xc), float(yc), float(r), float(sigma)
