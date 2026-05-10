"""Sub-pixel circle fitting from a binary mask via Taubin SVD."""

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
    """Fit a circle to ``binary_mask`` and return ``(xc, yc, r, sigma)``.

    ``binary_mask`` must be a single-channel ``uint8`` image. Edge points are
    extracted with Canny then fit with Taubin SVD; ``sigma`` is the residual.
    """
    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a single-channel image")

    edges = cv2.Canny(binary_mask, canny_low, canny_high)
    edge_points = np.argwhere(edges > 0)
    if edge_points.size == 0:
        raise ValueError("no edge points found in mask")

    # taubinSVD expects (x, y) ordering; argwhere returns (row, col) = (y, x).
    edge_points_xy = edge_points[:, [1, 0]]
    xc, yc, r, sigma = taubinSVD(edge_points_xy)
    return float(xc), float(yc), float(r), float(sigma)
