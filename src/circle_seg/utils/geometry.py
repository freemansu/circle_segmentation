"""Pure-geometry helpers for circle datasets."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def generate_circle_polygon(
    center_x: float,
    center_y: float,
    radius: float,
    num_sides: int = 108,
) -> List[Tuple[float, float]]:
    """Approximate a circle with ``num_sides`` polygon vertices."""
    angles = np.linspace(0, 2 * np.pi, num_sides, endpoint=False)
    return [
        (center_x + radius * float(np.cos(a)), center_y + radius * float(np.sin(a)))
        for a in angles
    ]


def make_padded_bbox(
    cx: float, cy: float, radius: float, padding: float
) -> Tuple[float, float, float, float]:
    """Return an axis-aligned square bbox (x1, y1, x2, y2) padded around a circle."""
    r = radius + padding
    return cx - r, cy - r, cx + r, cy + r
