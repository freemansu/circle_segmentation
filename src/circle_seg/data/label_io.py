"""Parsing of raw circle annotations (CSV / center.txt formats)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, List, Optional

import pandas as pd


@dataclass(frozen=True)
class CircleLabel:
    image_name: str
    x: float
    y: float
    r: float


def _from_csv(path: str) -> List[CircleLabel]:
    df = pd.read_csv(path, usecols=["Path", "X", "Y", "R"], index_col=False)
    return [
        CircleLabel(os.path.basename(row.Path), float(row.X), float(row.Y), float(row.R))
        for row in df.itertuples(index=False)
    ]


def _from_txt(path: str, default_radius: Optional[float]) -> List[CircleLabel]:
    out: List[CircleLabel] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",") if p.strip()]
            if len(parts) < 3:
                continue

            if default_radius is not None:
                if len(parts) == 4:
                    image_path = parts[0] + "," + parts[1]
                    x, y = float(parts[2]), float(parts[3])
                else:
                    image_path = parts[0]
                    x, y = float(parts[1]), float(parts[2])
                r = float(default_radius)
            else:
                if len(parts) < 4:
                    continue
                image_path, x, y, r = parts[0], float(parts[1]), float(parts[2]), float(parts[3])

            out.append(CircleLabel(os.path.basename(image_path), x, y, r))
    return out


def load_circle_labels(label_path: str, default_radius: Optional[float] = None) -> List[CircleLabel]:
    """Load circle annotations from a CSV or center.txt file.

    CSV must contain columns Path, X, Y, R.
    TXT lines are comma-separated: image_path,x,y[,r]. When ``default_radius``
    is supplied, the per-row radius column may be omitted.
    """
    if label_path.endswith(".csv"):
        return _from_csv(label_path)
    if label_path.endswith(".txt"):
        return _from_txt(label_path, default_radius)
    raise ValueError(f"Unsupported label file extension: {label_path}")


def iter_existing(labels: Iterable[CircleLabel], image_dir: str) -> Iterable[CircleLabel]:
    for lbl in labels:
        if os.path.exists(os.path.join(image_dir, lbl.image_name)):
            yield lbl
