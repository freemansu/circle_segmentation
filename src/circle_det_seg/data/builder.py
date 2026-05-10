"""从原始圆标注构建 YOLO 格式的检测 + 分割数据集。"""

from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from PIL import Image

from circle_det_seg.data.label_io import CircleLabel, load_circle_labels
from circle_det_seg.utils.geometry import generate_circle_polygon


DEFAULT_PADDING = 20
DEFAULT_VAL_RATIO = 0.2
DEFAULT_NUM_POLY_SIDES = 108


@dataclass
class SourceSpec:
    """一个原始数据来源：图片目录 + 对应的标签文件。"""

    image_dir: str
    label_path: str
    class_id: int = 0
    radius_default: Optional[float] = None


def _fresh_dir(path: str | os.PathLike) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)


def _make_split_dirs(root: str | os.PathLike) -> None:
    root = Path(root)
    for split in ("train", "val"):
        _fresh_dir(root / "images" / split)
        _fresh_dir(root / "labels" / split)


def _crop_square(image: Image.Image, cx: float, cy: float, side: float) -> Image.Image:
    half = side / 2
    return image.crop((cx - half, cy - half, cx + half, cy + half))


def _replace_ext(filename: str, ext: str) -> str:
    return os.path.splitext(filename)[0] + ext


def build_yolo_datasets(
    sources: List[SourceSpec],
    det_out_root: str | os.PathLike,
    seg_out_root: str | os.PathLike,
    padding: float = DEFAULT_PADDING,
    val_ratio: float = DEFAULT_VAL_RATIO,
    num_poly_sides: int = DEFAULT_NUM_POLY_SIDES,
    seed: Optional[int] = None,
) -> None:
    """同时构建检测（整图 bbox）与分割（ROI 裁剪 + 多边形）两份数据集。

    每一个原始圆样本会产出：

    - 检测：复制整张原图，并写入归一化 bbox 标签，bbox 边长为
      ``2 * (r + padding)``。
    - 分割：以圆心为中心、边长 ``2 * (r + padding)`` 裁出正方形 ROI，并写入
      一个近似圆的归一化多边形标签。
    """
    if seed is not None:
        random.seed(seed)

    det_out_root, seg_out_root = Path(det_out_root), Path(seg_out_root)
    _make_split_dirs(det_out_root)
    _make_split_dirs(seg_out_root)

    for source in sources:
        labels = load_circle_labels(source.label_path, default_radius=source.radius_default)
        _process_source(source, labels, det_out_root, seg_out_root, padding, val_ratio, num_poly_sides)
        print(f"[done] {source.image_dir} -> det+seg")


def _process_source(
    source: SourceSpec,
    labels: List[CircleLabel],
    det_root: Path,
    seg_root: Path,
    padding: float,
    val_ratio: float,
    num_poly_sides: int,
) -> None:
    for lbl in labels:
        abs_image = os.path.join(source.image_dir, lbl.image_name)
        if not os.path.exists(abs_image):
            continue

        image = Image.open(abs_image)
        img_w, img_h = image.size
        side = 2 * (lbl.r + padding)

        cx_n, cy_n = lbl.x / img_w, lbl.y / img_h
        w_n, h_n = side / img_w, side / img_h
        if cx_n - w_n / 2 < 0 or cx_n + w_n / 2 > 1:
            continue
        if cy_n - h_n / 2 < 0 or cy_n + h_n / 2 > 1:
            continue

        split = "train" if random.random() >= val_ratio else "val"

        # ---- 检测样本 ----
        det_img = det_root / "images" / split / lbl.image_name
        det_lbl = det_root / "labels" / split / _replace_ext(lbl.image_name, ".txt")
        shutil.copy(abs_image, det_img)
        det_lbl.write_text(
            f"{source.class_id} {cx_n} {cy_n} {w_n} {h_n}\n", encoding="utf-8"
        )

        # ---- 分割样本（ROI 裁剪 + 归一化多边形）----
        seg_img = seg_root / "images" / split / lbl.image_name
        seg_lbl = seg_root / "labels" / split / _replace_ext(lbl.image_name, ".txt")
        crop = _crop_square(image, lbl.x, lbl.y, side)
        crop.save(seg_img)

        polygon = generate_circle_polygon(0.5, 0.5, lbl.r / side, num_sides=num_poly_sides)
        polygon_str = " ".join(f"{px} {py}" for px, py in polygon)
        seg_lbl.write_text(f"{source.class_id} {polygon_str}\n", encoding="utf-8")
