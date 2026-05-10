"""Run the det+seg+circle-fit pipeline on a single image or a directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from _common import ensure_src_on_path

ensure_src_on_path()

from circle_seg.inference.pipeline import CirclePipeline  # noqa: E402


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--det-weights", required=True, help=".pt or .onnx detection model.")
    p.add_argument("--seg-weights", required=True, help=".pt or .onnx segmentation model.")
    p.add_argument("--source", required=True, help="Image file or directory of images.")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = CirclePipeline(
        det_weights=args.det_weights,
        seg_weights=args.seg_weights,
        mask_threshold=args.mask_threshold,
        device=args.device,
    )

    src = Path(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        images = [p for p in sorted(src.iterdir()) if p.suffix.lower() in IMG_EXTS]
    else:
        images = [src]

    for img_path in images:
        circles = pipeline.predict(str(img_path))
        out_path = out_dir / img_path.name
        pipeline.annotate(str(img_path), out_path)
        print(f"{img_path.name}: {len(circles)} circle(s) -> {out_path}")
        for c in circles:
            print(f"  x={c.x:.2f}  y={c.y:.2f}  r={c.r:.2f}  sigma={c.sigma:.4f}")


if __name__ == "__main__":
    main()
