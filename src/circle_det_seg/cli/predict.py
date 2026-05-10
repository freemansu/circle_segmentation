"""对单张图片或整目录跑 det + seg 推理，输出带 bbox/mask 的标注图。"""

from __future__ import annotations

import argparse
from pathlib import Path

from circle_det_seg.inference.pipeline import CirclePipeline


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--det-weights", required=True, help="检测模型，可为 .pt 或 .onnx")
    p.add_argument("--seg-weights", required=True, help="分割模型，可为 .pt 或 .onnx")
    p.add_argument("--source", required=True, help="单张图片路径或图片目录")
    p.add_argument("--out-dir", default="out", help="标注结果输出目录")
    p.add_argument("--mask-threshold", type=float, default=0.5, help="分割掩膜二值化阈值")
    p.add_argument("--device", default=None, help="推理设备，例如 'cpu'、'0'、'cuda:0'")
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
        detections = pipeline.predict(str(img_path))
        out_path = out_dir / img_path.name
        pipeline.annotate(str(img_path), out_path)
        print(f"{img_path.name}: 检测到 {len(detections)} 个圆 -> {out_path}")
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            has_mask = "yes" if d.mask is not None else "no"
            print(f"  bbox=({x1},{y1},{x2},{y2})  score={d.score:.3f}  mask={has_mask}")


if __name__ == "__main__":
    main()
