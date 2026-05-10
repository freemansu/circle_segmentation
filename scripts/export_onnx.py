"""Export a trained YOLO checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import REPO_ROOT, ensure_src_on_path

ensure_src_on_path()

from circle_seg.models.export import export_onnx  # noqa: E402
from circle_seg.utils.config import load_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", help="Path to a .pt checkpoint.")
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--opset", type=int, default=None)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--no-simplify", action="store_true")
    p.add_argument("--half", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(REPO_ROOT / "configs" / "train.yaml").get("export", {})

    out = export_onnx(
        weights=args.weights,
        imgsz=args.imgsz or cfg.get("imgsz", 640),
        opset=args.opset or cfg.get("opset", 12),
        dynamic=args.dynamic or cfg.get("dynamic", False),
        simplify=not args.no_simplify and cfg.get("simplify", True),
        half=args.half or cfg.get("half", False),
    )
    print(f"[ok] exported -> {Path(out).resolve()}")


if __name__ == "__main__":
    main()
