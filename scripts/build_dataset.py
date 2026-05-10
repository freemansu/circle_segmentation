"""Build YOLO det+seg datasets from the raw circle annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import ensure_src_on_path, load_paths_config

ensure_src_on_path()

from circle_seg.data.builder import SourceSpec, build_yolo_datasets  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths-config", default=None, help="Path to a paths.yaml (default: configs/paths.yaml).")
    p.add_argument("--det-out", default=None, help="Override det_dataset_root.")
    p.add_argument("--seg-out", default=None, help="Override seg_dataset_root.")
    p.add_argument("--padding", type=float, default=20.0)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_paths_config(args.paths_config)

    det_out = Path(args.det_out or cfg["det_dataset_root"])
    seg_out = Path(args.seg_out or cfg["seg_dataset_root"])

    sources = [
        SourceSpec(
            image_dir=s["image_dir"],
            label_path=s["label_path"],
            class_id=int(s.get("class_id", 0)),
            radius_default=s.get("radius_default"),
        )
        for s in cfg.get("sources", [])
    ]
    if not sources:
        raise SystemExit("paths config has no `sources:` entries to build from.")

    build_yolo_datasets(
        sources=sources,
        det_out_root=det_out,
        seg_out_root=seg_out,
        padding=args.padding,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"[ok] det -> {det_out}")
    print(f"[ok] seg -> {seg_out}")


if __name__ == "__main__":
    main()
