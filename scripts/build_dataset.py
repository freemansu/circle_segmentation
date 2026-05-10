"""由原始圆标注构建 YOLO 格式的检测 + 分割数据集。"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import ensure_src_on_path, load_paths_config

ensure_src_on_path()

from circle_det_seg.data.builder import SourceSpec, build_yolo_datasets  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths-config", default=None, help="paths.yaml 路径（默认: configs/paths.yaml）")
    p.add_argument("--det-out", default=None, help="覆盖 det_dataset_root")
    p.add_argument("--seg-out", default=None, help="覆盖 seg_dataset_root")
    p.add_argument("--padding", type=float, default=20.0, help="bbox 在半径基础上向外扩的像素数")
    p.add_argument("--val-ratio", type=float, default=0.2, help="验证集占比")
    p.add_argument("--seed", type=int, default=None, help="train/val 划分的随机种子")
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
        raise SystemExit("paths 配置文件中没有 `sources:` 条目，无法构建数据集。")

    build_yolo_datasets(
        sources=sources,
        det_out_root=det_out,
        seg_out_root=seg_out,
        padding=args.padding,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"[完成] 检测数据集 -> {det_out}")
    print(f"[完成] 分割数据集 -> {seg_out}")


if __name__ == "__main__":
    main()
