"""训练 YOLOv8 圆分割模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import REPO_ROOT, ensure_src_on_path, load_paths_config

ensure_src_on_path()

from circle_det_seg.models.train import train  # noqa: E402
from circle_det_seg.utils.config import load_yaml, render_dataset_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths-config", default=None, help="paths.yaml 路径（默认: configs/paths.yaml）")
    p.add_argument("--data-root", default=None, help="覆盖 seg_dataset_root")
    p.add_argument("--weights", default=None, help="起始权重 .pt 文件（覆盖配置）")
    p.add_argument("--epochs", type=int, default=None, help="训练轮数")
    p.add_argument("--batch", type=int, default=None, help="batch size")
    p.add_argument("--imgsz", type=int, default=None, help="训练图像尺寸")
    p.add_argument("--workers", type=int, default=None, help="数据加载 worker 数")
    p.add_argument("--name", default="circle_det_seg", help="本次 run 名称（落到 runs/segment/<name>）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = load_paths_config(args.paths_config)
    train_cfg = load_yaml(REPO_ROOT / "configs" / "train.yaml").get("segment", {})

    data_root = Path(args.data_root or paths["seg_dataset_root"])
    runs_root = Path(paths.get("runs_root", REPO_ROOT / "runs"))

    dataset_yaml = render_dataset_yaml(
        template_path=REPO_ROOT / "configs" / "dataset_seg.yaml",
        data_root=str(data_root),
        out_path=runs_root / "_resolved" / "dataset_seg.yaml",
    )

    train(
        task="segment",
        data_yaml=dataset_yaml,
        weights=args.weights or train_cfg.get("weights", "yolov8s-seg.pt"),
        epochs=args.epochs or train_cfg.get("epochs", 100),
        batch=args.batch or train_cfg.get("batch", 16),
        imgsz=args.imgsz or train_cfg.get("imgsz", 640),
        workers=args.workers or train_cfg.get("workers", 4),
        project=runs_root / "segment",
        name=args.name,
    )


if __name__ == "__main__":
    main()
