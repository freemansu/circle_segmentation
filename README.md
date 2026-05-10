# circle-seg

YOLOv8-based pipeline for circle detection, segmentation, sub-pixel circle
fitting, and ONNX export.

The pipeline is two-stage: a detection model finds each circle's bounding box,
a segmentation model produces a binary circle mask inside the ROI, and Taubin
SVD fits a sub-pixel `(x, y, r)` from the mask edges.

## Layout

```
.
├── src/circle_seg/        # library code
│   ├── data/              # dataset construction (raw labels -> YOLO format)
│   ├── models/            # YOLO train + ONNX export wrappers
│   ├── inference/         # CirclePipeline (det + seg + fit)
│   ├── postproc/          # circle fitting (Taubin SVD)
│   └── utils/             # config loading, geometry helpers
├── configs/               # YAML templates (paths, datasets, training)
├── scripts/               # CLI entry points
├── experiments/           # legacy Mask R-CNN / SMP implementations
├── tests/
├── weights/               # local checkpoints (gitignored)
└── pyproject.toml
```

## Install

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install -e ".[dev]"
```

## First-time setup

```bash
copy configs\paths.example.yaml configs\paths.yaml
# edit configs/paths.yaml -- point raw_data_root / det_dataset_root / seg_dataset_root
# at your local data
```

## Workflow

```bash
# 1. Build YOLO det+seg datasets from raw circle annotations
python scripts/build_dataset.py

# 2. Train detection
python scripts/train_det.py --epochs 100 --batch 16

# 3. Train segmentation
python scripts/train_seg.py --epochs 100 --batch 16

# 4. Export to ONNX
python scripts/export_onnx.py runs/detect/circle_det/weights/best.pt
python scripts/export_onnx.py runs/segment/circle_seg/weights/best.pt

# 5. End-to-end prediction with sub-pixel circle fit
python scripts/predict.py \
    --det-weights weights/det0623.onnx \
    --seg-weights weights/seg0623.onnx \
    --source path/to/images \
    --out-dir out
```

Every script accepts `--help`. Settings flow as: CLI flag > `configs/paths.yaml`
or `configs/train.yaml` > `configs/paths.example.yaml` (fallback). No paths are
hardcoded in `src/`.

## Programmatic use

```python
from circle_seg.inference import CirclePipeline

pipe = CirclePipeline("weights/det.onnx", "weights/seg.onnx")
for c in pipe.predict("image.png"):
    print(c.x, c.y, c.r, c.sigma)
```

## Tests

```bash
pytest
```

## Experiments

Alternative approaches (Mask R-CNN, segmentation_models_pytorch DeepLabV3+)
live in `experiments/` and are not wired into the main pipeline. See
`experiments/README.md`.
