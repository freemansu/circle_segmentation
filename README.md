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

Dependencies and the virtualenv are managed by [uv](https://docs.astral.sh/uv/).

```powershell
# install uv once (Windows PowerShell)
irm https://astral.sh/uv/install.ps1 | iex

# from the repo root
uv sync --group dev          # creates .venv/, installs project + dev tools
```

`uv sync` reads `pyproject.toml` + `uv.lock`. Add `--extra experiments` for
the legacy Mask R-CNN / SMP code under `experiments/`. For PyTorch CUDA
wheels, uncomment `[tool.uv].index-url` in `pyproject.toml` before syncing.

## First-time setup

```powershell
copy configs\paths.example.yaml configs\paths.yaml
# edit configs/paths.yaml -- point raw_data_root / det_dataset_root / seg_dataset_root
# at your local data
```

## Workflow

`uv run` executes commands in the managed venv without needing manual
activation:

```powershell
# 1. Build YOLO det+seg datasets from raw circle annotations
uv run python scripts/build_dataset.py

# 2. Train detection
uv run python scripts/train_det.py --epochs 100 --batch 16

# 3. Train segmentation
uv run python scripts/train_seg.py --epochs 100 --batch 16

# 4. Export to ONNX
uv run python scripts/export_onnx.py runs/detect/circle_det/weights/best.pt
uv run python scripts/export_onnx.py runs/segment/circle_seg/weights/best.pt

# 5. End-to-end prediction with sub-pixel circle fit
uv run python scripts/predict.py `
    --det-weights weights/det0623.onnx `
    --seg-weights weights/seg0623.onnx `
    --source path/to/images `
    --out-dir out
```

Every script accepts `--help`. Settings flow as: CLI flag > `configs/paths.yaml`
or `configs/train.yaml` > `configs/paths.example.yaml` (fallback). No paths are
hardcoded in `src/`.

## Common uv tasks

```powershell
uv add <pkg>                 # add a runtime dep (also updates uv.lock)
uv add --group dev <pkg>     # add a dev tool
uv lock --upgrade            # refresh the lock to latest compatible versions
uv sync                      # bring .venv/ in sync with uv.lock
uv run pytest                # run tests
uv run ruff check src tests  # lint
```

## Programmatic use

```python
from circle_seg.inference import CirclePipeline

pipe = CirclePipeline("weights/det.onnx", "weights/seg.onnx")
for c in pipe.predict("image.png"):
    print(c.x, c.y, c.r, c.sigma)
```

## Tests

```powershell
uv run pytest
```

## Experiments

Alternative approaches (Mask R-CNN, segmentation_models_pytorch DeepLabV3+)
live in `experiments/` and are not wired into the main pipeline. See
`experiments/README.md`. Install the extra dependency with:

```powershell
uv sync --extra experiments
```
