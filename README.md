# circle-det-seg

基于 YOLOv8 的圆检测 / 分割流水线，支持亚像素圆拟合与 ONNX 导出。

整体为两阶段：检测模型先框出每个圆所在的 ROI，分割模型在 ROI 内输出二值圆掩膜，
最后用 Taubin SVD 在掩膜边缘上拟合出亚像素级的 `(x, y, r)`。

## 目录结构

```
.
├── src/circle_det_seg/        # 库代码
│   ├── data/              # 数据集构建（原始标注 -> YOLO 格式）
│   ├── models/            # 训练 + ONNX 导出封装
│   ├── inference/         # CirclePipeline（det + seg + 拟合）
│   ├── postproc/          # 圆拟合（Taubin SVD）
│   └── utils/             # 配置加载、几何工具
├── configs/               # YAML 模板（路径、数据集、训练）
├── scripts/               # 命令行入口
├── experiments/           # 旧实现：Mask R-CNN / SMP（仅作对照）
├── tests/
├── weights/               # 本地权重（已 gitignore）
└── pyproject.toml
```

## 安装

依赖与虚拟环境由 [uv](https://docs.astral.sh/uv/) 管理。

```powershell
# 第一次需要先装 uv（Windows PowerShell）
irm https://astral.sh/uv/install.ps1 | iex

# 在仓库根目录
uv sync --group dev          # 创建 .venv/ 并安装项目 + 开发工具
```

`uv sync` 会读取 `pyproject.toml` 与 `uv.lock`。要运行 `experiments/` 下的旧
方法，加 `--extra experiments`。需要 GPU 版 PyTorch 时，先把 `pyproject.toml`
中 `[tool.uv].index-url` 那行注释打开，再重新 `uv sync`。

## 首次配置

```powershell
copy configs\paths.example.yaml configs\paths.yaml
# 编辑 configs/paths.yaml，把 raw_data_root / det_dataset_root / seg_dataset_root
# 改成本机数据所在路径
```

## 工作流

`uv run` 会在受管理的 .venv 中执行命令，无需手动激活：

```powershell
# 1. 由原始圆标注构建 YOLO 检测 + 分割数据集
uv run python scripts/build_dataset.py

# 2. 训练检测模型
uv run python scripts/train_det.py --epochs 100 --batch 16

# 3. 训练分割模型
uv run python scripts/train_seg.py --epochs 100 --batch 16

# 4. 导出 ONNX
uv run python scripts/export_onnx.py runs/detect/circle_det/weights/best.pt
uv run python scripts/export_onnx.py runs/segment/circle_det_seg/weights/best.pt

# 5. 端到端推理 + 亚像素圆拟合
uv run python scripts/predict.py `
    --det-weights weights/det0623.onnx `
    --seg-weights weights/seg0623.onnx `
    --source path/to/images `
    --out-dir out
```

每个脚本都支持 `--help`。配置优先级：CLI 参数 > `configs/paths.yaml`
或 `configs/train.yaml` > `configs/paths.example.yaml`（兜底）。`src/` 内不
出现任何硬编码路径。

## 常用 uv 命令

```powershell
uv add <pkg>                 # 新增运行时依赖（同时更新 uv.lock）
uv add --group dev <pkg>     # 新增开发工具
uv lock --upgrade            # 升级锁文件到最新兼容版本
uv sync                      # 让 .venv/ 与 uv.lock 保持一致
uv run pytest                # 跑测试
uv run ruff check src tests  # 跑 lint
```

## 库的程序化用法

```python
from circle_det_seg.inference import CirclePipeline

pipe = CirclePipeline("weights/det.onnx", "weights/seg.onnx")
for c in pipe.predict("image.png"):
    print(c.x, c.y, c.r, c.sigma)
```

## 测试

```powershell
uv run pytest
```

## 旧方法对照（experiments/）

`experiments/` 下保留了 Mask R-CNN 与 segmentation_models_pytorch DeepLabV3+
的实现，仅供对照参考，不接入主流水线。详见 `experiments/README.md`。安装额外
依赖：

```powershell
uv sync --extra experiments
```
