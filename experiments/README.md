# 实验目录（experiments/）

本目录保留了圆分割任务的另外两种实现，仅作为对照参考保留，**不**接入
`src/circle_det_seg/` 下的主 YOLOv8 流水线，也不会被主包导入。

## 子目录

- `maskrcnn/` — 基于 torchvision 的 Mask R-CNN 训练与评估。使用 `maskrcnn_dataset.py`
  生成的自定义 JSON 标注格式。
- `smp/` — 基于 `segmentation_models_pytorch` 的 DeepLabV3+，在裁剪后的 ROI 上做
  分割。使用 `segmentation_dataset.py` 生成的像素级 mask。

## 运行说明

这些脚本是重构之前的版本，里面仍然保留了硬编码绝对路径（`D:/circle_data/...`）。
跑之前请先编辑文件顶部的路径，或者把它们当作历史参考代码看。

在仓库根目录安装额外依赖：

```powershell
uv sync --extra experiments
```
