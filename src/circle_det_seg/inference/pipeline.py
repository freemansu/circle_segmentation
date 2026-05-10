"""端到端的圆检测 + 圆分割推理流水线。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO


ImageInput = Union[str, os.PathLike, np.ndarray]


@dataclass
class Detection:
    """单个圆的检测结果。

    - ``bbox``：原图像素坐标系下的 ``(x1, y1, x2, y2)``。
    - ``score``：检测模型给出的置信度。
    - ``mask``：与 ``bbox`` 区域同尺寸的二值掩膜（``uint8``，0/255）；
      没有跑分割模型或分割模型没有命中时为 ``None``。
    """

    bbox: tuple
    score: float
    mask: Optional[np.ndarray] = None


class CirclePipeline:
    """两阶段 YOLO 流水线：检测模型在整图上定位每个圆的 ROI，分割模型在
    ROI 内输出二值圆掩膜。下游再如何用 mask（拟合圆、取轮廓、计算面积等）
    由调用方自行决定。"""

    def __init__(
        self,
        det_weights: str | os.PathLike,
        seg_weights: str | os.PathLike,
        mask_threshold: float = 0.5,
        device: str | None = None,
    ) -> None:
        self.det_model = YOLO(str(det_weights))
        self.seg_model = YOLO(str(seg_weights))
        self.mask_threshold = mask_threshold
        self.device = device

    def _read(self, image: ImageInput) -> np.ndarray:
        if isinstance(image, np.ndarray):
            return image
        img = cv2.imread(str(image))
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image}")
        return img

    def predict(self, image: ImageInput) -> List[Detection]:
        img = self._read(image)
        det_results = self.det_model.predict(source=img, device=self.device, verbose=False)

        detections: List[Detection] = []
        for det in det_results:
            if det.boxes is None or len(det.boxes) == 0:
                continue
            for box in det.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy.cpu().numpy()[0])
                score = float(box.conf.cpu().numpy()[0])
                roi = img[y1:y2, x1:x2]
                mask = self._mask_for_roi(roi)
                detections.append(
                    Detection(bbox=(x1, y1, x2, y2), score=score, mask=mask)
                )
        return detections

    def _mask_for_roi(self, roi: np.ndarray) -> Optional[np.ndarray]:
        """在 ``roi`` 上跑分割模型，返回二值掩膜（与 roi 同尺寸）；命中失败返回 ``None``。"""
        seg_results = self.seg_model.predict(source=roi, device=self.device, verbose=False)
        for seg in seg_results:
            if seg.masks is None:
                continue
            masks = seg.masks.data.cpu().numpy()
            if masks.size == 0:
                continue
            binary = (masks[0] > self.mask_threshold).astype(np.uint8) * 255
            # ultralytics 返回的 mask 可能不是原 roi 尺寸，统一 resize 回去
            if binary.shape != roi.shape[:2]:
                binary = cv2.resize(
                    binary, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            return binary
        return None

    def annotate(self, image: ImageInput, out_path: str | os.PathLike) -> Path:
        """跑一遍 ``predict`` 并把每个检测的 bbox + mask 叠到图上保存到 ``out_path``。"""
        img = self._read(image).copy()
        for d in self.predict(img):
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
            if d.mask is not None:
                overlay = img[y1:y2, x1:x2]
                red = np.zeros_like(overlay)
                red[..., 2] = 255
                m = (d.mask > 0)[..., None]
                overlay[:] = np.where(m, (overlay * 0.5 + red * 0.5).astype(np.uint8), overlay)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return out_path
