"""End-to-end circle detection + segmentation + sub-pixel fitting pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np
from ultralytics import YOLO

from circle_seg.postproc.circle_fit import fit_circle_taubin


ImageInput = Union[str, os.PathLike, np.ndarray]


@dataclass
class DetectedCircle:
    x: float
    y: float
    r: float
    sigma: float
    bbox: tuple  # (x1, y1, x2, y2) in source image pixel coords


class CirclePipeline:
    """Two-stage YOLO pipeline: full-image detector finds ROIs, segmentation
    model produces a circle mask in each ROI, Taubin fit recovers sub-pixel
    center and radius."""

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
            raise FileNotFoundError(f"could not read image: {image}")
        return img

    def predict(self, image: ImageInput) -> List[DetectedCircle]:
        img = self._read(image)
        det_results = self.det_model.predict(source=img, device=self.device, verbose=False)

        circles: List[DetectedCircle] = []
        for det in det_results:
            if det.boxes is None or len(det.boxes) == 0:
                continue
            for box in det.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy.cpu().numpy()[0])
                roi = img[y1:y2, x1:x2]
                circle = self._fit_in_roi(roi, x1, y1)
                if circle is not None:
                    circles.append(circle)
        return circles

    def _fit_in_roi(self, roi: np.ndarray, ox: int, oy: int) -> DetectedCircle | None:
        seg_results = self.seg_model.predict(source=roi, device=self.device, verbose=False)
        for seg in seg_results:
            if seg.masks is None:
                continue
            masks = seg.masks.data.cpu().numpy()
            if masks.size == 0:
                continue
            binary = (masks[0] > self.mask_threshold).astype(np.uint8) * 255
            try:
                xc, yc, r, sigma = fit_circle_taubin(binary)
            except ValueError:
                continue
            return DetectedCircle(
                x=xc + ox,
                y=yc + oy,
                r=r,
                sigma=sigma,
                bbox=(ox, oy, ox + roi.shape[1], oy + roi.shape[0]),
            )
        return None

    def annotate(self, image: ImageInput, out_path: str | os.PathLike) -> Path:
        """Run prediction and save an annotated copy with circles drawn."""
        img = self._read(image).copy()
        for c in self.predict(img):
            cv2.circle(img, (int(round(c.x)), int(round(c.y))), int(round(c.r)), (0, 0, 255), 1)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return out_path
