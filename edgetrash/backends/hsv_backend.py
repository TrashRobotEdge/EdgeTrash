"""Classical baseline: red colour mask -> contours -> boxes. No model file.

Thresholds come from backend_opts of hsv-red in models/manifest.yaml:
- ranges: (h, s, v low, h, s, v high) pairs. OpenCV hue is 0-180 and red wraps around 0, hence two.
- min_area: contours smaller than this (px) are noise.
"""

import cv2
import numpy as np


class Backend:
    # Detector.preprocess hands us an HSV image for the hsv head and never reads dtype, so only layout is informative
    layout, dtype = "hsv", "uint8"

    def __init__(self, path, ranges, min_area: int):  # path: unused, every backend is built as Backend(path, **backend_opts)
        self.ranges = [(np.array(r[:3]), np.array(r[3:])) for r in ranges]
        self.min_area = min_area

    def infer(self, hsv):
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.min_area]
        boxes = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=np.float32).reshape(-1, 4)
        return boxes, np.ones(len(boxes), dtype=np.float32), np.zeros(len(boxes), dtype=int)

    def info(self):
        return {"runtime": "opencv", "version": cv2.__version__, "min_area": self.min_area}
