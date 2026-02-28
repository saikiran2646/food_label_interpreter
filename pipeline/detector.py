# pipeline/detector.py
from __future__ import annotations
from typing import List, Optional
import numpy as np
import cv2

from pipeline.config import (
    YOLO_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    DEVICE,
    assert_config_ok,
)

def _load_model():
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise ImportError("[detector] ultralytics not installed. Try: pip install ultralytics") from e
    return YOLO(str(YOLO_MODEL_PATH))

def _expand_box(xyxy, img_shape, pad_ratio: float = 0.06, pad_bottom_extra: float = 0.12) -> List[int]:
    h, w = img_shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    bw = x2 - x1; bh = y2 - y1
    x1 = max(0, int(x1 - bw * pad_ratio))
    y1 = max(0, int(y1 - bh * pad_ratio))
    x2 = min(w - 1, int(x2 + bw * pad_ratio))
    y2 = min(h - 1, int(y2 + bh * (pad_ratio + pad_bottom_extra)))
    return [x1, y1, x2, y2]

def _union_boxes(boxes: List[List[float]]) -> List[float]:
    xs1 = [b[0] for b in boxes]; ys1 = [b[1] for b in boxes]
    xs2 = [b[2] for b in boxes]; ys2 = [b[3] for b in boxes]
    return [min(xs1), min(ys1), max(xs2), max(ys2)]


def detect_ingredient_box(image_path: str) -> Optional[List[int]]:
    """
    Detect nutrition/ingredient panel and return [x1,y1,x2,y2].
    1) YOLO multi-pass
    2) OpenCV rectangle fallback
    3) Full-image fallback
    """
    # only fatal for real config errors
    assert_config_ok()

    model = _load_model()
    conf_base = max(0.05, min(0.40, float(CONFIDENCE_THRESHOLD)))
    iou_base  = max(0.40, float(IOU_THRESHOLD))
    device    = str(DEVICE) if DEVICE else "cpu"

    yolo_passes = [
        (1280, conf_base,               iou_base,           5),
        (1536, max(0.12, conf_base*0.8), max(0.50, iou_base), 10),
        (1024, 0.10,                    max(0.40, iou_base), 12),
    ]

    for imgsz, conf, iou, max_det in yolo_passes:
        try:
            results = model.predict(
                source=image_path, imgsz=imgsz, conf=conf, iou=iou,
                agnostic_nms=True, max_det=max_det, verbose=False, device=device
            )
        except Exception:
            results = None

        if not results or len(results[0].boxes) == 0:
            continue

        det = results[0]
        xyxy = det.boxes.xyxy.cpu().numpy()
        if xyxy.size == 0:
            continue

        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        order = np.argsort(-areas)
        picked = [xyxy[i].tolist() for i in order[: min(3, len(order))]]
        merged = _union_boxes(picked)
        return _expand_box(merged, det.orig_img.shape)

    # OpenCV fallback
    box = _opencv_panel_fallback(image_path)
    if box is not None:
        return box

    # Full-image fallback (never return None if image is readable)
    img = cv2.imread(str(image_path))
    if img is not None and img.size > 0:
        h, w = img.shape[:2]
        return [0, 0, w - 1, h - 1]

    return None
