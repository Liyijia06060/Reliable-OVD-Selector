import numpy as np


def nms_xyxy_np(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=np.int64)
    if scores is None or len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)

    x1 = boxes_xyxy[:, 0].astype(np.float32)
    y1 = boxes_xyxy[:, 1].astype(np.float32)
    x2 = boxes_xyxy[:, 2].astype(np.float32)
    y2 = boxes_xyxy[:, 3].astype(np.float32)

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1].astype(np.int64)

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]

        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)

        inds = np.where(iou <= float(iou_thr))[0]
        order = rest[inds]

    return np.array(keep, dtype=np.int64)


def _size_bucket(area_px: float) -> str:
    if area_px < 32.0 * 32.0:
        return "s"
    if area_px < 96.0 * 96.0:
        return "m"
    return "l"


def _finite_float(x):
    if x is None:
        return None
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return None
    except Exception:
        return None
