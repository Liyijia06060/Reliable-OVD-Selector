import cv2
import numpy as np
import torch


def infer_clip_size(arch: str) -> int:
    a = arch.lower()
    if "336" in a:
        return 336
    if "384" in a:
        return 384
    return 224


_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)

_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def _crop_resize_cv2_rgb(bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1 = max(0, min(int(x1), w - 1))
    x2 = max(0, min(int(x2), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        roi = bgr[max(0, y1) : max(1, y1 + 1), max(0, x1) : max(1, x1 + 1)]
    else:
        roi = bgr[y1:y2, x1:x2]
    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return rgb


def _preprocess_full_cv2_rgb(bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = float(size) / min(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top = max(0, (nh - size) // 2)
    left = max(0, (nw - size) // 2)
    crop = resized[top : top + size, left : left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return rgb


def _expand_xyxy(x1, y1, x2, y2, expand, W, H):
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = (x2 - x1) * (1.0 + 2.0 * expand)
    h = (y2 - y1) * (1.0 + 2.0 * expand)
    nx1 = max(0.0, cx - 0.5 * w)
    ny1 = max(0.0, cy - 0.5 * h)
    nx2 = min(float(W - 1), cx + 0.5 * w)
    ny2 = min(float(H - 1), cy + 0.5 * h)
    return int(nx1), int(ny1), int(nx2), int(ny2)


def _to_tensor_and_normalize(batch_rgb_uint8: np.ndarray, device, dtype, MEAN, STD) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(batch_rgb_uint8)).permute(0, 3, 1, 2)
    if t.dtype != torch.uint8:
        t = t.to(torch.uint8)
    if device.type == "cuda":
        t = t.pin_memory()
    t = t.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
    t = t.div_(255.0)
    t = (t - MEAN) / STD
    return t
