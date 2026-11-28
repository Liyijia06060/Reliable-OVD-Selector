import numpy as np
import torch


def _setup_torch_safe_globals():
    try:
        from torch.serialization import add_safe_globals
        import ultralytics.nn.tasks as _ut

        allowed = [
            getattr(_ut, n, None)
            for n in (
                "DetectionModel",
                "ClassificationModel",
                "SegmentationModel",
                "PoseModel",
                "RTDETRDetectionModel",
                "YOLOv10DetectionModel",
            )
        ]
        allowed = [c for c in allowed if c] + [torch.nn.Sequential]
        add_safe_globals(allowed)
    except Exception:
        pass


def get_proposals(img_bgr, yolo, device_idx=None, conf_thr=0.001, iou_nms=0.70, max_boxes=300, min_wh=0):
    pred = yolo.predict(
        img_bgr,
        conf=conf_thr,
        iou=iou_nms,
        max_det=int(max_boxes),
        verbose=False,
        device=device_idx if device_idx is not None else None,
    )[0]
    if pred.boxes is None or pred.boxes.xyxy.numel() == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    boxes = pred.boxes.xyxy.detach().cpu()
    scores = pred.boxes.conf.detach().cpu()
    if hasattr(pred.boxes, "cls") and pred.boxes.cls is not None:
        cls = pred.boxes.cls.detach().cpu().to(torch.long).view(-1)
    else:
        cls = torch.zeros_like(scores, dtype=torch.long)

    if min_wh > 0:
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        k = (w >= min_wh) & (h >= min_wh)
        boxes = boxes[k]
        scores = scores[k]
        cls = cls[k]

    if boxes.shape[0] > max_boxes:
        o = torch.argsort(scores, descending=True)[:max_boxes]
        boxes = boxes[o]
        scores = scores[o]
        cls = cls[o]

    return boxes.numpy().astype(np.float32), scores.numpy().astype(np.float32), cls.numpy().astype(np.int64)
