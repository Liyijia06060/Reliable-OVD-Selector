"""COCO API evaluation, including empty predictions and every GT image."""

from copy import deepcopy
import numpy as np


def evaluate(predictions, gt_path):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(gt_path))
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {
            "images": deepcopy(gt.dataset["images"]),
            "categories": deepcopy(gt.dataset["categories"]),
            "annotations": [],
        }
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(gt.getImgIds())
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    return {k: float(v) if np.isfinite(v) else None for k, v in zip(keys, ev.stats)}
