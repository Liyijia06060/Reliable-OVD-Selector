"""Acceptance and category-wise NMS preserve upstream ranking scores."""

from collections import defaultdict
from ..support.geometry import iou_xywh
from ..candidates.schema import category_id, upstream_score, validate


def postprocess(rows, nms_iou=0.60, max_detections=100, grouping="category"):
    if not 0 <= nms_iou <= 1 or max_detections < 1:
        raise ValueError("Invalid NMS or Top-K configuration")
    if grouping not in {"category", "open", "agnostic"}:
        raise ValueError("Unknown NMS grouping")
    by_group = defaultdict(list)
    for row in rows:
        validate(row)
        r = dict(row)
        r["score"] = upstream_score(row)
        key = category_id(r) if grouping == "category" else str(r.get("open_label", r.get("label", "")))
        if grouping == "category" and key is None:
            continue
        if grouping == "category":
            r["category_id"] = key
        if grouping == "agnostic":
            key = "*"
        by_group[(int(r["image_id"]), key)].append(r)
    per_image = defaultdict(list)
    for (iid, _), candidates in by_group.items():
        keep = []
        for r in sorted(candidates, key=lambda x: x["score"], reverse=True):
            if all(iou_xywh(r["bbox"], prev["bbox"]) <= nms_iou for prev in keep):
                keep.append(r)
        per_image[iid].extend(keep)
    return [
        r
        for iid in sorted(per_image)
        for r in sorted(per_image[iid], key=lambda x: x["score"], reverse=True)[:max_detections]
    ]


def select(rows, threshold=0.70, nms_iou=0.60, max_detections=100, grouping="category"):
    if not 0 <= threshold <= 1:
        raise ValueError("Support threshold must be in [0,1]")
    accepted = [r for r in rows if float(r["support_score"]) >= threshold]
    final = postprocess(accepted, nms_iou, max_detections, grouping)
    return final, {
        "candidates": len(rows),
        "accepted": len(accepted),
        "abstained": len(rows) - len(accepted),
        "final_predictions": len(final),
        "threshold": threshold,
        "ranking_score": "upstream_score",
    }
