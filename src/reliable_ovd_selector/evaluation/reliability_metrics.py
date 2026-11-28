"""Paper equations 30–35; duplicates are not unsupported semantic naming."""

from collections import Counter, defaultdict
from ..support.geometry import iou_xywh


def outcomes(predictions, gt, iou_threshold=0.5):
    images = {int(i["id"]) for i in gt["images"]}
    categories = {int(c["id"]) for c in gt["categories"]}
    by_gt, by_pred = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if not a.get("iscrowd", 0):
            by_gt[int(a["image_id"])].append(a)
    for p in predictions:
        if int(p["image_id"]) not in images or int(p["category_id"]) not in categories:
            raise ValueError("Prediction outside evaluation image/category space")
        by_pred[int(p["image_id"])].append(p)
    records = []
    for iid, rows in by_pred.items():
        gts = by_gt[iid]
        used = set()
        for p in sorted(rows, key=lambda p: float(p["score"]), reverse=True):
            overlaps = [iou_xywh(p["bbox"], g["bbox"]) for g in gts]
            same = [j for j, g in enumerate(gts) if int(g["category_id"]) == int(p["category_id"])]
            unused = [j for j in same if j not in used]
            best = max(unused, key=lambda j: overlaps[j], default=None)
            if best is not None and overlaps[best] >= iou_threshold:
                used.add(best)
                outcome = "TP"
            elif max((overlaps[j] for j in same), default=0) >= iou_threshold:
                outcome = "DUP"
            elif max(overlaps, default=0) >= iou_threshold:
                outcome = "MC"
            else:
                outcome = "HAL"
            records.append({**p, "outcome": outcome})
    c = Counter(r["outcome"] for r in records)
    n = len(records)
    ni = len(images)
    metrics = {k: c[k] for k in ("TP", "DUP", "MC", "HAL")}
    metrics.update(
        num_preds=n,
        num_images=ni,
        UNR=(c["MC"] + c["HAL"]) / n if n else 0,
        HOR=c["HAL"] / n if n else 0,
        FPPI=c["HAL"] / ni if ni else 0,
        PredPerImage=n / ni if ni else 0,
        precision_tp=c["TP"] / n if n else 0,
    )
    return metrics, records
