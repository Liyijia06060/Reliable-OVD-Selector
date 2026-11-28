#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def fnum(x, default=0.0):
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return default
    except Exception:
        return default


def get_xyxy(rec):
    b = rec.get("bbox_xyxy")
    if isinstance(b, list) and len(b) == 4:
        return [float(v) for v in b]
    b = rec.get("bbox")
    if isinstance(b, list) and len(b) == 4:
        x, y, w, h = [float(v) for v in b]
        return [x, y, x + max(0.0, w), y + max(0.0, h)]
    return [0.0, 0.0, 1.0, 1.0]


def nms_xyxy_np(boxes_xyxy, scores, iou_thr):
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=np.int64)

    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescored_jsonl", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--score_field", default="final_score_v15_B5")
    ap.add_argument("--candidate_pool", default="pre_nms_keep", choices=["pre_nms_keep", "all"])
    ap.add_argument("--nms_iou", type=float, default=0.6)
    ap.add_argument("--topdets", type=int, default=100)
    args = ap.parse_args()

    by_img = defaultdict(list)

    for rec in iter_jsonl(args.rescored_jsonl):
        if args.candidate_pool == "pre_nms_keep" and not bool(rec.get("pre_nms_keep", False)):
            continue

        score_new = fnum(rec.get(args.score_field), 0.0)

        out = {
            "image_id": int(rec["image_id"]),
            "label": rec.get("label", ""),
            "label_id": int(rec.get("label_id", -1)),
            "bbox": rec.get("bbox", [0.0, 0.0, 1.0, 1.0]),

            # IMPORTANT:
            # COCO eval uses this score for ranking.
            "score": float(score_new),

            # Keep old score for diagnosis.
            "raw_score": fnum(rec.get("raw_score", rec.get("score")), 0.0),
            "score_source": str(args.score_field),

            "objectness": fnum(rec.get("objectness"), 0.0),
            "clip_p1": fnum(rec.get("clip_p1"), 0.0),
            "p1": fnum(rec.get("p1"), 0.0),
            "score_geo": fnum(rec.get("score_geo"), 0.0),

            "open_top1_logit": fnum(rec.get("open_top1_logit"), 0.0),
            "open_comp_logit": fnum(rec.get("open_comp_logit"), 0.0),
            "margin_open_logit": fnum(rec.get("margin_open_logit"), 0.0),

            "coco80_id": int(rec.get("coco80_id", -1)),
            "coco80_name": rec.get("coco80_name", ""),
            "coco80_pmax": fnum(rec.get("coco80_pmax"), 0.0),
            "margin80": fnum(rec.get("margin80"), 0.0),
            "gate_score80": fnum(rec.get("gate_score80"), 0.0),

            "neg_max_logit": rec.get("neg_max_logit"),
            "neg_margin_logit": rec.get("neg_margin_logit"),
            "size": rec.get("size", ""),

            "final_score_v15": float(score_new),
            "final_score_v15_field": str(args.score_field),
            "improvement_action_v15": rec.get("improvement_action_v15", ""),
        }

        out["_xyxy"] = get_xyxy(rec)
        by_img[int(rec["image_id"])].append(out)

    final = []
    for image_id, rows in by_img.items():
        rows = sorted(rows, key=lambda r: fnum(r.get("score"), 0.0), reverse=True)

        if len(rows) > 1:
            boxes = [r["_xyxy"] for r in rows]
            scores = [r["score"] for r in rows]
            keep = nms_xyxy_np(boxes, scores, args.nms_iou)
            rows = [rows[int(i)] for i in keep.tolist()]

        rows = rows[:max(1, int(args.topdets))]

        for r in rows:
            r.pop("_xyxy", None)
            final.append(r)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False)

    print("[DONE] wrote", args.out_json)
    print("[DONE] n_predictions", len(final))
    print("[DONE] n_images", len(by_img))
    print("[DONE] score_field", args.score_field)
    print("[DONE] candidate_pool", args.candidate_pool)


if __name__ == "__main__":
    main()
