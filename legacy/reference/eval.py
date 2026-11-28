#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval.py

Evaluate aligned final predictions and optionally label / analyze support pools.

This version is aligned with the paper blueprint:
1) main detection metrics use standard COCO AP@[.50:.95]
2) naming-risk analysis uses IoU-thresholded TP / DUP / MC / HAL outcomes
3) support_pool labeling produces trainable candidate-level support supervision
4) calibration / selective-prediction analysis is reported on support-target rows

GPU-oriented rewrite:
- IoU matrix computation is vectorized with torch
- greedy prediction matching keeps original semantics, but GT scans move to GPU
- support_pool labeling is grouped by image and vectorized on GPU
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def log(msg: str) -> None:
    print(msg, flush=True)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path or not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
def save_launch_meta(out_dir: str, args: argparse.Namespace) -> None:
    launch_cmd = str(getattr(args, "launch_cmd", "") or "").strip()
    if not launch_cmd:
        launch_cmd = " ".join([sys.executable] + sys.argv)

    data = {
        "launch_cmd": launch_cmd,
        "argv": sys.argv,
        "python_exe": sys.executable,
        "cwd": os.getcwd(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(str(Path(out_dir) / "eval_launch_meta.json"), data)



def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if float(b) != 0 else 0.0


def xywh_to_xyxy(box: Sequence[float]) -> List[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    xx1 = max(ax1, bx1)
    yy1 = max(ay1, by1)
    xx2 = min(ax2, bx2)
    yy2 = min(ay2, by2)
    iw = max(0.0, xx2 - xx1)
    ih = max(0.0, yy2 - yy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def resolve_device(device: str) -> torch.device:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


@torch.inference_mode()
def box_iou_xyxy_t(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32, device=boxes1.device)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0))[:, None]
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0))[None, :]
    union = area1 + area2 - inter
    return inter / union.clamp(min=1e-8)


def get_rank_field(row: Dict[str, Any], field: str) -> float:
    if field == "score":
        return safe_float(row.get("score", 0.0))
    if field == "rank_score":
        return safe_float(row.get("rank_score", row.get("score", 0.0)))
    if field == "objectness":
        return safe_float(row.get("objectness", row.get("score", 0.0)))
    if field == "clip_p1":
        return safe_float(row.get("clip_p1", row.get("score", 0.0)))
    if field == "score_base":
        return safe_float(row.get("score_base", row.get("score", 0.0)))
    if field == "coco80_pmax":
        return safe_float(row.get("coco80_pmax", row.get("score", 0.0)))
    if field == "support_prob":
        return safe_float(row.get("support_prob", row.get("score", 0.0)))
    if field == "score_geo":
        return math.sqrt(max(0.0, safe_float(row.get("score_base", 0.0))))
    return safe_float(row.get(field, row.get("score", 0.0)))


def quantile_edges(values: List[float], bins: int) -> List[float]:
    if not values:
        return [0.0, 1.0]
    arr = np.asarray(values, dtype=np.float32)
    qs = np.linspace(0, 1, bins + 1)
    edges = np.quantile(arr, qs).tolist()
    for i in range(1, len(edges)):
        if edges[i] < edges[i - 1]:
            edges[i] = edges[i - 1]
    return edges


def assign_bin(value: float, edges: List[float]) -> int:
    if len(edges) < 2:
        return 0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            if value >= lo and value <= hi:
                return i
        if value >= lo and value < hi:
            return i
    return len(edges) - 2


def load_gt_index(gt_json: Dict[str, Any]):
    gt_by_img = defaultdict(list)
    img_ids = set()
    for im in gt_json.get("images", []):
        img_ids.add(int(im["id"]))

    cat_name = {int(c["id"]): c["name"] for c in gt_json.get("categories", [])}

    for ann in gt_json.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        img_id = int(ann["image_id"])
        gt_by_img[img_id].append(
            {
                "ann_id": int(ann["id"]),
                "category_id": int(ann["category_id"]),
                "category_name": cat_name[int(ann["category_id"])] if int(ann["category_id"]) in cat_name else str(ann["category_id"]),
                "bbox": [float(v) for v in ann["bbox"]],
                "xyxy": xywh_to_xyxy(ann["bbox"]),
                "area": float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])),
            }
        )
    return gt_by_img, cat_name, img_ids


def greedy_pred_records(
    preds: List[Dict[str, Any]],
    gt_by_img: Dict[int, List[Dict[str, Any]]],
    cat_name_map: Dict[int, str],
    iou_thr: float,
    device: str = "cuda:0",
) -> List[Dict[str, Any]]:
    by_img = defaultdict(list)
    for p in preds:
        by_img[int(p["image_id"])].append(p)

    torch_device = resolve_device(device)
    records: List[Dict[str, Any]] = []

    for image_id, rows in by_img.items():
        rows = sorted(rows, key=lambda x: safe_float(x.get("score", 0.0)), reverse=True)
        gts = gt_by_img.get(image_id, [])

        if len(rows) == 0:
            continue

        if len(gts) == 0:
            for rank, row in enumerate(rows):
                pc = int(row["category_id"])
                pscore = safe_float(row.get("score", 0.0))
                rec = dict(row)
                rec.update(
                    {
                        "image_id": image_id,
                        "rank": rank,
                        "category_id": pc,
                        "category_name": cat_name_map.get(pc, row.get("category_name", str(pc))),
                        "score": pscore,
                        "score_base": safe_float(row.get("score_base", pscore)),
                        "rank_score": safe_float(row.get("rank_score", pscore)),
                        "objectness": safe_float(row.get("objectness", pscore)),
                        "clip_p1": safe_float(row.get("clip_p1", pscore)),
                        "coco80_pmax": safe_float(row.get("coco80_pmax", pscore)),
                        "support_prob": row.get("support_prob"),
                        "outcome": "HAL",
                        "best_same_iou": 0.0,
                        "best_any_iou": 0.0,
                        "best_any_category": None,
                        "open_label": row.get("open_label", row.get("category_name", row.get("label", ""))),
                        "align_method": row.get("align_method", ""),
                        "area_ratio": safe_float(row.get("area_ratio", 0.0)),
                        "small_mask": int(row.get("small_mask", 0)),
                    }
                )
                records.append(rec)
            continue

        pred_boxes = torch.tensor([xywh_to_xyxy(r["bbox"]) for r in rows], dtype=torch.float32, device=torch_device)
        pred_cats = torch.tensor([int(r["category_id"]) for r in rows], dtype=torch.long, device=torch_device)
        gt_boxes = torch.tensor([g["xyxy"] for g in gts], dtype=torch.float32, device=torch_device)
        gt_cats = torch.tensor([int(g["category_id"]) for g in gts], dtype=torch.long, device=torch_device)

        ious = box_iou_xyxy_t(pred_boxes, gt_boxes)  # [P, G]
        any_best_iou, any_best_idx = torch.max(ious, dim=1)

        same_mask_full = pred_cats[:, None].eq(gt_cats[None, :])
        same_ious_full = ious.masked_fill(~same_mask_full, -1.0)
        same_any_iou, same_any_idx = torch.max(same_ious_full, dim=1)

        used_same = torch.zeros((len(gts),), dtype=torch.bool, device=torch_device)

        for rank, row in enumerate(rows):
            pb = pred_boxes[rank]
            pc = int(pred_cats[rank].item())
            pscore = safe_float(row.get("score", 0.0))

            # best any
            best_any_iou = float(any_best_iou[rank].item())
            best_any_ann = gts[int(any_best_idx[rank].item())] if best_any_iou > 0 else None

            # best same any
            if bool(same_mask_full[rank].any().item()):
                best_same_any_iou = max(0.0, float(same_any_iou[rank].item()))
                best_same_any_ann = gts[int(same_any_idx[rank].item())] if best_same_any_iou > 0 else None
            else:
                best_same_any_iou = 0.0
                best_same_any_ann = None

            # best same unused
            row_same_unused_mask = same_mask_full[rank] & (~used_same)
            if bool(row_same_unused_mask.any().item()):
                ious_same_unused = ious[rank].masked_fill(~row_same_unused_mask, -1.0)
                best_same_unused_iou_t, best_same_unused_idx_t = torch.max(ious_same_unused, dim=0)
                best_same_unused_iou = max(0.0, float(best_same_unused_iou_t.item()))
                best_same_unused_ann = gts[int(best_same_unused_idx_t.item())] if best_same_unused_iou > 0 else None
            else:
                best_same_unused_iou = 0.0
                best_same_unused_ann = None

            if best_same_unused_iou >= iou_thr and best_same_unused_ann is not None:
                outcome = "TP"
                used_same[int(best_same_unused_idx_t.item())] = True
                matched_cat = best_same_unused_ann["category_name"]
            elif best_same_any_iou >= iou_thr and best_same_any_ann is not None:
                outcome = "DUP"
                matched_cat = best_same_any_ann["category_name"]
            elif best_any_iou >= iou_thr and best_any_ann is not None:
                outcome = "MC"
                matched_cat = best_any_ann["category_name"]
            else:
                outcome = "HAL"
                matched_cat = None

            rec = dict(row)
            rec.update(
                {
                    "image_id": image_id,
                    "rank": rank,
                    "category_id": pc,
                    "category_name": cat_name_map.get(pc, row.get("category_name", str(pc))),
                    "score": pscore,
                    "score_base": safe_float(row.get("score_base", pscore)),
                    "rank_score": safe_float(row.get("rank_score", pscore)),
                    "objectness": safe_float(row.get("objectness", pscore)),
                    "clip_p1": safe_float(row.get("clip_p1", pscore)),
                    "coco80_pmax": safe_float(row.get("coco80_pmax", pscore)),
                    "support_prob": row.get("support_prob"),
                    "outcome": outcome,
                    "best_same_iou": round(float(best_same_any_iou), 6),
                    "best_any_iou": round(float(best_any_iou), 6),
                    "best_any_category": matched_cat,
                    "open_label": row.get("open_label", row.get("category_name", row.get("label", ""))),
                    "align_method": row.get("align_method", ""),
                    "area_ratio": safe_float(row.get("area_ratio", 0.0)),
                    "small_mask": int(row.get("small_mask", 0)),
                }
            )
            records.append(rec)

    return records


def summarize_outcomes(records: List[Dict[str, Any]], num_images: int) -> Dict[str, Any]:
    c = Counter([r["outcome"] for r in records])
    total = len(records)
    tp = c.get("TP", 0)
    dup = c.get("DUP", 0)
    mc = c.get("MC", 0)
    hal = c.get("HAL", 0)

    return {
        "num_preds": total,
        "TP": tp,
        "DUP": dup,
        "MC": mc,
        "HAL": hal,
        "precision_tp": round(safe_div(tp, total), 6),
        "dup_rate": round(safe_div(dup, total), 6),
        "UNR": round(safe_div(mc + hal, total), 6),
        "HOR": round(safe_div(hal, total), 6),
        "FPPI": round(safe_div(hal, num_images), 6),
        "MCPI": round(safe_div(mc, num_images), 6),
        "ErrPI": round(safe_div(mc + hal, num_images), 6),

        "PredPerImage": round(safe_div(total, num_images), 6),
    }


def build_bins(records: List[Dict[str, Any]], field: str, bins: int, num_images: int) -> List[Dict[str, Any]]:
    values = [get_rank_field(r, field) for r in records]
    edges = quantile_edges(values, bins)
    slots: List[List[Dict[str, Any]]] = [[] for _ in range(max(1, bins))]
    for r in records:
        idx = assign_bin(get_rank_field(r, field), edges)
        slots[idx].append(r)

    out = []
    for i, rows in enumerate(slots):
        c = Counter([r["outcome"] for r in rows])
        total = len(rows)
        out.append(
            {
                "bin": i,
                "field": field,
                "lo": round(float(edges[i]), 6),
                "hi": round(float(edges[i + 1]), 6),
                "n_pred": total,
                "TP": c.get("TP", 0),
                "DUP": c.get("DUP", 0),
                "MC": c.get("MC", 0),
                "HAL": c.get("HAL", 0),
                "UNR": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), total), 6),
                "HOR": round(safe_div(c.get("HAL", 0), total), 6),
                "FPPI": round(safe_div(c.get("HAL", 0), num_images), 6),
                "MCPI": round(safe_div(c.get("MC", 0), num_images), 6),
                "ErrPI": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), num_images), 6),

            }
        )
    return out


def build_curve(records: List[Dict[str, Any]], field: str, curve_n: int, num_images: int) -> List[Dict[str, Any]]:
    values = [get_rank_field(r, field) for r in records]
    if not values:
        return []
    qs = np.linspace(0, 1, curve_n)
    thrs = np.quantile(np.asarray(values, dtype=np.float32), qs).tolist()
    thrs = sorted(set(float(x) for x in thrs), reverse=True)

    out = []
    for thr in thrs:
        rows = [r for r in records if get_rank_field(r, field) >= thr]
        c = Counter([r["outcome"] for r in rows])
        total = len(rows)
        out.append(
            {
                "field": field,
                "thr": round(float(thr), 6),
                "n_pred": total,
                "coverage_vs_all_preds": round(safe_div(total, len(records)), 6),
                "TP": c.get("TP", 0),
                "DUP": c.get("DUP", 0),
                "MC": c.get("MC", 0),
                "HAL": c.get("HAL", 0),
                "UNR": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), total), 6),
                "HOR": round(safe_div(c.get("HAL", 0), total), 6),
                "FPPI": round(safe_div(c.get("HAL", 0), num_images), 6),
                "MCPI": round(safe_div(c.get("MC", 0), num_images), 6),
                "ErrPI": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), num_images), 6),

                "precision_tp": round(safe_div(c.get("TP", 0), total), 6),
            }
        )
    return out


def build_class_metrics(records: List[Dict[str, Any]], topk: int) -> List[Dict[str, Any]]:
    bucket: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = (int(r["category_id"]), str(r.get("category_name", r["category_id"])))
        bucket[key].append(r)

    rows = []
    for (cid, cname), vals in bucket.items():
        c = Counter([x["outcome"] for x in vals])
        total = len(vals)
        rows.append(
            {
                "category_id": cid,
                "category_name": cname,
                "n_pred": total,
                "TP": c.get("TP", 0),
                "DUP": c.get("DUP", 0),
                "MC": c.get("MC", 0),
                "HAL": c.get("HAL", 0),
                "UNR": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), total), 6),
                "HOR": round(safe_div(c.get("HAL", 0), total), 6),
                "precision_tp": round(safe_div(c.get("TP", 0), total), 6),
            }
        )
    rows = sorted(rows, key=lambda x: (-x["UNR"], -x["n_pred"]))
    return rows[:topk]


def build_slice_metrics(
    records: List[Dict[str, Any]],
    low_obj_thr: float,
    entropy_thr: float,
    same_mapped_ratio_thr: float,
) -> Dict[str, Any]:
    def summarize_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n_pred": 0}
        c = Counter([r["outcome"] for r in rows])
        total = len(rows)
        return {
            "n_pred": total,
            "TP": c.get("TP", 0),
            "DUP": c.get("DUP", 0),
            "MC": c.get("MC", 0),
            "HAL": c.get("HAL", 0),
            "UNR": round(safe_div(c.get("MC", 0) + c.get("HAL", 0), total), 6),
            "HOR": round(safe_div(c.get("HAL", 0), total), 6),
            "precision_tp": round(safe_div(c.get("TP", 0), total), 6),
        }

    small_rows = [r for r in records if int(r.get("small_mask", 0)) == 1 or safe_float(r.get("area_ratio", 0.0)) < 0.01]
    low_obj_rows = [r for r in records if safe_float(r.get("objectness", 0.0)) < low_obj_thr]
    sem_conf_rows = [
        r
        for r in records
        if (
            safe_float(r.get("open_topk_entropy", 0.0)) >= entropy_thr
            or (
                r.get("topk_same_mapped_ratio") is not None
                and safe_float(r.get("topk_same_mapped_ratio", 1.0)) < same_mapped_ratio_thr
                and safe_float(r.get("topk_unique_mapped_ids", 0.0)) >= 2
            )
        )
    ]

    return {
        "small_objects": summarize_subset(small_rows),
        "low_objectness": summarize_subset(low_obj_rows),
        "semantic_neighbor_confusion": summarize_subset(sem_conf_rows),
    }


def maybe_load_json(path: str) -> Any:
    if path and os.path.isfile(path):
        return read_json(path)
    return None


def run_cocoeval(gt_path: str, pred_path: str, single_iou_eval: float = -1.0) -> Dict[str, Any]:
    try:
        from pycocotools.coco import COCO  # type: ignore
        from pycocotools.cocoeval import COCOeval  # type: ignore
    except Exception:
        return {"available": False, "reason": "pycocotools not installed"}

    if not pred_path or not os.path.isfile(pred_path):
        return {"available": False, "reason": "prediction file missing"}

    preds = read_json(pred_path)
    if len(preds) == 0:
        return {"available": False, "reason": "empty predictions"}

    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(pred_path)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = coco_eval.stats.tolist()

    out = {
        "available": True,
        "AP@[.50:.95]": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APs": float(stats[3]),
        "APm": float(stats[4]),
        "APl": float(stats[5]),
        "AR1": float(stats[6]),
        "AR10": float(stats[7]),
        "AR100": float(stats[8]),
    }

    if single_iou_eval is not None and float(single_iou_eval) > 0:
        coco_eval_single = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval_single.params.iouThrs = np.array([float(single_iou_eval)], dtype=np.float32)
        coco_eval_single.evaluate()
        coco_eval_single.accumulate()
        coco_eval_single.summarize()
        stats_single = coco_eval_single.stats.tolist()
        out["single_iou_eval"] = {
            "iou_thr": float(single_iou_eval),
            "AP": float(stats_single[0]),
            "AP50_like": float(stats_single[1]) if len(stats_single) > 1 else float(stats_single[0]),
            "AP75_like": float(stats_single[2]) if len(stats_single) > 2 else None,
        }

    return out


def label_support_pool(
    pool_rows: List[Dict[str, Any]],
    gt_by_img: Dict[int, List[Dict[str, Any]]],
    cat_name_map: Dict[int, str],
    iou_thr: float,
    device: str = "cuda:0",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Non-greedy candidate support labeling.

    support_target = 1:
        aligned_category_id exists AND best same-class IoU >= thr

    support_target = 0:
        otherwise

    support_status:
        SUPPORTED
        SEMANTIC_MISMATCH
        BACKGROUND
        UNMAPPED_OVERLAP
        UNMAPPED_BACKGROUND
    """
    torch_device = resolve_device(device)
    out_rows: List[Dict[str, Any]] = []
    counter = Counter()

    by_img = defaultdict(list)
    for row in pool_rows:
        by_img[int(row["image_id"])].append(row)

    for image_id, rows in by_img.items():
        gts = gt_by_img.get(image_id, [])

        pred_boxes = torch.tensor(
            [xywh_to_xyxy(r.get("bbox", [0.0, 0.0, 1.0, 1.0])) if isinstance(r.get("bbox"), list) and len(r.get("bbox")) == 4 else [0.0, 0.0, 1.0, 1.0] for r in rows],
            dtype=torch.float32,
            device=torch_device,
        )
        aligned_cats_np = [
            int(r["aligned_category_id"]) if r.get("aligned_category_id") not in [None, "", "None"] else -1
            for r in rows
        ]
        aligned_cats = torch.tensor(aligned_cats_np, dtype=torch.long, device=torch_device)

        if len(gts) == 0:
            best_any_iou = torch.zeros((len(rows),), dtype=torch.float32, device=torch_device)
            best_any_idx = torch.full((len(rows),), -1, dtype=torch.long, device=torch_device)
            best_same_iou = torch.zeros((len(rows),), dtype=torch.float32, device=torch_device)
        else:
            gt_boxes = torch.tensor([g["xyxy"] for g in gts], dtype=torch.float32, device=torch_device)
            gt_cats = torch.tensor([int(g["category_id"]) for g in gts], dtype=torch.long, device=torch_device)
            ious = box_iou_xyxy_t(pred_boxes, gt_boxes)

            best_any_iou, best_any_idx = torch.max(ious, dim=1)

            same_mask = aligned_cats[:, None].eq(gt_cats[None, :]) & aligned_cats[:, None].ge(0)
            same_ious = ious.masked_fill(~same_mask, -1.0)
            best_same_iou, _ = torch.max(same_ious, dim=1)
            best_same_iou = torch.clamp(best_same_iou, min=0.0)

        for i, row in enumerate(rows):
            aligned_cat = None if aligned_cats_np[i] < 0 else int(aligned_cats_np[i])

            best_any_iou_i = float(best_any_iou[i].item())
            best_same_iou_i = float(best_same_iou[i].item())
            best_any_cat = None
            if len(gts) > 0 and int(best_any_idx[i].item()) >= 0 and best_any_iou_i > 0:
                best_any_cat = int(gts[int(best_any_idx[i].item())]["category_id"])

            if aligned_cat is None:
                support_target = 0
                support_trainable = 0
                support_status = "UNMAPPED_OVERLAP" if best_any_iou_i >= iou_thr else "UNMAPPED_BACKGROUND"
            else:
                support_trainable = 1
                if best_same_iou_i >= iou_thr:
                    support_target = 1
                    support_status = "SUPPORTED"
                elif best_any_iou_i >= iou_thr:
                    support_target = 0
                    support_status = "SEMANTIC_MISMATCH"
                else:
                    support_target = 0
                    support_status = "BACKGROUND"

            out = dict(row)
            out.update(
                {
                    "support_target": int(support_target),
                    "support_trainable": int(support_trainable),
                    "support_status": support_status,
                    "best_same_iou": round(float(best_same_iou_i), 6),
                    "best_any_iou": round(float(best_any_iou_i), 6),
                    "best_any_category_id": int(best_any_cat) if best_any_cat is not None else None,
                    "best_any_category_name": cat_name_map.get(int(best_any_cat), None) if best_any_cat is not None else None,
                }
            )
            out_rows.append(out)
            counter[support_status] += 1

    stats = {
        "total_support_rows": len(out_rows),
        "support_target_pos": int(sum(x["support_target"] for x in out_rows)),
        "support_target_neg": int(len(out_rows) - sum(x["support_target"] for x in out_rows)),
        "support_status_count": dict(counter),
    }
    return out_rows, stats


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)
    ranks = np.zeros(len(scores), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def auc_roc_binary(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y_true = y_true.astype(np.int32)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores.astype(np.float64))
    sum_pos = float(ranks[y_true == 1].sum())
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def average_precision_binary(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y_true = y_true.astype(np.int32)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(n_pos, 1)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = np.sum((recall - recall_prev) * precision)
    return float(ap)


def brier_score_binary(y_true: np.ndarray, probs: np.ndarray) -> float:
    probs = np.clip(probs.astype(np.float64), 0.0, 1.0)
    return float(np.mean((probs - y_true.astype(np.float64)) ** 2))


def ece_binary(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    probs = np.clip(probs.astype(np.float64), 0.0, 1.0)
    y_true = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (float(mask.mean()) * abs(acc - conf))
    return float(ece)


def reliability_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> List[Dict[str, Any]]:
    probs = np.clip(probs.astype(np.float64), 0.0, 1.0)
    y_true = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count == 0:
            out.append({"bin": i, "lo": float(lo), "hi": float(hi), "count": 0, "acc": None, "conf": None})
            continue
        out.append(
            {
                "bin": i,
                "lo": float(lo),
                "hi": float(hi),
                "count": count,
                "acc": float(np.mean(y_true[mask])),
                "conf": float(np.mean(probs[mask])),
            }
        )
    return out


def risk_coverage_curve_binary(rows: List[Dict[str, Any]], score_field: str, label_field: str, curve_n: int) -> List[Dict[str, Any]]:
    vals = [safe_float(r.get(score_field, 0.0)) for r in rows if r.get(score_field) is not None]
    if not vals:
        return []
    arr = np.asarray(vals, dtype=np.float32)
    qs = np.linspace(0.0, 1.0, curve_n)
    thrs = sorted(set(float(x) for x in np.quantile(arr, qs).tolist()), reverse=True)
    total = len(rows)
    out = []
    for thr in thrs:
        kept = [r for r in rows if r.get(score_field) is not None and safe_float(r.get(score_field, 0.0)) >= thr]
        if not kept:
            continue
        y = np.asarray([int(r.get(label_field, 0)) for r in kept], dtype=np.int32)
        precision = float(y.mean())
        out.append(
            {
                "field": score_field,
                "thr": float(thr),
                "coverage": round(float(len(kept) / total), 6),
                "n_kept": len(kept),
                "precision": round(precision, 6),
                "risk": round(float(1.0 - precision), 6),
            }
        )
    return out


def evaluate_support_fields(rows: List[Dict[str, Any]], fields: Sequence[str], curve_n: int, ece_bins: int) -> Dict[str, Any]:
    usable = [r for r in rows if int(r.get("support_trainable", 0)) == 1]
    out_fields: Dict[str, Any] = {}
    curves: Dict[str, Any] = {}
    reliability: Dict[str, Any] = {}

    for field in fields:
        sub = [r for r in usable if r.get(field) is not None]
        if not sub:
            continue
        y = np.asarray([int(r.get("support_target", 0)) for r in sub], dtype=np.int32)
        s = np.asarray([safe_float(r.get(field, 0.0)) for r in sub], dtype=np.float64)
        p = np.clip(s, 0.0, 1.0)
        out_fields[field] = {
            "n": int(len(sub)),
            "pos_rate": round(float(y.mean()) if len(y) > 0 else 0.0, 6),
            "AUROC": auc_roc_binary(y, s),
            "AUPR": average_precision_binary(y, s),
            "Brier": brier_score_binary(y, p),
            "ECE": ece_binary(y, p, n_bins=ece_bins),
        }
        curves[field] = risk_coverage_curve_binary(sub, field, "support_target", curve_n)
        reliability[field] = reliability_bins(y, p, ece_bins)

    return {
        "fields": out_fields,
        "curves": curves,
        "reliability": reliability,
        "n_trainable": len(usable),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("eval.py")

    p.add_argument("--gt", type=str, required=True)
    p.add_argument("--pred", type=str, default="./align/pred_aligned_src4_realconfig.json")

    p.add_argument("--name", type=str, default="eval")
    p.add_argument("--out_dir", type=str, default="./eval")

    p.add_argument("--device", type=str, default="cuda:0")

    # risk / support label threshold; COCO AP remains standard by default
    p.add_argument("--iou_thr", type=float, default=0.5)
    p.add_argument("--single_iou_eval", type=float, default=-1.0)

    p.add_argument("--eff", type=str, default="./infer/efficiency.json")

    p.add_argument("--align_stats", type=str, default="./align/align_stats_src4_realconfig.json")


    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--bin_field", type=str, default="objectness")

    p.add_argument("--curve_n", type=int, default=21)
    p.add_argument("--curve_field", type=str, default="objectness")

    p.add_argument("--topk_cat", type=int, default=80)
    p.add_argument("--dump_pred_records", type=int, default=1)

    p.add_argument("--low_obj_thr", type=float, default=0.25)
    p.add_argument("--entropy_thr", type=float, default=1.00)
    p.add_argument("--same_mapped_ratio_thr", type=float, default=0.60)

    # support-pool labeling and evaluation
    p.add_argument("--support_pool", type=str, default="")
    p.add_argument("--support_labeled", type=str, default="")
    p.add_argument("--support_stats", type=str, default="")
    p.add_argument("--support_compare_fields", type=str, default="objectness,clip_p1,score_base,support_prob")
    p.add_argument("--support_curve_n", type=int, default=21)
    p.add_argument("--support_ece_bins", type=int, default=15)
    p.add_argument("--launch_cmd", type=str, default="")


    args, unknown = p.parse_known_args()
    if unknown:
        log(f"[WARN] Ignored unknown args: {unknown}")
    return args


def main() -> None:
    args = parse_args()
    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_launch_meta(str(run_dir), args)


    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    gt_json = read_json(args.gt)
    gt_by_img, cat_name_map, img_ids = load_gt_index(gt_json)
    num_images = len(img_ids)

    # 1) final prediction evaluation
    pred_records: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"name": args.name, "num_images": num_images, "risk_iou_thr": args.iou_thr}
    coco_metrics: Dict[str, Any] = {}
    bins_obj: List[Dict[str, Any]] = []
    curve: List[Dict[str, Any]] = []
    class_metrics: List[Dict[str, Any]] = []
    slice_metrics: Dict[str, Any] = {}

    if args.pred and os.path.isfile(args.pred):
        preds = read_json(args.pred)
        pred_records = greedy_pred_records(preds, gt_by_img, cat_name_map, args.iou_thr, device=args.device)
        pred_summary = summarize_outcomes(pred_records, num_images)
        bins_obj = build_bins(pred_records, args.bin_field, args.bins, num_images)
        curve = build_curve(pred_records, args.curve_field, args.curve_n, num_images)
        class_metrics = build_class_metrics(pred_records, args.topk_cat)
        slice_metrics = build_slice_metrics(pred_records, args.low_obj_thr, args.entropy_thr, args.same_mapped_ratio_thr)
        coco_metrics = run_cocoeval(args.gt, args.pred, args.single_iou_eval)

        summary.update(pred_summary)
        summary["num_pred_input"] = len(preds)
        summary["bin_field"] = args.bin_field
        summary["curve_field"] = args.curve_field
        if coco_metrics.get("available", False):
            summary.update(
                {
                    "AP@[.50:.95]": coco_metrics.get("AP@[.50:.95]"),
                    "AP50": coco_metrics.get("AP50"),
                    "AP75": coco_metrics.get("AP75"),
                    "APs": coco_metrics.get("APs"),
                    "APm": coco_metrics.get("APm"),
                    "APl": coco_metrics.get("APl"),
                }
            )

    # 2) support-pool labeling for selector training / calibration analysis
    support_label_stats = None
    support_eval = None
    support_labeled_rows: List[Dict[str, Any]] = []
    if args.support_pool and os.path.isfile(args.support_pool):
        pool_rows = read_jsonl(args.support_pool)
        support_labeled_rows, support_label_stats = label_support_pool(
            pool_rows,
            gt_by_img,
            cat_name_map,
            args.iou_thr,
            device=args.device,
        )

        if not args.support_labeled:
            args.support_labeled = str(run_dir / "support_labeled.jsonl")
        write_jsonl(args.support_labeled, support_labeled_rows)

        compare_fields = [x.strip() for x in args.support_compare_fields.split(",") if x.strip()]
        support_eval = evaluate_support_fields(
            rows=support_labeled_rows,
            fields=compare_fields,
            curve_n=args.support_curve_n,
            ece_bins=args.support_ece_bins,
        )

        if not args.support_stats:
            args.support_stats = str(run_dir / "support_stats.json")
        write_json(
            args.support_stats,
            {
                "label_stats": support_label_stats,
                "evaluation": support_eval,
            },
        )
    if support_eval is not None:
        field_stats = support_eval.get("fields", {}) or {}

        def _round6(x):
            return None if x is None else round(float(x), 6)

        def _delta(new, old):
            if new is None or old is None:
                return None
            return round(float(new) - float(old), 6)

        def _improve(old, new):
            if old is None or new is None:
                return None
            return round(float(old) - float(new), 6)

        # 1) 把每个字段自己的离线指标塞进 summary
        summary["support_selector_metrics"] = {
            k: {
                "n": v.get("n"),
                "pos_rate": _round6(v.get("pos_rate")),
                "AUROC": _round6(v.get("AUROC")),
                "AUPR": _round6(v.get("AUPR")),
                "Brier": _round6(v.get("Brier")),
                "ECE": _round6(v.get("ECE")),
            }
            for k, v in field_stats.items()
        }

        # 2) 单独放一个总览，方便你之后直接看 summary
        summary["support_selector_overview"] = {
            "n_trainable": int(support_eval.get("n_trainable", 0)),
            "fields": list(field_stats.keys()),
        }

        # 3) 以 score_base 为基线，自动算“增益”
        if "score_base" in field_stats:
            base = field_stats["score_base"]
            gain_vs_base = {}
            for k, v in field_stats.items():
                if k == "score_base":
                    continue
                gain_vs_base[k] = {
                    "delta_AUROC": _delta(v.get("AUROC"), base.get("AUROC")),
                    "delta_AUPR": _delta(v.get("AUPR"), base.get("AUPR")),
                    "improve_Brier": _improve(base.get("Brier"), v.get("Brier")),
                    "improve_ECE": _improve(base.get("ECE"), v.get("ECE")),
                }
            summary["support_selector_gain_vs_score_base"] = gain_vs_base

    # optional extras
    eff_json = maybe_load_json(args.eff)
    align_stats = maybe_load_json(args.align_stats)

    report = {
        "summary": summary,
        "coco_metrics": coco_metrics,
        "align_stats": align_stats,
        "efficiency": eff_json,
        "support_label_stats": support_label_stats,
        "support_evaluation": support_eval,
        "slice_metrics": slice_metrics,
        "paths": {
            "pred": args.pred,
            "support_pool": args.support_pool,
            "support_labeled": args.support_labeled,
        },
        "args": vars(args),
    }

    write_json(str(run_dir / "summary.json"), summary)
    write_json(str(run_dir / "metrics.json"), coco_metrics if coco_metrics else {"available": False})
    write_json(str(run_dir / "bins.json"), bins_obj)
    write_json(str(run_dir / "curve.json"), curve)
    write_json(str(run_dir / "class_metrics.json"), class_metrics)
    write_json(str(run_dir / "slice_metrics.json"), slice_metrics)
    write_json(str(run_dir / "report.json"), report)

    if support_eval is not None:
        write_json(str(run_dir / "support_eval.json"), support_eval)
        write_json(str(run_dir / "support_curves.json"), support_eval.get("curves", {}))
        write_json(str(run_dir / "support_reliability.json"), support_eval.get("reliability", {}))

    if int(args.dump_pred_records) == 1 and pred_records:
        write_jsonl(str(run_dir / "pred_records.jsonl"), pred_records)

    log(f"[DONE] outputs -> {run_dir}")


if __name__ == "__main__":
    main()
