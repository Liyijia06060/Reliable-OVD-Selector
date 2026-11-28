#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Bad JSONL at line {line_no}: {e}")


def fnum(x, default=np.nan):
    if x is None:
        return default
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return default
    except Exception:
        return default


def norm_label(x):
    s = str(x or "").strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def xywh_to_xyxy(b):
    if not isinstance(b, list) or len(b) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    x, y, w, h = [float(v) for v in b]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def get_xyxy(rec):
    b = rec.get("bbox_xyxy")
    if isinstance(b, list) and len(b) == 4:
        return [float(v) for v in b]
    return xywh_to_xyxy(rec.get("bbox"))


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (aa + bb - inter + 1e-9)


def box_validity_factor(rec):
    b = rec.get("bbox")
    if not isinstance(b, list) or len(b) != 4:
        return 0.25
    try:
        x, y, w, h = [float(v) for v in b]
    except Exception:
        return 0.25
    if not all(np.isfinite([x, y, w, h])):
        return 0.25
    if w <= 1.0 or h <= 1.0:
        return 0.25
    if w < 3.0 or h < 3.0:
        return 0.70
    return 1.0


def category_reliability_factor(rec):
    lab = norm_label(rec.get("label"))
    if not lab:
        return 0.50
    if len(lab) <= 1:
        return 0.80
    return 1.0


def add_duplicate_fields(group, iou_thr=0.85):
    for r in group:
        r["duplicate_cluster_id"] = None
        r["cluster_size"] = 1
        r["is_cluster_leader"] = True
        r["duplicate_penalty"] = 0.0
        r["duplicate_survival_factor"] = 1.0

    by_label = defaultdict(list)
    for idx, r in enumerate(group):
        by_label[norm_label(r.get("label"))].append(idx)

    image_id = group[0].get("image_id", "unknown") if group else "unknown"
    cluster_no = 0

    for lab, idxs in by_label.items():
        idxs = sorted(
            idxs,
            key=lambda i: fnum(group[i].get("raw_score", group[i].get("score")), 0.0),
            reverse=True,
        )
        assigned = set()

        for leader_idx in idxs:
            if leader_idx in assigned:
                continue

            cluster_no += 1
            cid = f"{image_id}_{lab}_{cluster_no}"
            leader_box = get_xyxy(group[leader_idx])
            members = [leader_idx]
            assigned.add(leader_idx)

            for j in idxs:
                if j in assigned:
                    continue
                if iou_xyxy(leader_box, get_xyxy(group[j])) >= iou_thr:
                    members.append(j)
                    assigned.add(j)

            csize = len(members)
            for rank, mi in enumerate(members):
                group[mi]["duplicate_cluster_id"] = cid
                group[mi]["cluster_size"] = csize
                group[mi]["is_cluster_leader"] = rank == 0
                if rank == 0:
                    group[mi]["duplicate_penalty"] = 0.0
                    group[mi]["duplicate_survival_factor"] = 1.0
                else:
                    group[mi]["duplicate_penalty"] = 0.30
                    group[mi]["duplicate_survival_factor"] = 0.70


def iter_image_groups(path):
    current_id = object()
    buf = []

    for rec in iter_jsonl(path):
        iid = rec.get("image_id")
        if buf and iid != current_id:
            yield buf
            buf = []
        current_id = iid
        buf.append(rec)

    if buf:
        yield buf


def percentile_rank(sorted_arr, value):
    if sorted_arr is None or len(sorted_arr) == 0:
        return 0.0
    v = fnum(value, np.nan)
    if not np.isfinite(v):
        return 0.0
    return float(np.searchsorted(sorted_arr, v, side="right") / len(sorted_arr))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def quantile_dict(arr):
    if arr is None or len(arr) == 0:
        return {}
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    vals = np.percentile(arr, qs)
    return {str(q): float(v) for q, v in zip(qs, vals)}


def choose_action(rec):
    if rec.get("duplicate_survival_factor", 1.0) < 1.0:
        return "merge_duplicate"
    if rec.get("box_validity_factor", 1.0) < 0.9:
        return "refine_box"
    if rec.get("category_reliability_factor", 1.0) < 0.9:
        return "relabel"
    if not rec.get("gate_pass", False) or not rec.get("neg_pass", False):
        return "verify_by_second_model"
    if not rec.get("out_score_thr_pass", False):
        return "discard"
    return "keep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--normalization_scope", default="full_run")
    ap.add_argument("--random_seed", type=int, default=20260406)
    ap.add_argument("--csv_max_rows", type=int, default=200000)
    args = ap.parse_args()

    np.random.seed(int(args.random_seed))

    cand_path = Path(args.candidates)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fields = [
        "raw_score_log",
        "objectness",
        "clip_p1",
        "margin_open_logit",
        "neg_margin_logit",
        "gate_score80",
        "margin80",
        "coco80_pmax",
        "score_geo",
    ]

    values = {k: [] for k in fields}
    n = 0
    image_ids = set()

    print(f"[PASS1] reading: {cand_path}", flush=True)

    eps = 1e-12
    for rec in iter_jsonl(cand_path):
        n += 1
        image_ids.add(rec.get("image_id"))

        raw = fnum(rec.get("raw_score", rec.get("score")), np.nan)
        if np.isfinite(raw):
            values["raw_score_log"].append(math.log(max(raw, 0.0) + eps))

        for k in fields:
            if k == "raw_score_log":
                continue
            v = fnum(rec.get(k), np.nan)
            if np.isfinite(v):
                values[k].append(v)

    sorted_values = {}
    quantiles = {}
    for k, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        arr.sort()
        sorted_values[k] = arr
        quantiles[k] = quantile_dict(arr)

    normalization_config = {
        "normalization_scope": str(args.normalization_scope),
        "source_candidate_file": str(cand_path),
        "n_candidates": int(n),
        "n_images": int(len(image_ids)),
        "random_seed": int(args.random_seed),
        "methods": {
            "raw_score": "percentile_rank_log",
            "objectness": "percentile_rank",
            "clip_p1": "percentile_rank",
            "margin_open_logit": "percentile_rank",
            "neg_margin_logit": "percentile_rank",
            "gate_score80": "percentile_rank",
            "margin80": "percentile_rank",
            "coco80_pmax": "percentile_rank",
            "score_geo": "percentile_rank",
        },
        "note": "Normalized scores are for within-run ranking only; they are not probabilities.",
    }

    write_json(out_dir / "normalization_config.json", normalization_config)
    write_json(out_dir / "quantiles.json", quantiles)

    out_jsonl = out_dir / "rescored_v15.jsonl"
    out_csv = out_dir / "rescored_v15.csv"
    action_summary = Counter()

    score_fields = [
        "raw_score",
        "dataset_score_norm",
        "final_score_v1",
        "final_score_v15_B1",
        "final_score_v15_B2",
        "final_score_v15_B3",
        "final_score_v15_B4",
        "final_score_v15_B5",
    ]

    score_stats = {m: {"n": 0, "sum": 0.0, "min": float("inf"), "max": float("-inf")} for m in score_fields}

    topk_stats = defaultdict(lambda: defaultdict(lambda: Counter()))

    csv_cols = [
        "image_id",
        "file_name",
        "label",
        "bbox",
        "raw_score",
        "objectness",
        "clip_p1",
        "margin_open_logit",
        "neg_margin_logit",
        "dataset_score_norm",
        "final_score_v1",
        "final_score_v15_B1",
        "final_score_v15_B2",
        "final_score_v15_B3",
        "final_score_v15_B4",
        "final_score_v15_B5",
        "gate_pass",
        "neg_pass",
        "out_score_thr_pass",
        "pre_nms_keep",
        "post_nms_keep",
        "topdets_keep",
        "cluster_size",
        "is_cluster_leader",
        "duplicate_survival_factor",
        "improvement_action_v15",
    ]

    print(f"[PASS2] writing: {out_jsonl}", flush=True)

    written = 0
    with open(out_jsonl, "w", encoding="utf-8") as fj, open(out_csv, "w", encoding="utf-8", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=csv_cols)
        writer.writeheader()

        for group in iter_image_groups(cand_path):
            add_duplicate_fields(group)

            rescored_group = []

            for rec in group:
                raw_score = fnum(rec.get("raw_score", rec.get("score")), 0.0)
                raw_log = math.log(max(raw_score, 0.0) + eps)

                dataset_score_norm = percentile_rank(sorted_values["raw_score_log"], raw_log)
                dataset_score_norm_capped = 0.05 + 0.90 * dataset_score_norm

                objectness_norm = percentile_rank(sorted_values["objectness"], rec.get("objectness"))
                clip_p1_norm = percentile_rank(sorted_values["clip_p1"], rec.get("clip_p1"))
                margin_open_norm = percentile_rank(sorted_values["margin_open_logit"], rec.get("margin_open_logit"))
                neg_margin_norm = percentile_rank(sorted_values["neg_margin_logit"], rec.get("neg_margin_logit"))
                gate_score80_norm = percentile_rank(sorted_values["gate_score80"], rec.get("gate_score80"))
                margin80_norm = percentile_rank(sorted_values["margin80"], rec.get("margin80"))
                coco80_pmax_norm = percentile_rank(sorted_values["coco80_pmax"], rec.get("coco80_pmax"))
                score_geo_norm = percentile_rank(sorted_values["score_geo"], rec.get("score_geo"))

                bfac = box_validity_factor(rec)
                cfac = category_reliability_factor(rec)
                dfac = fnum(rec.get("duplicate_survival_factor"), 1.0)
                soft_factor = bfac * cfac * dfac

                evidence_B1 = 0.50 * objectness_norm + 0.50 * clip_p1_norm
                evidence_B2 = 0.35 * objectness_norm + 0.35 * clip_p1_norm + 0.30 * margin_open_norm
                evidence_B3 = (
                    0.30 * objectness_norm + 0.30 * clip_p1_norm + 0.25 * margin_open_norm + 0.15 * neg_margin_norm
                )
                evidence_B4 = (
                    0.25 * objectness_norm
                    + 0.25 * clip_p1_norm
                    + 0.20 * margin_open_norm
                    + 0.15 * neg_margin_norm
                    + 0.10 * gate_score80_norm
                    + 0.05 * margin80_norm
                )

                rec["raw_score"] = float(raw_score)
                rec["dataset_score_norm"] = float(dataset_score_norm)
                rec["dataset_score_norm_capped"] = float(dataset_score_norm_capped)

                rec["objectness_norm"] = float(objectness_norm)
                rec["clip_p1_norm"] = float(clip_p1_norm)
                rec["margin_open_norm"] = float(margin_open_norm)
                rec["neg_margin_norm"] = float(neg_margin_norm)
                rec["gate_score80_norm"] = float(gate_score80_norm)
                rec["margin80_norm"] = float(margin80_norm)
                rec["coco80_pmax_norm"] = float(coco80_pmax_norm)
                rec["score_geo_norm"] = float(score_geo_norm)

                rec["box_validity_factor"] = float(bfac)
                rec["category_reliability_factor"] = float(cfac)
                rec["soft_factor_v15"] = float(soft_factor)

                rec["final_score_v1"] = float(dataset_score_norm_capped * soft_factor)

                rec["evidence_base_v15_B1"] = float(evidence_B1)
                rec["evidence_base_v15_B2"] = float(evidence_B2)
                rec["evidence_base_v15_B3"] = float(evidence_B3)
                rec["evidence_base_v15_B4"] = float(evidence_B4)

                rec["final_score_v15_B1"] = float(evidence_B1)
                rec["final_score_v15_B2"] = float(evidence_B2)
                rec["final_score_v15_B3"] = float(evidence_B3)
                rec["final_score_v15_B4"] = float(evidence_B4)
                rec["final_score_v15_B5"] = float(evidence_B4 * soft_factor)

                rec["improvement_action_v15"] = choose_action(rec)
                action_summary[rec["improvement_action_v15"]] += 1

                for m in score_fields:
                    v = fnum(rec.get(m), np.nan)
                    if np.isfinite(v):
                        score_stats[m]["n"] += 1
                        score_stats[m]["sum"] += float(v)
                        score_stats[m]["min"] = min(score_stats[m]["min"], float(v))
                        score_stats[m]["max"] = max(score_stats[m]["max"], float(v))

                rescored_group.append(rec)

            for m in score_fields:
                sorted_group = sorted(rescored_group, key=lambda r: fnum(r.get(m), 0.0), reverse=True)
                for k in [1, 3, 5, 10]:
                    top = sorted_group[:k]
                    topk_stats[m][k]["n"] += len(top)
                    topk_stats[m][k]["topdets_keep"] += sum(1 for r in top if r.get("topdets_keep"))
                    topk_stats[m][k]["old_gate_reject"] += sum(
                        1 for r in top if (not r.get("gate_pass", False)) or (not r.get("neg_pass", False))
                    )
                    topk_stats[m][k]["duplicate_nonleader"] += sum(
                        1 for r in top if not r.get("is_cluster_leader", True)
                    )

            for rec in rescored_group:
                fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

                if written <= int(args.csv_max_rows):
                    row = {}
                    for c in csv_cols:
                        row[c] = rec.get(c)
                    writer.writerow(row)

    rows = []
    for m in score_fields:
        st = score_stats[m]
        mean = st["sum"] / st["n"] if st["n"] else 0.0
        for k in [1, 3, 5, 10]:
            ts = topk_stats[m][k]
            denom = max(1, ts["n"])
            rows.append(
                {
                    "score_field": m,
                    "topk": k,
                    "n": int(ts["n"]),
                    "score_mean": float(mean),
                    "score_min": float(st["min"]) if np.isfinite(st["min"]) else None,
                    "score_max": float(st["max"]) if np.isfinite(st["max"]) else None,
                    "old_topdets_keep_rate": float(ts["topdets_keep"] / denom),
                    "old_gate_reject_rate": float(ts["old_gate_reject"] / denom),
                    "duplicate_nonleader_rate": float(ts["duplicate_nonleader"] / denom),
                }
            )

    with open(out_dir / "score_ablation_summary.csv", "w", encoding="utf-8", newline="") as f:
        cols = [
            "score_field",
            "topk",
            "n",
            "score_mean",
            "score_min",
            "score_max",
            "old_topdets_keep_rate",
            "old_gate_reject_rate",
            "duplicate_nonleader_rate",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    action_rows = [
        {"action": k, "count": int(v), "ratio": float(v / max(1, written))} for k, v in action_summary.most_common()
    ]
    with open(out_dir / "action_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["action", "count", "ratio"])
        w.writeheader()
        for r in action_rows:
            w.writerow(r)

    rescoring_meta = {
        "source_candidate_file": str(cand_path),
        "out_dir": str(out_dir),
        "n_candidates": int(written),
        "normalization_config": str(out_dir / "normalization_config.json"),
        "quantiles": str(out_dir / "quantiles.json"),
        "score_versions": score_fields,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "V1/V1.5 scores are ranking scores, not calibrated probabilities.",
    }
    write_json(out_dir / "rescoring_meta.json", rescoring_meta)

    print("[DONE] rescoring finished", flush=True)
    print(f"[DONE] n_candidates={written}", flush=True)
    print(f"[DONE] out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
