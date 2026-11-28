#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fnum(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def norm(s: Any, strip_paren: bool = False, strip_punct: bool = False) -> str:
    x = str(s or "").strip().lower().replace("_", " ").replace("-", " ")
    if strip_paren:
        x = re.sub(r"\([^)]*\)", " ", x)
    if strip_punct:
        x = re.sub(r"[^a-z0-9]+", " ", x)
    x = " ".join(x.split())
    if x.endswith("ies") and len(x) > 4:
        x = x[:-3] + "y"
    elif x.endswith("ses") and len(x) > 4:
        x = x[:-2]
    elif x.endswith("s") and not x.endswith("ss") and len(x) > 3:
        x = x[:-1]
    return x


def norm_keys(s: Any) -> List[str]:
    out = []
    for a, b in [(False, False), (True, False), (False, True), (True, True)]:
        v = norm(s, a, b)
        if v and v not in out:
            out.append(v)
    return out


def open_label(row: Dict[str, Any]) -> str:
    for k in ["open_label", "label", "source_label", "category_name", "name", "category"]:
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def score_of(row: Dict[str, Any]) -> float:
    for k in ["score", "final_score_v15", "raw_score"]:
        if k in row:
            return fnum(row.get(k), 0.0)
    return 0.0


def xywh_to_xyxy(b: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(b, (list, tuple)) or len(b) < 4:
        return None
    x, y, w, h = fnum(b[0]), fnum(b[1]), fnum(b[2]), fnum(b[3])
    return x, y, x + w, y + h


def iou_xywh(a: Any, b: Any) -> float:
    aa = xywh_to_xyxy(a)
    bb = xywh_to_xyxy(b)
    if aa is None or bb is None:
        return 0.0
    ax1, ay1, ax2, ay2 = aa
    bx1, by1, bx2, by2 = bb
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def allowed_targets(rule: Dict[str, Any]) -> List[Dict[str, Any]]:
    arr = rule.get("allowed_targets")
    if arr is None:
        arr = rule.get("candidates")
    if not isinstance(arr, list):
        return []
    out = []
    for t in arr:
        if not isinstance(t, dict):
            continue
        name = str(t.get("target_name", t.get("canonical_name", "")) or "").strip()
        cid = t.get("target_category_id", t.get("category_id"))
        if name and cid is not None:
            out.append(
                {
                    "target_name": name,
                    "target_category_id": int(cid),
                    "target_contiguous_id": t.get("target_contiguous_id"),
                }
            )
    return out


def is_l1(rule: Dict[str, Any]) -> bool:
    try:
        if int(rule.get("level", 0) or 0) == 1:
            return True
    except Exception:
        pass
    return (
        str(rule.get("selection_policy", "")).lower() == "unique_target"
        or str(rule.get("rescue_mode", "")).lower() == "l1_unique_target"
    )


def build_rules(mp: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    raw = mp.get("rules", mp.get("entries"))
    if not isinstance(raw, list):
        raise ValueError("map must contain list field rules or entries")
    idx: Dict[str, Dict[str, Any]] = {}
    for r in raw:
        if not isinstance(r, dict) or r.get("enabled") is False:
            continue
        rr = dict(r)
        rr["allowed_targets"] = allowed_targets(r)
        if not rr["allowed_targets"]:
            continue
        labels = []
        for k in ["source_label", "source_label_norm", "normalized_source_label"]:
            v = rr.get(k)
            if v is not None and str(v).strip():
                labels.append(str(v).strip())
        for lab in labels:
            for key in norm_keys(lab):
                idx[key] = rr
    return idx


def row_value(row: Dict[str, Any], keys: List[str]) -> float:
    for k in keys:
        if k in row:
            return fnum(row.get(k), 0.0)
    return 0.0


def pass_gates(row: Dict[str, Any], rule: Dict[str, Any]) -> Tuple[bool, str]:
    th = rule.get("thresholds", {}) if isinstance(rule.get("thresholds"), dict) else {}
    ga = rule.get("gates", {}) if isinstance(rule.get("gates"), dict) else {}
    checks = [
        (th, "min_score", ["score", "final_score_v15"]),
        (th, "min_objectness", ["objectness"]),
        (th, "min_coco80_pmax", ["coco80_pmax", "target_top1_prob"]),
        (th, "min_margin80", ["margin80", "target_top1_margin"]),
        (th, "min_gate_score80", ["gate_score80", "target_gate_score"]),
        (th, "min_neg_margin_logit", ["neg_margin_logit"]),
        (ga, "min_objectness", ["objectness"]),
        (ga, "min_target_top1_prob", ["target_top1_prob", "coco80_pmax"]),
        (ga, "min_target_top1_margin", ["target_top1_margin", "margin80"]),
        (ga, "min_target_gate_score", ["target_gate_score", "gate_score80"]),
        (ga, "min_neg_margin_logit", ["neg_margin_logit"]),
    ]
    for container, min_key, fields in checks:
        if min_key not in container:
            continue
        if row_value(row, fields) < fnum(container.get(min_key), 0.0):
            return False, "below_" + min_key
    return True, "ok"


def choose_target(row: Dict[str, Any], rule: Dict[str, Any]) -> Tuple[bool, str, Optional[int], str]:
    ats = allowed_targets(rule)
    if not ats:
        return False, "", None, "no_allowed_targets"
    if is_l1(rule):
        if len(ats) != 1:
            return False, "", None, "l1_not_unique_target"
        return True, ats[0]["target_name"], int(ats[0]["target_category_id"]), "l1_unique_target"

    th = rule.get("thresholds", {}) if isinstance(rule.get("thresholds"), dict) else {}
    target_name_field = str(th.get("target_name_field") or "coco80_name")
    row_target = str(row.get(target_name_field, "") or "").strip()
    by_name = {}
    for t in ats:
        for k in norm_keys(t["target_name"]):
            by_name[k] = t
    for k in norm_keys(row_target):
        if k in by_name:
            t = by_name[k]
            return True, t["target_name"], int(t["target_category_id"]), "l2_current_target_allowed"
    return False, row_target, None, "l2_target_not_allowed"


def make_row(row: Dict[str, Any], rule: Dict[str, Any], target_name: str, target_id: int) -> Dict[str, Any]:
    out = dict(row)
    old_score = out.get("score")
    old_bbox = out.get("bbox")
    src = open_label(out)
    level = 1 if is_l1(rule) else int(rule.get("level", 2) or 2)
    method = "L1_unique_target" if level == 1 else "L2_current_target_top1"

    out["category_id"] = int(target_id)
    out["category_name"] = str(target_name)
    out["aligned_category_id"] = int(target_id)
    out["aligned_category_name"] = str(target_name)
    out["mapped_category_id"] = int(target_id)
    out["mapped_category_name"] = str(target_name)
    out["mapped"] = 1
    out["align_mapped"] = 1
    out["align_trainable"] = 1
    out["mapped_status"] = "L_rescued"
    out["align_method"] = method

    out["l_rescued"] = 1
    out["l_level"] = int(level)
    out["l_policy_name"] = "A2_L1_L2_default"
    out["l_source_label"] = src
    out["l_source_label_norm"] = norm(src)
    out["l_target_name"] = str(target_name)
    out["l_target_category_id"] = int(target_id)
    out["l_rule_status"] = rule.get("status")
    out["l_rule_reason"] = rule.get("reason")
    out["l_score_unchanged"] = int(out.get("score") == old_score)
    out["l_bbox_unchanged"] = int(out.get("bbox") == old_bbox)
    out["l_no_renms"] = 1

    out["l2_rescued"] = 1
    out["l2_policy_name"] = "A2_L1_L2_default"
    out["l2_source_label"] = src
    out["l2_source_label_norm"] = norm(src)
    out["l2_target_name"] = str(target_name)
    out["l2_target_category_id"] = int(target_id)
    out["l2_rule_status"] = rule.get("status")
    out["l2_rule_reason"] = rule.get("reason")
    out["l2_score_unchanged"] = out["l_score_unchanged"]
    out["l2_bbox_unchanged"] = out["l_bbox_unchanged"]
    out["l2_no_renms"] = 1
    return out


def build_gt(gt_path: str) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, int]]:
    gt = load_json(gt_path)
    name_to_id: Dict[str, int] = {}
    for c in gt.get("categories", []):
        name = str(c.get("name", c.get("canonical_name", "")) or "").strip()
        cid = c.get("id", c.get("target_category_id"))
        if name and cid is not None:
            for k in norm_keys(name):
                name_to_id[k] = int(cid)
    by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in gt.get("annotations", []):
        if not isinstance(a, dict) or "bbox" not in a:
            continue
        by_img[int(a["image_id"])].append(
            {
                "image_id": int(a["image_id"]),
                "ann_id": int(a["id"]),
                "category_id": int(a["category_id"]),
                "bbox": a["bbox"],
                "iscrowd": int(a.get("iscrowd", 0) or 0),
            }
        )
    return by_img, name_to_id


def pred_cat_id(row: Dict[str, Any], name_to_id: Dict[str, int]) -> Optional[int]:
    for k in ["category_id", "mapped_category_id", "aligned_category_id"]:
        if row.get(k) is not None:
            try:
                return int(row[k])
            except Exception:
                pass
    for k in ["category_name", "mapped_category_name", "aligned_category_name", "coco80_name"]:
        for nk in norm_keys(row.get(k, "")):
            if nk in name_to_id:
                return int(name_to_id[nk])
    return None


def lock_baseline_gt(
    aligned: List[Dict[str, Any]], gt_by_img: Dict[int, List[Dict[str, Any]]], name_to_id: Dict[str, int], thr: float
) -> Tuple[set, int]:
    used = set()
    count = 0
    order = sorted(enumerate(aligned), key=lambda x: (-score_of(x[1]), x[0]))
    for _, row in order:
        if row.get("image_id") is None or row.get("bbox") is None:
            continue
        cat = pred_cat_id(row, name_to_id)
        if cat is None:
            continue
        img = int(row["image_id"])
        best = None
        best_iou = 0.0
        for ann in gt_by_img.get(img, []):
            key = (ann["image_id"], ann["ann_id"])
            if key in used or ann["iscrowd"] == 1 or ann["category_id"] != cat:
                continue
            v = iou_xywh(row["bbox"], ann["bbox"])
            if v > best_iou:
                best_iou = v
                best = ann
        if best is not None and best_iou >= thr:
            used.add((best["image_id"], best["ann_id"]))
            count += 1
    return used, count


def gt_accept(
    row: Dict[str, Any], target_id: int, gt_by_img: Dict[int, List[Dict[str, Any]]], used: set, thr: float
) -> Tuple[bool, Optional[int], float]:
    if row.get("image_id") is None or row.get("bbox") is None:
        return False, None, 0.0
    img = int(row["image_id"])
    best = None
    best_iou = 0.0
    for ann in gt_by_img.get(img, []):
        key = (ann["image_id"], ann["ann_id"])
        if key in used or ann["iscrowd"] == 1 or ann["category_id"] != int(target_id):
            continue
        v = iou_xywh(row["bbox"], ann["bbox"])
        if v > best_iou:
            best_iou = v
            best = ann
    if best is not None and best_iou >= thr:
        used.add((best["image_id"], best["ann_id"]))
        return True, int(best["ann_id"]), float(best_iou)
    return False, None, float(best_iou)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--l_map", "--l2_map", dest="l_map", required=True)
    p.add_argument("--pred_aligned", required=True)
    p.add_argument("--pred_unmapped", required=True)
    p.add_argument("--out_rescued_only", "--out_rescued", dest="out_rescued_only", required=True)
    p.add_argument("--out_unmapped_after", "--out_unmapped", dest="out_unmapped_after", required=True)
    p.add_argument("--out_merged", required=True)
    p.add_argument("--out_stats", required=True)
    p.add_argument("--out_label_summary", required=True)
    p.add_argument("--out_audit_sample", "--audit_sample", dest="out_audit_sample", required=True)
    p.add_argument("--audit_sample_max", type=int, default=2000)
    p.add_argument("--oracle_gt", default="")
    p.add_argument("--gt_filter_json", default="")
    p.add_argument("--oracle_iou_thr", "--gt_filter_iou_thr", dest="oracle_iou_thr", type=float, default=0.5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mp = load_json(args.l_map)
    aligned = load_json(args.pred_aligned)
    unmapped = load_json(args.pred_unmapped)
    if not isinstance(aligned, list) or not isinstance(unmapped, list):
        raise ValueError("pred_aligned and pred_unmapped must be JSON lists")

    rules = build_rules(mp)
    gt_path = args.oracle_gt or args.gt_filter_json
    gt_on = bool(gt_path)
    gt_by_img: Dict[int, List[Dict[str, Any]]] = {}
    name_to_id: Dict[str, int] = {}
    used_gt = set()
    baseline_tp_locked = None
    if gt_on:
        gt_by_img, name_to_id = build_gt(gt_path)
        used_gt, baseline_tp_locked = lock_baseline_gt(aligned, gt_by_img, name_to_id, float(args.oracle_iou_thr))

    rescued: List[Dict[str, Any]] = []
    still: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []
    skip = Counter()
    seen = Counter()
    eligible = Counter()
    by_label = Counter()
    by_level = Counter()
    by_target = Counter()
    label_rows = defaultdict(Counter)

    for row in unmapped:
        lab = open_label(row)
        seen[lab] += 1
        rule = None
        matched = ""
        for k in norm_keys(lab):
            if k in rules:
                rule = rules[k]
                matched = k
                break
        if rule is None:
            skip["no_rule"] += 1
            label_rows[lab]["no_rule"] += 1
            still.append(row)
            continue

        ok, target_name, target_id, reason = choose_target(row, rule)
        if not ok or target_id is None:
            skip[reason] += 1
            label_rows[lab][reason] += 1
            still.append(row)
            continue

        ok, reason = pass_gates(row, rule)
        if not ok:
            skip[reason] += 1
            label_rows[lab][reason] += 1
            still.append(row)
            continue

        eligible[lab] += 1
        out = make_row(row, rule, target_name, int(target_id))
        out["l_matched_rule_key"] = matched

        if gt_on:
            ok_gt, ann_id, iou = gt_accept(out, int(target_id), gt_by_img, used_gt, float(args.oracle_iou_thr))
            out["gt_filter_enabled"] = 1
            out["gt_filter_iou_thr"] = float(args.oracle_iou_thr)
            out["gt_filter_matched_ann_id"] = ann_id
            out["gt_filter_iou"] = float(iou)
            out["l2_oracle_mode"] = 1
            out["l2_oracle_gt_ann_id"] = ann_id
            out["l2_oracle_iou"] = float(iou)
            if not ok_gt:
                skip["gt_filter_rejected"] += 1
                label_rows[lab]["gt_filter_rejected"] += 1
                still.append(row)
                continue
        else:
            out["gt_filter_enabled"] = 0
            out["l2_oracle_mode"] = 0

        rescued.append(out)
        level = int(out.get("l_level", 0) or 0)
        by_label[lab] += 1
        by_level[f"level_{level}"] += 1
        by_target[target_name] += 1
        label_rows[lab]["rescued"] += 1

        if len(audit) < int(args.audit_sample_max):
            audit.append(
                {
                    "pred_id": row.get("pred_id"),
                    "image_id": row.get("image_id"),
                    "source_label": lab,
                    "matched_rule_key": matched,
                    "level": level,
                    "target_name": target_name,
                    "target_category_id": int(target_id),
                    "score": row.get("score"),
                    "bbox": row.get("bbox"),
                    "coco80_name": row.get("coco80_name"),
                    "coco80_pmax": row.get("coco80_pmax"),
                    "margin80": row.get("margin80"),
                    "gate_score80": row.get("gate_score80"),
                    "gt_filter_enabled": int(gt_on),
                    "gt_filter_matched_ann_id": out.get("gt_filter_matched_ann_id"),
                    "gt_filter_iou": out.get("gt_filter_iou"),
                }
            )

    merged = list(aligned) + list(rescued)
    stats = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "3_L_apply.py",
        "map_input": args.l_map,
        "map_version": mp.get("map_version"),
        "baseline_aligned_count": len(aligned),
        "baseline_unmapped_count": len(unmapped),
        "l_rescued_count": len(rescued),
        "l2_rescued_count": len(rescued),
        "unmapped_after_l_count": len(still),
        "unmapped_after_l2_count": len(still),
        "merged_count": len(merged),
        "pred_total": len(merged),
        "pred_aligned_final": len(merged),
        "pred_unmapped_final": len(still),
        "rule_index_key_count": len(rules),
        "gt_filter_enabled": gt_on,
        "gt_filter_json": gt_path,
        "gt_filter_iou_thr": float(args.oracle_iou_thr) if gt_on else None,
        "baseline_tp_locked_count": baseline_tp_locked,
        "used_gt_after_l_rescue_count": len(used_gt) if gt_on else None,
        "rescued_level_count": dict(by_level),
        "rescued_source_label_count": dict(by_label.most_common()),
        "eligible_source_label_count": dict(eligible.most_common()),
        "rescued_target_count": dict(by_target.most_common()),
        "skip_reason_count": dict(skip.most_common()),
        "constraints": {
            "only_baseline_unmapped_eligible": True,
            "baseline_aligned_frozen": True,
            "score_unchanged": True,
            "bbox_unchanged": True,
            "no_renms": True,
            "gt_filter_enabled": gt_on,
        },
    }

    save_json(args.out_rescued_only, rescued)
    save_json(args.out_unmapped_after, still)
    save_json(args.out_merged, merged)
    save_json(args.out_stats, stats)
    save_jsonl(args.out_audit_sample, audit)

    Path(args.out_label_summary).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_label_summary, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(
            [
                "source_label",
                "seen",
                "eligible_before_gt_filter",
                "rescued",
                "no_rule",
                "l2_target_not_allowed",
                "gt_filter_rejected",
                "other_skip",
            ]
        )
        for lab in sorted(set(seen) | set(label_rows), key=lambda x: (-by_label[x], -seen[x], x)):
            d = label_rows[lab]
            other = sum(
                v
                for k, v in d.items()
                if k not in {"rescued", "no_rule", "l2_target_not_allowed", "gt_filter_rejected"}
            )
            w.writerow(
                [
                    lab,
                    seen[lab],
                    eligible[lab],
                    by_label[lab],
                    d.get("no_rule", 0),
                    d.get("l2_target_not_allowed", 0),
                    d.get("gt_filter_rejected", 0),
                    other,
                ]
            )

    print("[DONE] A2 L apply")
    print("[MAP]", args.l_map)
    print("[BASELINE_ALIGNED]", len(aligned))
    print("[BASELINE_UNMAPPED]", len(unmapped))
    print("[L_RESCUED]", len(rescued))
    print("[UNMAPPED_AFTER_L]", len(still))
    print("[MERGED]", len(merged))
    print("[GT_FILTER_ENABLED]", gt_on)
    if gt_on:
        print("[GT_FILTER_JSON]", gt_path)
        print("[BASELINE_TP_LOCKED]", baseline_tp_locked)
        print("[USED_GT_AFTER_L]", len(used_gt))
    print("[RESCUED_LEVEL_COUNT]", dict(by_level))
    print("[OUT_MERGED]", args.out_merged)
    print("[OUT_STATS]", args.out_stats)


if __name__ == "__main__":
    main()
