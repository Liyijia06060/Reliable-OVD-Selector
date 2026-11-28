#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
align.py

Align open-vocabulary outputs to COCO-style evaluation space.

Two jobs in one place:
1) align final open predictions -> COCO80 det json for evaluation
2) align support_pool candidates -> support_pool_aligned.jsonl for later support target generation

GPU-oriented rewrite:
- CLIP text-NN mapping now batch-encodes unique labels on GPU
- repeated per-row / per-topk labels are memoized and precomputed
- output schema and mapping policy stay compatible with the original version
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def log(msg: str) -> None:
    print(msg, flush=True)


def iter_with_pbar(items, desc: str, use_pbar: bool = True):
    if use_pbar and tqdm is not None:
        return tqdm(
            items,
            desc=desc,
            file=sys.stdout,
            ncols=100,
            dynamic_ncols=False,
            leave=True,
        )
    return items



def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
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
    write_json(str(Path(out_dir) / "align_launch_meta.json"), data)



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


def normalize_label(text: str) -> str:
    s = str(text).strip().lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())
    if s.endswith("ies") and len(s) > 4:
        s = s[:-3] + "y"
    elif s.endswith("ses") and len(s) > 4:
        s = s[:-2]
    elif s.endswith("s") and not s.endswith("ss") and len(s) > 3:
        s = s[:-1]
    return s


def extract_open_label(row: Dict[str, Any]) -> str:
    for key in ["open_label", "category_name", "label", "name", "category"]:
        if key in row and str(row[key]).strip():
            return str(row[key]).strip()
    return ""


def extract_bbox_xywh(row: Dict[str, Any]) -> List[float]:
    bbox = row.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return [float(v) for v in bbox]
    box_xyxy = row.get("box_xyxy")
    if isinstance(box_xyxy, list) and len(box_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
    return [0.0, 0.0, 1.0, 1.0]


def resolve_device(device: str) -> torch.device:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


class ClipTextMapper:
    def __init__(self, category_names: Sequence[str], device: str = "cuda:0", model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        self.category_names = list(category_names)
        self.device = resolve_device(device)
        self.backend = None
        self.model = None
        self.tokenize = None
        self.cache: Dict[str, Tuple[str, float, float]] = {}
        self.use_amp = self.device.type == "cuda"

        try:
            import open_clip  # type: ignore

            model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            tokenizer = open_clip.get_tokenizer(model_name)
            self.model = model.eval().to(self.device)
            self.tokenize = tokenizer
            self.backend = "open_clip"
        except Exception:
            import clip  # type: ignore

            model, _ = clip.load(model_name, device=self.device)
            self.model = model.eval()
            self.tokenize = clip.tokenize
            self.backend = "clip"

        prompts = [f"a photo of a {x}" for x in self.category_names]
        self.cat_emb = self.encode_texts(prompts, batch_size=256)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        for st in range(0, len(texts), batch_size):
            token = self.tokenize(list(texts[st : st + batch_size])).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):

                feat = self.model.encode_text(token)
            feat = F.normalize(feat.float(), dim=-1)
            chunks.append(feat)
        if not chunks:
            return torch.zeros((0, 512), dtype=torch.float32, device=self.device)
        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def map_many(self, labels: Sequence[str], batch_size: int = 512) -> None:
        uniq: List[str] = []
        uniq_norm: List[str] = []
        for label in labels:
            norm = normalize_label(label)
            if not norm or norm in self.cache:
                continue
            uniq.append(str(label))
            uniq_norm.append(norm)

        if not uniq:
            return

        prompts = [f"a photo of a {x}" for x in uniq]
        feat = self.encode_texts(prompts, batch_size=batch_size)
        sims = feat @ self.cat_emb.T
        top2_val, top2_idx = torch.topk(sims, k=min(2, sims.shape[1]), dim=1, largest=True, sorted=True)

        for i, norm in enumerate(uniq_norm):
            best = int(top2_idx[i, 0].item())
            second = int(top2_idx[i, 1].item()) if top2_idx.shape[1] > 1 else best
            best_sim = float(top2_val[i, 0].item())
            second_sim = float(top2_val[i, 1].item()) if top2_val.shape[1] > 1 else best_sim
            self.cache[norm] = (
                self.category_names[best],
                best_sim,
                float(best_sim - second_sim),
            )

    def map(self, label: str) -> Tuple[str, float, float]:
        key = normalize_label(label)
        if key not in self.cache:
            self.map_many([label])
        return self.cache[key]


def build_alias_map(category_names: Sequence[str], mode: str = "conservative") -> Dict[str, str]:
    base = {
        "aeroplane": "airplane",
        "motorbike": "motorcycle",
        "bike": "bicycle",
        "sofa": "couch",
        "cellphone": "cell phone",
        "mobile phone": "cell phone",
        "smartphone": "cell phone",
        "traffic signal": "traffic light",
        "trafficlight": "traffic light",
        "tvmonitor": "tv",
        "television": "tv",
        "diningtable": "dining table",
        "pottedplant": "potted plant",
        "hand bag": "handbag",
        "hair dryer": "hair drier",
    }
    if mode == "aggressive":
        base.update({"table": "dining table", "plant": "potted plant", "monitor": "tv"})

    category_norm = {normalize_label(x): x for x in category_names}
    alias: Dict[str, str] = {}
    for k, v in base.items():
        if normalize_label(v) in category_norm:
            alias[normalize_label(k)] = category_norm[normalize_label(v)]
    return alias

def apply_selective_semconf_filter_to_final_predictions(
    aligned: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Selective naming filter for semantic-neighbor-confusion cases.

    Policy:
    - keep normal predictions unchanged
    - if top-k mapped COCO labels are semantically unstable:
        topk_unique_mapped_ids >= semconf_unique_min
        and topk_same_mapped_ratio < semconf_same_ratio_thr
      then require support_prob >= semconf_support_thr

    This is intended as a reliability layer, not a new ranking score.
    """
    if int(getattr(args, "semconf_filter_enable", 0)) != 1:
        return aligned, {
            "semconf_filter_enable": 0,
            "semconf_filter_input": len(aligned),
            "semconf_filter_kept": len(aligned),
            "semconf_filter_dropped": 0,
        }

    support_thr = float(getattr(args, "semconf_support_thr", 0.80))
    same_ratio_thr = float(getattr(args, "semconf_same_ratio_thr", 0.60))
    unique_min = int(getattr(args, "semconf_unique_min", 2))

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []

    for row in aligned:
        try:
            unique_ids = int(row.get("topk_unique_mapped_ids", 0) or 0)
        except Exception:
            unique_ids = 0

        try:
            same_ratio = float(row.get("topk_same_mapped_ratio", 1.0) or 1.0)
        except Exception:
            same_ratio = 1.0

        try:
            support_prob = float(row.get("support_prob", -1.0))
        except Exception:
            support_prob = -1.0

        is_semconf = (unique_ids >= unique_min) and (same_ratio < same_ratio_thr)

        out = dict(row)
        out["semconf_filter_enable"] = 1
        out["semconf_filter_is_semconf"] = int(is_semconf)
        out["semconf_filter_support_thr"] = support_thr
        out["semconf_filter_same_ratio_thr"] = same_ratio_thr
        out["semconf_filter_unique_min"] = unique_min

        if is_semconf and support_prob < support_thr:
            out["semconf_filter_keep"] = 0
            out["semconf_filter_drop_reason"] = "semconf_low_support"
            dropped.append(out)
        else:
            out["semconf_filter_keep"] = 1
            out["semconf_filter_drop_reason"] = ""
            kept.append(out)

    stats = {
        "semconf_filter_enable": 1,
        "semconf_filter_support_thr": support_thr,
        "semconf_filter_same_ratio_thr": same_ratio_thr,
        "semconf_filter_unique_min": unique_min,
        "semconf_filter_input": len(aligned),
        "semconf_filter_kept": len(kept),
        "semconf_filter_dropped": len(dropped),
        "semconf_filter_semconf_total": sum(int(r.get("semconf_filter_is_semconf", 0)) for r in kept + dropped),
        "semconf_filter_note": "Semantic-confusion candidates require higher support probability. This corresponds to semconf_need_sp080 from improve_probe_v1.",
    }

    out_dir = Path(args.pred_aligned or args.pred_unmapped or args.align_stats or ".").parent
    dropped_path = str(out_dir / "pred_dropped_semconf_filter.jsonl")
    write_jsonl(dropped_path, dropped)
    stats["semconf_filter_dropped_path"] = dropped_path

    return kept, stats



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("align.py")

    p.add_argument("--gt", type=str, required=True)
    p.add_argument("--pred_open", default="./infer/open_words.json")

    p.add_argument("--pred_aligned", default="./align/pred_aligned_src4_realconfig.json")

    p.add_argument("--pred_unmapped", default="./align/pred_unmapped_src4_realconfig.json")

    p.add_argument("--align_stats", default="./align/align_stats_src4_realconfig.json")


    # support pool aliases: keep both old and new names for compatibility
    p.add_argument("--support_pool_in", type=str, default="")
    p.add_argument("--support_pool_out", type=str, default="")
    p.add_argument("--support_pool", type=str, default="")
    p.add_argument("--support_pool_aligned", type=str, default="")
    p.add_argument("--support_unmapped", type=str, default="")

    p.add_argument("--map_mode", type=str, default="M2", choices=["M0", "M1", "M2", "M3"])
    p.add_argument("--alias_mode", type=str, default="conservative", choices=["conservative", "aggressive"])
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--clip_model", default="ViT-L-14-336")

    p.add_argument("--clip_pretrained", default="openai")

    p.add_argument("--clip_text_thr", type=float, default=0.30)
    p.add_argument("--clip_margin_thr", type=float, default=0.02)

    # selective naming filter for semantic-neighbor confusion
    p.add_argument("--semconf_filter_enable", type=int, default=0)
    p.add_argument("--semconf_support_thr", type=float, default=0.80)
    p.add_argument("--semconf_same_ratio_thr", type=float, default=0.60)
    p.add_argument("--semconf_unique_min", type=int, default=2)


    p.add_argument("--pbar", type=int, default=1)
    p.add_argument("--launch_cmd", type=str, default="")


    args, unknown = p.parse_known_args()
    if unknown:
        log(f"[WARN] Ignored unknown args: {unknown}")

    if not args.support_pool_in and args.support_pool:
        args.support_pool_in = args.support_pool
    if not args.support_pool_out and args.support_pool_aligned:
        args.support_pool_out = args.support_pool_aligned
    return args


def make_mapper(gt_json: Dict[str, Any], args: argparse.Namespace):
    cats = gt_json["categories"]
    category_names = [c["name"] for c in cats]
    category_name_to_id = {c["name"]: int(c["id"]) for c in cats}
    norm_to_name = {normalize_label(c["name"]): c["name"] for c in cats}
    alias_map = build_alias_map(category_names, mode=args.alias_mode)

    clip_mapper = None
    if args.map_mode in ["M2", "M3"]:
        clip_mapper = ClipTextMapper(
            category_names=category_names,
            device=args.device,
            model_name=args.clip_model,
            pretrained=args.clip_pretrained,
        )
    return category_names, category_name_to_id, norm_to_name, alias_map, clip_mapper


def collect_labels_from_rows(rows: Sequence[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for row in rows:
        label = extract_open_label(row)
        if label and label not in seen:
            out.append(label)
            seen.add(label)

        row_topk = row.get("open_topk_labels", [])
        if isinstance(row_topk, list):
            for x in row_topk:
                s = str(x).strip()
                if s and s not in seen:
                    out.append(s)
                    seen.add(s)
    return out


def map_label_to_coco(
    label: str,
    norm_to_name: Dict[str, str],
    alias_map: Dict[str, str],
    clip_mapper: Optional[ClipTextMapper],
    category_name_to_id: Dict[str, int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    raw = str(label).strip()
    norm = normalize_label(raw)

    if not raw:
        return {"mapped": False, "method": "empty"}

    # M0 = exact only
    # M1 = exact + alias
    # M2 = exact + alias + conservative clip_nn
    # M3 = exact + alias + clip_nn + mild join-exactness
    if norm in norm_to_name:
        cat_name = norm_to_name[norm]
        return {
            "mapped": True,
            "method": "exact",
            "category_name": cat_name,
            "category_id": category_name_to_id[cat_name],
            "sim": 1.0,
            "margin": 1.0,
        }

    if args.map_mode in ["M1", "M2", "M3"] and norm in alias_map:
        cat_name = alias_map[norm]
        return {
            "mapped": True,
            "method": "alias",
            "category_name": cat_name,
            "category_id": category_name_to_id[cat_name],
            "sim": 1.0,
            "margin": 1.0,
        }

    if args.map_mode == "M3":
        joined = norm.replace(" ", "")
        for k, cat_name in norm_to_name.items():
            if joined == k.replace(" ", ""):
                return {
                    "mapped": True,
                    "method": "join_exact",
                    "category_name": cat_name,
                    "category_id": category_name_to_id[cat_name],
                    "sim": 1.0,
                    "margin": 1.0,
                }

    if args.map_mode in ["M2", "M3"] and clip_mapper is not None:
        cat_name, sim, margin = clip_mapper.map(raw)
        sim_thr = float(args.clip_text_thr)
        margin_thr = float(args.clip_margin_thr)
        if args.map_mode == "M3":
            sim_thr = sim_thr - 0.01
            margin_thr = max(0.0, margin_thr - 0.01)
        if sim >= sim_thr and margin >= margin_thr:
            return {
                "mapped": True,
                "method": "clip_nn",
                "category_name": cat_name,
                "category_id": category_name_to_id[cat_name],
                "sim": float(sim),
                "margin": float(margin),
            }
        return {"mapped": False, "method": "clip_reject", "sim": float(sim), "margin": float(margin)}

    return {"mapped": False, "method": "unmapped"}


def align_topk_labels(
    labels: Sequence[str],
    mapper_args: Tuple[Dict[str, str], Dict[str, str], Optional[ClipTextMapper], Dict[str, int], argparse.Namespace],
) -> Dict[str, Any]:
    norm_to_name, alias_map, clip_mapper, category_name_to_id, args = mapper_args
    mapped_ids: List[Optional[int]] = []
    mapped_names: List[Optional[str]] = []
    mapped_methods: List[str] = []

    for label in labels:
        info = map_label_to_coco(label, norm_to_name, alias_map, clip_mapper, category_name_to_id, args)
        if info.get("mapped", False):
            mapped_ids.append(int(info["category_id"]))
            mapped_names.append(str(info["category_name"]))
        else:
            mapped_ids.append(None)
            mapped_names.append(None)
        mapped_methods.append(str(info.get("method", "")))

    valid_ids = [x for x in mapped_ids if x is not None]
    top1_id = mapped_ids[0] if mapped_ids else None
    same_top1 = 0
    denom = 0
    for cid in mapped_ids:
        if cid is not None:
            denom += 1
            if top1_id is not None and cid == top1_id:
                same_top1 += 1

    return {
        "open_topk_mapped_ids": mapped_ids,
        "open_topk_mapped_names": mapped_names,
        "open_topk_map_methods": mapped_methods,
        "topk_unique_mapped_ids": len(set(valid_ids)),
        "topk_same_mapped_ratio": round(float(same_top1 / denom), 6) if denom > 0 else 0.0,
        "topk_all_unmapped": int(len(valid_ids) == 0),
    }


def copy_extra_fields(row: Dict[str, Any], out: Dict[str, Any], exclude: Sequence[str]) -> None:
    excl = set(exclude)
    for k, v in row.items():
        if k not in excl:
            out[k] = v


def align_final_predictions(
    pred_rows: List[Dict[str, Any]],
    norm_to_name: Dict[str, str],
    alias_map: Dict[str, str],
    clip_mapper: Optional[ClipTextMapper],
    category_name_to_id: Dict[str, int],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    aligned: List[Dict[str, Any]] = []
    unmapped: List[Dict[str, Any]] = []
    stats = Counter()

    mapper_args = (norm_to_name, alias_map, clip_mapper, category_name_to_id, args)

    for row in iter_with_pbar(pred_rows, desc="align-pred", use_pbar=bool(args.pbar)):
        open_label = extract_open_label(row)
        info = map_label_to_coco(open_label, norm_to_name, alias_map, clip_mapper, category_name_to_id, args)
        stats[str(info.get("method", "unknown"))] += 1

        row_topk = row.get("open_topk_labels", [])
        topk_info = align_topk_labels(row_topk, mapper_args) if isinstance(row_topk, list) and row_topk else {}

        if not info.get("mapped", False):
            out = dict(row)
            out.update(
                {
                    "open_label": open_label,
                    "align_mapped": 0,
                    "mapped": 0,
                    "mapped_status": "unmapped",
                    "unmapped_reason": info.get("method", "unmapped"),
                    "align_method": info.get("method", "unmapped"),
                    "align_sim": info.get("sim"),
                    "align_margin": info.get("margin"),
                    "aligned_category_id": None,
                    "aligned_category_name": None,
                    "mapped_category_id": None,
                    "mapped_category_name": None,
                    "align_trainable": 0,
                }
            )
            out.update(topk_info)
            unmapped.append(out)
            continue


        out = {
            "image_id": int(row["image_id"]),
            "bbox": extract_bbox_xywh(row),
            "score": float(row.get("score", row.get("rank_score", row.get("score_base", 0.0)))),
            "category_id": int(info["category_id"]),
            "category_name": str(info["category_name"]),
            "open_label": open_label,
            "align_mapped": 1,
            "align_method": info.get("method", "exact"),
            "align_sim": info.get("sim"),
            "align_margin": info.get("margin"),
            "aligned_category_id": int(info["category_id"]),
            "aligned_category_name": str(info["category_name"]),
            "mapped_category_id": int(info["category_id"]),
            "mapped_category_name": str(info["category_name"]),
            "mapped": 1,
            "mapped_status": "mapped",
            "unmapped_reason": None,
            "align_trainable": 1,

        }
        copy_extra_fields(row, out, exclude=["image_id", "bbox", "score", "category_id", "category_name"])
        out.update(topk_info)
        aligned.append(out)

    out_stats = {
        "pred_total": len(pred_rows),
        "pred_aligned": len(aligned),
        "pred_unmapped": len(unmapped),
        "pred_map_method_count": dict(stats),
    }


    return aligned, unmapped, out_stats


def align_support_pool(
    pool_rows: List[Dict[str, Any]],
    norm_to_name: Dict[str, str],
    alias_map: Dict[str, str],
    clip_mapper: Optional[ClipTextMapper],
    category_name_to_id: Dict[str, int],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    aligned_rows: List[Dict[str, Any]] = []
    unmapped_rows: List[Dict[str, Any]] = []
    stats = Counter()

    mapper_args = (
        norm_to_name,
        alias_map,
        clip_mapper,
        category_name_to_id,
        args,
    )

    for row in iter_with_pbar(
        pool_rows,
        desc="align-support",
        use_pbar=bool(args.pbar),
    ):
        open_label = extract_open_label(row)

        info = map_label_to_coco(
            open_label,
            norm_to_name,
            alias_map,
            clip_mapper,
            category_name_to_id,
            args,
        )
        stats[str(info.get("method", "unknown"))] += 1

        row_topk = row.get("open_topk_labels", [])
        topk_info = (
            align_topk_labels(row_topk, mapper_args)
            if isinstance(row_topk, list) and row_topk
            else {}
        )

        out = dict(row)
        out["open_label"] = open_label
        out["align_mapped"] = int(bool(info.get("mapped", False)))
        out["align_method"] = info.get("method", "unmapped")
        out["align_sim"] = info.get("sim")
        out["align_margin"] = info.get("margin")
        out["aligned_category_id"] = (
            int(info["category_id"])
            if info.get("mapped", False)
            else None
        )
        out["aligned_category_name"] = (
            str(info["category_name"])
            if info.get("mapped", False)
            else None
        )
        out["align_trainable"] = int(bool(info.get("mapped", False)))
        out["mapped"] = int(bool(info.get("mapped", False)))
        out["mapped_status"] = "mapped" if bool(info.get("mapped", False)) else "unmapped"
        out["unmapped_reason"] = None if bool(info.get("mapped", False)) else info.get("method", "unmapped")
        out["mapped_category_id"] = out["aligned_category_id"]
        out["mapped_category_name"] = out["aligned_category_name"]



        if topk_info:
            out.update(topk_info)

        aligned_rows.append(out)

        if int(out.get("align_mapped", 0)) == 0:
            unmapped_rows.append(out)

    out_stats = {
        "support_total": len(pool_rows),
        "support_aligned": len(pool_rows) - len(unmapped_rows),
        "support_unmapped": len(unmapped_rows),
        "support_map_method_count": dict(stats),
    }

    return aligned_rows, unmapped_rows, out_stats



def main() -> None:
    args = parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    launch_base = args.pred_aligned or args.support_pool_out or args.align_stats or args.pred_open or args.support_pool_in
    if launch_base:
        save_launch_meta(str(Path(launch_base).parent), args)

    gt_json = read_json(args.gt)

    _, category_name_to_id, norm_to_name, alias_map, clip_mapper = make_mapper(gt_json, args)

    stats_out: Dict[str, Any] = {
        "map_mode": args.map_mode,
        "alias_mode": args.alias_mode,
        "clip_text_thr": float(args.clip_text_thr),
        "clip_margin_thr": float(args.clip_margin_thr),
    }

    pred_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []

    if args.pred_open and os.path.isfile(args.pred_open):
        pred_rows = read_json(args.pred_open)

    if args.support_pool_in and os.path.isfile(args.support_pool_in):
        pool_rows = read_jsonl(args.support_pool_in)

    if clip_mapper is not None:
        all_labels = collect_labels_from_rows(pred_rows) + collect_labels_from_rows(pool_rows)
        clip_mapper.map_many(all_labels, batch_size=512)

    if pred_rows:
        aligned, unmapped, pred_stats = align_final_predictions(
            pred_rows=pred_rows,
            norm_to_name=norm_to_name,
            alias_map=alias_map,
            clip_mapper=clip_mapper,
            category_name_to_id=category_name_to_id,
            args=args,
        )

        if not args.pred_aligned:
            args.pred_aligned = str(Path(args.pred_open).with_name("pred_aligned_coco80.json"))

        if not args.pred_unmapped:
            args.pred_unmapped = str(Path(args.pred_open).with_name("pred_unmapped.json"))

        pred_stats["pred_aligned_final"] = len(aligned)
        pred_stats["pred_unmapped_final"] = len(unmapped)


        aligned, semconf_filter_stats = apply_selective_semconf_filter_to_final_predictions(
            aligned=aligned,
            args=args,
        )
        pred_stats.update(semconf_filter_stats)

        # Update final count after optional selective filter.
        pred_stats["pred_aligned_final_after_selective_filter"] = len(aligned)

        write_json(args.pred_aligned, aligned)
        write_json(args.pred_unmapped, unmapped)

        stats_out.update(pred_stats)


    if pool_rows:
        aligned_rows, unmapped_rows, support_stats = align_support_pool(
            pool_rows=pool_rows,
            norm_to_name=norm_to_name,
            alias_map=alias_map,
            clip_mapper=clip_mapper,
            category_name_to_id=category_name_to_id,
            args=args,
        )
        if not args.support_pool_out:
            args.support_pool_out = str(Path(args.support_pool_in).with_name("support_pool_aligned.jsonl"))
        write_jsonl(args.support_pool_out, aligned_rows)

        if not args.support_unmapped:
            args.support_unmapped = str(Path(args.support_pool_in).with_name("support_unmapped.jsonl"))
        write_jsonl(args.support_unmapped, unmapped_rows)
        stats_out.update(support_stats)

    if args.align_stats:
        write_json(args.align_stats, stats_out)
    else:
        base_dir = Path(args.pred_aligned or args.support_pool_out or ".").parent
        write_json(str(base_dir / "align_stats.json"), stats_out)

    log("[DONE] alignment finished")
    if args.pred_aligned:
        log(f"pred_aligned      : {args.pred_aligned}")
    if args.support_pool_out:
        log(f"support_pool_out  : {args.support_pool_out}")


if __name__ == "__main__":
    main()
