#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
4_support_pool.py

Teacher-style candidate-level support pool builder with optional real feature enrichment.

Default mode:
  - Reads candidate dump JSONL.
  - Adds support labels using GT:
      SUPPORTED / SEMANTIC_MISMATCH / BACKGROUND / UNMAPPED_*
  - Writes:
      support_labeled.jsonl
      support_pool_teacher.jsonl
      support_pool_stats.json
  - Does not require GPU.

Enriched mode:
  --enrich_enable 1
  --images <image_dir>
  --faiss_dir <dir with vocab.txt and T.npy>
  --device cuda:0

When enriched mode is enabled, the script re-opens each image and recomputes
teacher-style evidence features with CLIP:
  - crop_consistency
  - jitter_consistency
  - open_topk_entropy
  - open_top1_vs_topk_mean_gap
  - open_top1_vs_coco_logit_gap
  - yolo_clip_agree, using proposal class if available; otherwise coco80_name fallback

This lets us absorb the teacher support-pool advantages without modifying inference.py.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np


FEATURES = [
    "objectness",
    "clip_p1",
    "open_top1_logit",
    "margin_open_logit",
    "coco80_pmax",
    "margin80",
    "gate_score80",
    "neg_margin_logit",
    "area_ratio",
    "small_mask",
    "yolo_clip_agree",
    "crop_consistency",
    "jitter_consistency",
    "open_topk_entropy",
    "open_top1_vs_topk_mean_gap",
    "open_top1_vs_coco_logit_gap",
    "score_base",
]


COCO80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]


COCO80_ALIASES = {
    "airplane": ["airplane", "plane", "aircraft", "aeroplane"],
    "bicycle": ["bicycle", "bike"],
    "motorcycle": ["motorcycle", "motorbike"],
    "couch": ["couch", "sofa"],
    "tv": ["tv", "television", "monitor"],
    "cell phone": ["cell phone", "mobile phone", "smartphone", "cellphone"],
    "dining table": ["dining table", "table"],
    "potted plant": ["potted plant", "plant", "house plant"],
    "teddy bear": ["teddy bear", "stuffed animal", "plush toy"],
    "handbag": ["handbag", "purse", "bag"],
    "backpack": ["backpack", "rucksack"],
    "truck": ["truck", "lorry"],
    "boat": ["boat", "ship", "vessel"],
    "sports ball": ["sports ball", "ball"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "mitt"],
    "tennis racket": ["tennis racket", "tennis racquet"],
    "wine glass": ["wine glass", "goblet"],
    "microwave": ["microwave", "microwave oven"],
    "refrigerator": ["refrigerator", "fridge"],
    "hair drier": ["hair drier", "hair dryer", "hairdryer"],
}


def log(msg):
    print(msg, flush=True)


def safe_float(x, default=0.0):
    if x is None:
        return float(default)
    if isinstance(x, bool):
        return float(int(x))
    try:
        if isinstance(x, str) and x.strip() == "":
            return float(default)
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def safe_int(x, default=-1):
    try:
        if x in [None, "", "None"]:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


def normalize_name(text):
    s = str(text or "").strip().lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())

    if s.endswith("ies") and len(s) > 4:
        s = s[:-3] + "y"
    elif s.endswith("ses") and len(s) > 4:
        s = s[:-2]
    elif s.endswith("s") and not s.endswith("ss") and len(s) > 3:
        s = s[:-1]

    return s


def alias_set(name):
    n = normalize_name(name)
    vals = set()
    if n:
        vals.add(n)

    for k, xs in COCO80_ALIASES.items():
        kk = normalize_name(k)
        xx = set(normalize_name(x) for x in xs)
        if n == kk or n in xx:
            vals.add(kk)
            vals.update(xx)

    return vals


def names_agree(a, b):
    aa = alias_set(a)
    bb = alias_set(b)

    if aa and bb and (aa & bb):
        return True

    sa = normalize_name(a)
    sb = normalize_name(b)

    if not sa or not sb:
        return False

    if sa == sb:
        return True

    if len(sa) >= 4 and len(sb) >= 4 and (sa in sb or sb in sa):
        return True

    return False


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = [float(x) for x in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def xywh_to_xyxy(box):
    x, y, w, h = [float(x) for x in box]
    return [x, y, x + max(0.0, w), y + max(0.0, h)]


def get_bbox_xywh(row):
    b = row.get("bbox", None)
    if isinstance(b, list) and len(b) == 4:
        return [float(x) for x in b]

    b2 = row.get("bbox_xyxy", row.get("box_xyxy", None))
    if isinstance(b2, list) and len(b2) == 4:
        return xyxy_to_xywh(b2)

    return [0.0, 0.0, 1.0, 1.0]


def get_bbox_xyxy(row):
    b = row.get("bbox_xyxy", row.get("box_xyxy", None))
    if isinstance(b, list) and len(b) == 4:
        return [float(x) for x in b]

    b2 = row.get("bbox", None)
    if isinstance(b2, list) and len(b2) == 4:
        return xywh_to_xyxy(b2)

    return [0.0, 0.0, 1.0, 1.0]


def iou_xywh(a, b):
    ax, ay, aw, ah = [float(x) for x in a]
    bx, by, bw, bh = [float(x) for x in b]

    ax2 = ax + max(0.0, aw)
    ay2 = ay + max(0.0, ah)
    bx2 = bx + max(0.0, bw)
    by2 = by + max(0.0, bh)

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter

    if union <= 1e-9:
        return 0.0

    return inter / union


def load_gt(gt_path):
    gt = read_json(gt_path)

    cat_id_to_name = {}
    name_to_cat_id = {}

    for c in gt.get("categories", []):
        cid = int(c["id"])
        name = str(c["name"])
        cat_id_to_name[cid] = name

        name_to_cat_id[normalize_name(name)] = cid
        for x in alias_set(name):
            if x:
                name_to_cat_id[x] = cid

    gt_by_img = defaultdict(list)

    for a in gt.get("annotations", []):
        if int(a.get("iscrowd", 0)) == 1:
            continue
        if "bbox" not in a:
            continue

        gt_by_img[int(a["image_id"])].append(
            {
                "bbox": [float(x) for x in a["bbox"]],
                "category_id": int(a["category_id"]),
            }
        )

    image_file_to_id = {}
    id_to_file = {}

    for im in gt.get("images", []):
        iid = int(im["id"])
        fn = str(im.get("file_name", ""))

        if fn:
            image_file_to_id[fn] = iid
            image_file_to_id[Path(fn).name] = iid
            id_to_file[iid] = Path(fn).name

    return gt_by_img, cat_id_to_name, name_to_cat_id, image_file_to_id, id_to_file


def resolve_candidate_category(row, name_to_cat_id, use_coco80_fallback):
    for k in ["mapped_category_id", "aligned_category_id", "category_id"]:
        if k in row and row.get(k) not in [None, "", "None"]:
            try:
                return int(row.get(k)), k
            except Exception:
                pass

    label = row.get("label", row.get("open_label", row.get("name", "")))
    n = normalize_name(label)

    if n in name_to_cat_id:
        return int(name_to_cat_id[n]), "label"

    if int(use_coco80_fallback) == 1:
        coco = row.get("coco80_name", "")
        cn = normalize_name(coco)
        if cn in name_to_cat_id:
            return int(name_to_cat_id[cn]), "coco80_fallback"

    return None, "unmapped"


def softmax_np(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x

    x = x - np.max(x)
    e = np.exp(x)
    return e / max(1e-12, float(e.sum()))


def entropy_from_prob(prob):
    arr = np.asarray(prob, dtype=np.float64)
    if arr.size == 0:
        return 0.0

    arr = np.clip(arr, 1e-12, 1.0)
    arr = arr / max(1e-12, float(arr.sum()))
    return float(-(arr * np.log(arr)).sum())


def derive_existing_features(row):
    if "score_base" not in row or row.get("score_base") is None:
        if "base_score" in row:
            row["score_base"] = safe_float(row.get("base_score"))
        elif "score" in row:
            row["score_base"] = safe_float(row.get("score"))
        else:
            row["score_base"] = safe_float(row.get("objectness")) * safe_float(row.get("clip_p1"))

    if "open_topk_entropy" not in row or row.get("open_topk_entropy") is None:
        probs = row.get("topk_probs", row.get("open_topk_probs", None))
        if isinstance(probs, list) and len(probs) > 0:
            p = np.asarray([safe_float(x) for x in probs], dtype=np.float64)
            if p.sum() > 0:
                p = p / p.sum()
                row["open_topk_entropy"] = entropy_from_prob(p)

    if "open_top1_vs_topk_mean_gap" not in row or row.get("open_top1_vs_topk_mean_gap") is None:
        logits = row.get("topk_logits", row.get("open_topk_logits", None))
        if isinstance(logits, list) and len(logits) > 1:
            vals = np.asarray([safe_float(x) for x in logits], dtype=np.float64)
            row["open_top1_vs_topk_mean_gap"] = float(vals[0] - vals[1:].mean())

    if "yolo_clip_agree" not in row or row.get("yolo_clip_agree") is None:
        label = row.get("label", row.get("open_label", ""))
        proposal_name = row.get("proposal_cls_name", row.get("yolo_cls_name", ""))

        if proposal_name:
            row["yolo_clip_agree"] = 1.0 if names_agree(proposal_name, label) else 0.0
            row["yolo_clip_agree_source"] = "proposal_cls_name"
        else:
            coco = row.get("coco80_name", "")
            row["yolo_clip_agree"] = 1.0 if names_agree(coco, label) else 0.0
            row["yolo_clip_agree_source"] = "coco80_name_fallback"

    return row


def clip_box_xyxy(box, w, h):
    x1, y1, x2, y2 = [float(v) for v in box]

    x1 = max(0.0, min(x1, w - 1))
    y1 = max(0.0, min(y1, h - 1))
    x2 = max(0.0, min(x2, w - 1))
    y2 = max(0.0, min(y2, h - 1))

    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)

    return [x1, y1, x2, y2]


def expand_box(box, ratio, w, h):
    x1, y1, x2, y2 = [float(v) for v in box]

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    nbw = bw * (1.0 + 2.0 * float(ratio))
    nbh = bh * (1.0 + 2.0 * float(ratio))

    return clip_box_xyxy(
        [cx - nbw / 2.0, cy - nbh / 2.0, cx + nbw / 2.0, cy + nbh / 2.0],
        w,
        h,
    )


def jitter_boxes(box, w, h, jitter_ratio):
    x1, y1, x2, y2 = [float(v) for v in box]

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    dx = bw * float(jitter_ratio)
    dy = bh * float(jitter_ratio)

    boxes = [
        [x1 - dx, y1, x2 - dx, y2],
        [x1 + dx, y1, x2 + dx, y2],
        [x1, y1 - dy, x2, y2 - dy],
        [x1, y1 + dy, x2, y2 + dy],
    ]

    return [clip_box_xyxy(b, w, h) for b in boxes]


def resolve_image_path(row, images_dir, id_to_file):
    src = row.get("source_image", "")
    if src and os.path.isfile(str(src)):
        return str(src)

    fn = str(row.get("file_name", ""))

    if fn:
        p = Path(images_dir) / fn
        if p.is_file():
            return str(p)

        p = Path(images_dir) / Path(fn).name
        if p.is_file():
            return str(p)

    try:
        iid = int(row.get("image_id"))
        if iid in id_to_file:
            p = Path(images_dir) / id_to_file[iid]
            if p.is_file():
                return str(p)
    except Exception:
        pass

    return ""


def build_coco80_text_features(model, tokenizer, device, use_fp16, dtype, prompt_ens=1):
    import torch
    import torch.nn.functional as F

    templates = ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if int(prompt_ens) == 1 else ["{}"]

    all_vecs = []

    with torch.inference_mode():
        for name in COCO80_NAMES:
            aliases = COCO80_ALIASES.get(name, [name])
            text_list = []

            for a in aliases:
                for t in templates:
                    text_list.append(t.format(a))

            tok = tokenizer(text_list).to(device)

            with torch.autocast(device_type=device.type, enabled=use_fp16):
                e = model.encode_text(tok)

            e = F.normalize(e.float(), dim=-1)
            v = e.mean(dim=0)
            v = F.normalize(v.view(1, -1), dim=-1).squeeze(0)
            all_vecs.append(v)

    return torch.stack(all_vecs, dim=0).to(dtype=dtype)


def enrich_rows_with_clip(rows, args, id_to_file):
    try:
        import cv2
        import torch
        import torch.nn.functional as F
        import open_clip
    except Exception as e:
        raise RuntimeError(f"enrich_enable=1 requires cv2, torch, open_clip. Import failed: {e}")

    device = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    use_fp16 = bool(int(args.fp16) == 1 and device.type == "cuda")
    dtype = torch.float16 if use_fp16 else torch.float32

    log(f"[ENRICH] device={device} fp16={use_fp16}")
    log(f"[ENRICH] loading CLIP {args.clip_arch} / {args.clip_ckpt}")

    model, _, _ = open_clip.create_model_and_transforms(
        args.clip_arch,
        pretrained=args.clip_ckpt,
        device=device,
    )
    model.eval().to(device)

    if use_fp16:
        model.half()

    tokenizer = open_clip.get_tokenizer(args.clip_arch)

    faiss_dir = Path(args.faiss_dir)
    vocab_path = faiss_dir / "vocab.txt"
    text_path = faiss_dir / "T.npy"

    if not vocab_path.is_file() or not text_path.is_file():
        raise FileNotFoundError(f"Need vocab.txt and T.npy under faiss_dir: {faiss_dir}")

    vocab = [x.strip() for x in vocab_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    T = np.load(str(text_path)).astype(np.float32)
    T = T / np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-12, None)
    T_t = torch.from_numpy(T).to(device=device, dtype=dtype)

    log(f"[ENRICH] open vocab={len(vocab)} dim={T.shape[1]}")
    log("[ENRICH] building COCO80 text features")
    T80_t = build_coco80_text_features(
        model=model,
        tokenizer=tokenizer,
        device=device,
        use_fp16=use_fp16,
        dtype=dtype,
        prompt_ens=int(args.coco80_prompt_ens),
    )

    size = 336 if "336" in str(args.clip_arch) else (384 if "384" in str(args.clip_arch) else 224)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def crop_resize_rgb(img_bgr, box):
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = clip_box_xyxy(box, w, h)
        x1, y1, x2, y2 = [int(round(v)) for v in [x1, y1, x2, y2]]

        if x2 <= x1 or y2 <= y1:
            roi = img_bgr[max(0, y1):max(1, y1 + 1), max(0, x1):max(1, x1 + 1)]
        else:
            roi = img_bgr[y1:y2, x1:x2]

        roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_CUBIC)
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        return roi

    def encode_crops(crops):
        outs = []
        bs = max(1, int(args.enrich_batch_size))

        for st in range(0, len(crops), bs):
            arr = np.stack(crops[st:st + bs], axis=0)
            x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)

            if device.type == "cuda":
                x = x.pin_memory()

            x = x.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
            x = x.div_(255.0)
            x = (x - mean) / std
            x = x.to(dtype=dtype)

            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_fp16):
                f = model.encode_image(x)

            f = F.normalize(f.float(), dim=-1)
            outs.append(f)

        return torch.cat(outs, dim=0)

    def topk_text(feats, topk):
        topk = max(1, int(topk))
        chunk = max(1000, int(args.text_chunk_size))

        best_scores = None
        best_ids = None

        for st in range(0, T_t.shape[0], chunk):
            ed = min(T_t.shape[0], st + chunk)

            sims = (feats.to(dtype=T_t.dtype) @ T_t[st:ed].t()).float() / max(1e-6, float(args.temperature))
            vals, ids = torch.topk(sims, k=min(topk, sims.shape[1]), dim=1)
            ids = ids + st

            if best_scores is None:
                best_scores = vals
                best_ids = ids
            else:
                cat_scores = torch.cat([best_scores, vals], dim=1)
                cat_ids = torch.cat([best_ids, ids], dim=1)

                vals2, idx2 = torch.topk(cat_scores, k=topk, dim=1)
                ids2 = torch.gather(cat_ids, 1, idx2)

                best_scores = vals2
                best_ids = ids2

        return best_scores, best_ids

    by_img = defaultdict(list)

    for idx, r in enumerate(rows):
        by_img[int(r.get("image_id", -1))].append((idx, r))

    enriched_counter = Counter()
    fail_counter = Counter()

    total_img = len(by_img)
    t0 = time.time()

    for img_count, (image_id, items) in enumerate(by_img.items(), 1):
        if int(args.enrich_max_images) > 0 and img_count > int(args.enrich_max_images):
            break

        img_path = resolve_image_path(items[0][1], args.images, id_to_file)

        if not img_path:
            fail_counter["missing_image_path"] += len(items)
            continue

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            fail_counter["cv2_read_failed"] += len(items)
            continue

        h, w = img.shape[:2]

        chunk_n = max(1, int(args.enrich_candidates_per_chunk))

        for st_item in range(0, len(items), chunk_n):
            part = items[st_item:st_item + chunk_n]

            crops = []
            meta = []

            for idx, r in part:
                box = get_bbox_xyxy(r)
                base = clip_box_xyxy(box, w, h)
                pad = expand_box(base, float(args.consistency_pad), w, h)
                jitters = jitter_boxes(base, w, h, float(args.jitter_ratio))

                crops.append(crop_resize_rgb(img, base))
                meta.append((idx, "base"))

                crops.append(crop_resize_rgb(img, pad))
                meta.append((idx, "pad"))

                for j, jb in enumerate(jitters):
                    crops.append(crop_resize_rgb(img, jb))
                    meta.append((idx, f"jitter{j}"))

            if not crops:
                continue

            feats = encode_crops(crops)

            top_vals, top_ids = topk_text(feats, int(args.enrich_topk))

            with torch.inference_mode():
                coco_logits = (feats.to(dtype=T80_t.dtype) @ T80_t.t()).float() / max(1e-6, float(args.temperature))
                coco_max = coco_logits.max(dim=1).values
                coco_argmax = coco_logits.argmax(dim=1)

            per = defaultdict(dict)

            for pos, (idx, kind) in enumerate(meta):
                per[idx][kind] = {
                    "feat": feats[pos].detach().cpu().numpy().astype(np.float32),
                    "top_vals": top_vals[pos].detach().cpu().numpy().astype(np.float32),
                    "top_ids": top_ids[pos].detach().cpu().numpy().astype(np.int64),
                    "coco_max": float(coco_max[pos].item()),
                    "coco_argmax": int(coco_argmax[pos].item()),
                }

            for idx, r in part:
                d = per.get(idx, {})

                if "base" not in d:
                    fail_counter["missing_base_feat"] += 1
                    continue

                base = d["base"]
                base_feat = base["feat"]
                base_norm = np.linalg.norm(base_feat) + 1e-12

                base_top_id = int(base["top_ids"][0])
                vals = base["top_vals"].astype(np.float64)
                probs = softmax_np(vals)

                r["open_topk_entropy"] = entropy_from_prob(probs)
                enriched_counter["open_topk_entropy"] += 1

                if len(vals) > 1:
                    r["open_top1_vs_topk_mean_gap"] = float(vals[0] - vals[1:].mean())
                else:
                    r["open_top1_vs_topk_mean_gap"] = 0.0
                enriched_counter["open_top1_vs_topk_mean_gap"] += 1

                r["open_top1_vs_coco_logit_gap"] = float(vals[0] - base["coco_max"])
                enriched_counter["open_top1_vs_coco_logit_gap"] += 1

                r["enriched_open_top1_label"] = vocab[base_top_id] if 0 <= base_top_id < len(vocab) else ""
                r["enriched_open_top1_logit"] = float(vals[0])
                r["enriched_open_topk_ids"] = [int(x) for x in base["top_ids"].tolist()]
                r["enriched_open_topk_logits"] = [float(x) for x in vals.tolist()]
                r["enriched_open_topk_probs"] = [float(x) for x in probs.tolist()]
                r["enriched_coco80_top1_id"] = int(base["coco_argmax"])
                r["enriched_coco80_top1_name"] = COCO80_NAMES[int(base["coco_argmax"])] if 0 <= int(base["coco_argmax"]) < len(COCO80_NAMES) else ""
                r["enriched_coco80_top1_logit"] = float(base["coco_max"])

                if "pad" in d:
                    pad_feat = d["pad"]["feat"]
                    cos = float(np.dot(base_feat, pad_feat) / (base_norm * (np.linalg.norm(pad_feat) + 1e-12)))
                    r["crop_consistency"] = max(0.0, min(1.0, cos))
                    enriched_counter["crop_consistency"] += 1

                jit = [d[k] for k in sorted(d.keys()) if k.startswith("jitter")]

                if jit:
                    same = []
                    coss = []

                    for jj in jit:
                        jf = jj["feat"]
                        coss.append(float(np.dot(base_feat, jf) / (base_norm * (np.linalg.norm(jf) + 1e-12))))
                        same.append(1.0 if int(jj["top_ids"][0]) == base_top_id else 0.0)

                    mean_cos = max(0.0, min(1.0, float(np.mean(coss))))
                    same_ratio = float(np.mean(same))
                    r["jitter_consistency"] = float(args.jitter_cos_weight) * mean_cos + (1.0 - float(args.jitter_cos_weight)) * same_ratio
                    enriched_counter["jitter_consistency"] += 1
                    r["jitter_consistency_mean_cos"] = mean_cos
                    r["jitter_consistency_same_top1_ratio"] = same_ratio

                label = r.get("label", r.get("open_label", ""))
                proposal_name = r.get("proposal_cls_name", r.get("yolo_cls_name", ""))

                if not proposal_name:
                    pid = safe_int(r.get("proposal_cls_id", r.get("yolo_cls", -1)), -1)
                    if 0 <= pid < len(COCO80_NAMES):
                        proposal_name = COCO80_NAMES[pid]

                if proposal_name:
                    r["yolo_clip_agree"] = 1.0 if names_agree(proposal_name, label) else 0.0
                    r["yolo_clip_agree_source"] = "proposal_cls_name_or_id"
                else:
                    coco = r.get("coco80_name", r.get("enriched_coco80_top1_name", ""))
                    r["yolo_clip_agree"] = 1.0 if names_agree(coco, label) else 0.0
                    r["yolo_clip_agree_source"] = "coco80_name_fallback"

                enriched_counter["yolo_clip_agree"] += 1

        if int(args.progress_every) > 0 and (img_count % int(args.progress_every) == 0 or img_count == total_img):
            dt = time.time() - t0
            log(f"[ENRICH] images {img_count}/{total_img} elapsed={dt:.1f}s")

    return dict(enriched_counter), dict(fail_counter)


def add_support_labels(rows, gt_by_img, cat_id_to_name, name_to_cat_id, iou_thr, use_coco80_fallback):
    state_counter = Counter()
    support_trainable_counter = Counter()
    support_target_counter = Counter()
    mapped_by_counter = Counter()
    feature_imputed_counter = Counter()

    out = []

    for r0 in rows:
        r = dict(r0)
        r = derive_existing_features(r)

        image_id = int(r.get("image_id", -1))
        bbox = get_bbox_xywh(r)

        mapped_cat, mapped_by = resolve_candidate_category(r, name_to_cat_id, use_coco80_fallback)
        mapped_by_counter[mapped_by] += 1

        best_any_iou = 0.0
        best_any_category_id = None
        best_same_iou = 0.0

        for g in gt_by_img.get(image_id, []):
            iou = iou_xywh(bbox, g["bbox"])

            if iou > best_any_iou:
                best_any_iou = iou
                best_any_category_id = int(g["category_id"])

            if mapped_cat is not None and int(g["category_id"]) == int(mapped_cat):
                if iou > best_same_iou:
                    best_same_iou = iou

        if mapped_cat is None:
            if best_any_iou >= float(iou_thr):
                state = "UNMAPPED_OVERLAP"
            else:
                state = "UNMAPPED_BACKGROUND"

            support_trainable = 0
            support_target = None
        else:
            if best_same_iou >= float(iou_thr):
                state = "SUPPORTED"
                support_trainable = 1
                support_target = 1
            elif best_any_iou >= float(iou_thr):
                state = "SEMANTIC_MISMATCH"
                support_trainable = 1
                support_target = 0
            else:
                state = "BACKGROUND"
                support_trainable = 1
                support_target = 0

        r["bbox"] = bbox
        r["mapped_category_id"] = mapped_cat
        r["aligned_category_id"] = mapped_cat
        r["mapped_category_name"] = cat_id_to_name.get(mapped_cat, None) if mapped_cat is not None else None
        r["aligned_category_name"] = cat_id_to_name.get(mapped_cat, None) if mapped_cat is not None else None
        r["mapped_by"] = mapped_by

        r["best_any_iou"] = float(best_any_iou)
        r["best_any_category_id"] = best_any_category_id
        r["best_any_category_name"] = cat_id_to_name.get(best_any_category_id, None) if best_any_category_id is not None else None
        r["best_same_iou"] = float(best_same_iou)

        r["support_state"] = state
        r["support_trainable"] = int(support_trainable)
        r["support_target"] = None if support_target is None else int(support_target)

        for feat in FEATURES:
            if feat not in r or r.get(feat) is None:
                if feat in ["crop_consistency", "jitter_consistency"]:
                    r[feat] = 1.0
                else:
                    r[feat] = 0.0
                feature_imputed_counter[feat] += 1
            else:
                r[feat] = safe_float(r.get(feat), 0.0)

        state_counter[state] += 1
        support_trainable_counter[str(int(support_trainable))] += 1

        if support_target is not None:
            support_target_counter[str(int(support_target))] += 1

        out.append(r)

    counters = {
        "state_counter": dict(state_counter),
        "support_trainable_counter": dict(support_trainable_counter),
        "support_target_counter": dict(support_target_counter),
        "mapped_by_counter": dict(mapped_by_counter),
        "feature_imputed_counter": dict(feature_imputed_counter),
    }

    return out, counters


def parse_args():
    ap = argparse.ArgumentParser("4_support_pool.py - teacher-style support pool builder")

    ap.add_argument("--candidates_jsonl", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out_support_labeled", required=True)
    ap.add_argument("--out_support_pool", default="")
    ap.add_argument("--out_stats", required=True)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--use_coco80_fallback", type=int, default=1)
    ap.add_argument("--progress_every", type=int, default=20)

    ap.add_argument("--enrich_enable", type=int, default=0)
    ap.add_argument("--images", default="")
    ap.add_argument("--faiss_dir", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clip_arch", default="ViT-L-14-336")
    ap.add_argument("--clip_ckpt", default="openai")
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--enrich_topk", type=int, default=10)
    ap.add_argument("--enrich_batch_size", type=int, default=64)
    ap.add_argument("--enrich_candidates_per_chunk", type=int, default=64)
    ap.add_argument("--text_chunk_size", type=int, default=20000)
    ap.add_argument("--consistency_pad", type=float, default=0.08)
    ap.add_argument("--jitter_ratio", type=float, default=0.05)
    ap.add_argument("--jitter_cos_weight", type=float, default=0.5)
    ap.add_argument("--coco80_prompt_ens", type=int, default=1)
    ap.add_argument("--enrich_max_images", type=int, default=0)

    return ap.parse_args()


def main():
    args = parse_args()

    t0 = time.time()

    log("==================================================")
    log("[4_SUPPORT_POOL START]")
    log("==================================================")
    log(f"candidates_jsonl={args.candidates_jsonl}")
    log(f"gt={args.gt}")
    log(f"out_support_labeled={args.out_support_labeled}")
    log(f"out_support_pool={args.out_support_pool}")
    log(f"out_stats={args.out_stats}")
    log(f"enrich_enable={args.enrich_enable}")

    rows = load_jsonl(args.candidates_jsonl)
    log(f"[LOAD] candidates={len(rows)}")

    gt_by_img, cat_id_to_name, name_to_cat_id, image_file_to_id, id_to_file = load_gt(args.gt)
    log(f"[LOAD] gt_images={len(gt_by_img)} categories={len(cat_id_to_name)}")

    enrich_counter = {}
    enrich_fail_counter = {}

    if int(args.enrich_enable) == 1:
        if not args.images:
            raise RuntimeError("--enrich_enable 1 requires --images")
        if not args.faiss_dir:
            raise RuntimeError("--enrich_enable 1 requires --faiss_dir")

        enrich_counter, enrich_fail_counter = enrich_rows_with_clip(rows, args, id_to_file)
        log(f"[ENRICH DONE] enriched={enrich_counter} failed={enrich_fail_counter}")
    else:
        log("[ENRICH DISABLED] use --enrich_enable 1 to recompute visual evidence features")

    labeled, counters = add_support_labels(
        rows=rows,
        gt_by_img=gt_by_img,
        cat_id_to_name=cat_id_to_name,
        name_to_cat_id=name_to_cat_id,
        iou_thr=float(args.iou_thr),
        use_coco80_fallback=int(args.use_coco80_fallback),
    )

    write_jsonl(args.out_support_labeled, labeled)

    if args.out_support_pool:
        write_jsonl(args.out_support_pool, labeled)

    stats = {
        "candidates_jsonl": args.candidates_jsonl,
        "gt": args.gt,
        "out_support_labeled": args.out_support_labeled,
        "out_support_pool": args.out_support_pool,
        "iou_thr": float(args.iou_thr),
        "use_coco80_fallback": int(args.use_coco80_fallback),
        "enrich_enable": int(args.enrich_enable),
        "images": args.images,
        "faiss_dir": args.faiss_dir,
        "device": args.device,
        "clip_arch": args.clip_arch,
        "clip_ckpt": args.clip_ckpt,
        "temperature": float(args.temperature),
        "enrich_topk": int(args.enrich_topk),
        "features": FEATURES,
        "counters": {
            "rows_total": int(len(rows)),
        },
        "enrich_counter": enrich_counter,
        "enrich_fail_counter": enrich_fail_counter,
        "runtime_sec": float(time.time() - t0),
    }

    stats.update(counters)

    write_json(args.out_stats, stats)

    print("")
    print("==================================================")
    print("[TEACHER SUPPORT POOL DONE]")
    print("==================================================")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
