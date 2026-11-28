import os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import time
from .features import COCO80_NAMES, COCO80_ALIASES, safe_int, names_agree, softmax_np, entropy_from_prob
from .geometry import get_bbox_xyxy, clip_box_xyxy, expand_box, jitter_boxes


def log(msg):
    print(msg, flush=True)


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

    templates = (
        ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"]
        if int(prompt_ens) == 1
        else ["{}"]
    )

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
            roi = img_bgr[max(0, y1) : max(1, y1 + 1), max(0, x1) : max(1, x1 + 1)]
        else:
            roi = img_bgr[y1:y2, x1:x2]

        roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_CUBIC)
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        return roi

    def encode_crops(crops):
        outs = []
        bs = max(1, int(args.enrich_batch_size))

        for st in range(0, len(crops), bs):
            arr = np.stack(crops[st : st + bs], axis=0)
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
            part = items[st_item : st_item + chunk_n]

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
                r["enriched_coco80_top1_name"] = (
                    COCO80_NAMES[int(base["coco_argmax"])] if 0 <= int(base["coco_argmax"]) < len(COCO80_NAMES) else ""
                )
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
                    r["jitter_consistency"] = (
                        float(args.jitter_cos_weight) * mean_cos + (1.0 - float(args.jitter_cos_weight)) * same_ratio
                    )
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
