import json
from pathlib import Path
from collections import Counter, defaultdict
from .features import FEATURES, normalize_name, alias_set, derive_existing_features, safe_float
from .geometry import get_bbox_xywh, iou_xywh


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
        r["best_any_category_name"] = (
            cat_id_to_name.get(best_any_category_id, None) if best_any_category_id is not None else None
        )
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
