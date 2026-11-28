import math
from collections import Counter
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
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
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


FEATURE_VERSION = "src4-17d-v1"


def matrix(rows, mode="strict", features=None):
    """Use one GT-free feature path in training and prediction; report all imputations."""
    import warnings

    if mode not in {"strict", "legacy"}:
        raise ValueError("feature mode must be strict or legacy")
    names = list(FEATURES if features is None else features)
    if not names or len(set(names)) != len(names) or not set(names) <= set(FEATURES):
        raise ValueError("Invalid feature schema")
    prepared, counts = [], Counter()
    for index, row in enumerate(rows):
        if row.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise ValueError("Candidate feature version differs from src4-17d-v1")
        r = derive_existing_features(dict(row))
        imputed = []
        for key in names:
            value = r.get(key)
            missing = value is None
            try:
                valid = not missing and math.isfinite(float(value))
            except (TypeError, ValueError):
                valid = False
            if not valid:
                if mode == "strict":
                    raise ValueError(f"Candidate {index}: missing/nonfinite feature {key}")
                # Historical builder uses 1 for absent stability, 0 for nonfinite values.
                value = 1.0 if missing and key in {"crop_consistency", "jitter_consistency"} else 0.0
                counts[key] += 1
                imputed.append(key)
            r[key] = float(value)
        r["feature_imputed"] = imputed
        r["feature_version"] = FEATURE_VERSION
        prepared.append(r)
    if counts:
        warnings.warn(f"Legacy feature imputation on {len(rows)} candidates: {dict(counts)}", stacklevel=2)
    x = np.asarray([[r[k] for k in names] for r in prepared], dtype=np.float32).reshape(-1, len(names))
    report = {
        "rows": len(rows),
        "counts": dict(counts),
        "ratios": {k: v / max(1, len(rows)) for k, v in counts.items()},
        "feature_version": FEATURE_VERSION,
        "mode": mode,
    }
    return x, prepared, report
