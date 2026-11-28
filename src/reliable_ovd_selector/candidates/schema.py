"""Candidate identities and GT-independent upstream score resolution."""

from pathlib import Path
import hashlib
import math


def image_id(path):
    """Preserve purely numeric COCO stems; use a 52-bit deterministic ID otherwise."""
    p = Path(path)
    if p.stem.isdecimal():
        return int(p.stem)
    return (1 << 52) + int.from_bytes(hashlib.sha256(p.name.encode("utf8")).digest()[:6], "big")


def upstream_score(row):
    for field in ("score_base", "base_score", "score", "raw_score"):
        if row.get(field) is not None:
            value = float(row[field])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite upstream score: {field}")
            return value
    value = float(row["objectness"]) * float(row["clip_p1"])
    if not math.isfinite(value):
        raise ValueError("Nonfinite upstream score")
    return value


def category_id(row):
    for key in ("category_id", "aligned_category_id", "mapped_category_id"):
        if row.get(key) is not None:
            return int(row[key])
    return None


def validate(row):
    if "image_id" not in row:
        raise ValueError("Candidate has no image_id")
    box = row.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("bbox must be XYWH")
    if not all(math.isfinite(float(v)) for v in box) or min(box[2:]) <= 0:
        raise ValueError("bbox must have finite coordinates and positive extent")
    if not (row.get("label") or row.get("open_label") or category_id(row) is not None):
        raise ValueError("Candidate has no proposed label")
    upstream_score(row)
