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
