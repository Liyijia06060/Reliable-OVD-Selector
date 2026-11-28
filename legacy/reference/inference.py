# -*- coding: utf-8 -*-
"""
yuan10.py (Unified, JSON-list output)

YOLO proposals (frozen) + CLIP ROI encoding + lexical retrieval (FAISS optional)
+ risk-control gates (open margin / coco80 margin / negative prototypes / post NMS)
+ rich debug signals for downstream eval (objectness bins, hallucination analysis).

Key compatibility:
- Output predictions are a JSON LIST (open_words.json), NOT jsonl.
- Each det contains "objectness" so eval can use --bins_field objectness truly.
- score is kept as (clip_p1 * objectness) to be consistent with your original experiments.
"""

import argparse, os, sys, json, cv2, numpy as np, torch, torch.distributed as dist
from pathlib import Path
from datetime import timedelta
import tempfile, shutil, time

# ---- HF Hub offline ----
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

# -------------------- safe json writer --------------------
def safe_write_json(obj, out_path: str):
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj if obj is not None else [], f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        shutil.move(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def safe_read_json_list(path: str):
    if not path or (not os.path.isfile(path)):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            x = json.load(f)
        return x if isinstance(x, list) else []
    except Exception:
        return []
def safe_write_jsonl(rows, out_path: str):
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        shutil.move(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def safe_read_jsonl_list(path: str):
    if not path or (not os.path.isfile(path)):
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        out.append(obj)
        return out
    except Exception:
        return []

# -------- tqdm (optional) --------
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

class _SimplePBar:
    def __init__(self, total: int, desc: str = "", file=None, every: int = 10):
        self.total = int(total) if total is not None else 0
        self.desc = str(desc)
        self.file = file or sys.stdout
        self.every = max(1, int(every))
        self.n = 0
        self._last_postfix = ""
        self._write(f"{self.desc} 0/{self.total}" if self.total > 0 else f"{self.desc} started")

    def _write(self, msg: str):
        try:
            self.file.write(msg + "\n"); self.file.flush()
        except Exception:
            print(msg)

    def update(self, inc: int = 1):
        self.n += int(inc)
        if self.total > 0:
            if (self.n % self.every) == 0 or self.n >= self.total:
                msg = f"{self.desc} {self.n}/{self.total}"
                if self._last_postfix: msg += f" | {self._last_postfix}"
                self._write(msg)
        else:
            if (self.n % self.every) == 0:
                msg = f"{self.desc} {self.n}"
                if self._last_postfix: msg += f" | {self._last_postfix}"
                self._write(msg)

    def set_postfix_str(self, s: str):
        self._last_postfix = str(s)

    def close(self):
        self._write(f"{self.desc} done ({self.n}/{self.total})" if self.total > 0 else f"{self.desc} done ({self.n})")

def make_pbar(total: int, desc: str, enable: bool = True):
    if not enable:
        return None
    if total is None:
        total = 0
    if tqdm is not None:
        return tqdm(
            total=int(total),
            desc=str(desc),
            unit="img",
            dynamic_ncols=True,
            leave=True,
            ncols=0,
            ascii=True,
            file=sys.stdout,
            mininterval=0.1,
            smoothing=0.0,
        )
    return _SimplePBar(total=int(total), desc=str(desc), file=sys.stdout, every=10)

# -------- prefer local ultralytics --------
def _prefer_local_ultralytics():
    env_root = os.environ.get("ULTRALYTICS_ROOT")
    if env_root and os.path.isdir(os.path.join(env_root, "ultralytics")):
        if env_root not in sys.path:
            sys.path.insert(0, env_root)
        return env_root

    script_parent = Path(__file__).resolve().parents[1]
    cands = [
        script_parent / "yolov10-main" / "yolov10-main",
        script_parent / "yolov10-main",
    ]
    for p in cands:
        if (p / "ultralytics").is_dir():
            p_str = str(p)
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
            return p_str
    return None

_ULY_ROOT = _prefer_local_ultralytics()
from ultralytics import YOLO
import ultralytics as _uly_mod

def _setup_torch_safe_globals():
    try:
        from torch.serialization import add_safe_globals
        import ultralytics.nn.tasks as _ut
        allowed = [getattr(_ut, n, None) for n in
                   ("DetectionModel", "ClassificationModel", "SegmentationModel",
                    "PoseModel", "RTDETRDetectionModel", "YOLOv10DetectionModel")]
        allowed = [c for c in allowed if c] + [torch.nn.Sequential]
        add_safe_globals(allowed)
    except Exception:
        pass

_setup_torch_safe_globals()
import open_clip

# -------------------- DDP --------------------
def ddp_setup_if_possible():
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        rank = int(os.environ.get("RANK", local_rank))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(seconds=1800))
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1

def is_rank0():
    return (not dist.is_initialized()) or (dist.get_rank() == 0)

def barrier():
    if dist.is_initialized():
        dist.barrier()

# -------------------- utils --------------------
def imgs(p):
    p = Path(p)
    if p.is_file():
        return [p]
    out = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        out.extend(p.glob(ext))
    return sorted(out)

def shard_list(items, world_size, rank):
    return items[rank::world_size]

def infer_clip_size(arch: str) -> int:
    a = arch.lower()
    if "336" in a: return 336
    if "384" in a: return 384
    return 224

_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

def _crop_resize_cv2_rgb(bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1 = max(0, min(int(x1), w - 1)); x2 = max(0, min(int(x2), w - 1))
    y1 = max(0, min(int(y1), h - 1)); y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        roi = bgr[max(0, y1):max(1, y1 + 1), max(0, x1):max(1, x1 + 1)]
    else:
        roi = bgr[y1:y2, x1:x2]
    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return rgb

def _preprocess_full_cv2_rgb(bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = float(size) / min(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top = max(0, (nh - size) // 2); left = max(0, (nw - size) // 2)
    crop = resized[top:top + size, left:left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return rgb

def _expand_xyxy(x1, y1, x2, y2, expand, W, H):
    cx = 0.5 * (x1 + x2); cy = 0.5 * (y1 + y2)
    w = (x2 - x1) * (1.0 + 2.0 * expand)
    h = (y2 - y1) * (1.0 + 2.0 * expand)
    nx1 = max(0.0, cx - 0.5 * w); ny1 = max(0.0, cy - 0.5 * h)
    nx2 = min(float(W - 1), cx + 0.5 * w); ny2 = min(float(H - 1), cy + 0.5 * h)
    return int(nx1), int(ny1), int(nx2), int(ny2)

def _to_tensor_and_normalize(batch_rgb_uint8: np.ndarray, device, dtype, MEAN, STD) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(batch_rgb_uint8)).permute(0, 3, 1, 2)
    if t.dtype != torch.uint8:
        t = t.to(torch.uint8)
    if device.type == "cuda":
        t = t.pin_memory()
    t = t.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
    t = t.div_(255.0)
    t = (t - MEAN) / STD
    return t

# -------- class-agnostic NMS (numpy) --------
def nms_xyxy_np(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=np.int64)
    if scores is None or len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)

    x1 = boxes_xyxy[:, 0].astype(np.float32)
    y1 = boxes_xyxy[:, 1].astype(np.float32)
    x2 = boxes_xyxy[:, 2].astype(np.float32)
    y2 = boxes_xyxy[:, 3].astype(np.float32)

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1].astype(np.int64)

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]

        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)

        inds = np.where(iou <= float(iou_thr))[0]
        order = rest[inds]

    return np.array(keep, dtype=np.int64)

def _size_bucket(area_px: float) -> str:
    if area_px < 32.0 * 32.0: return "s"
    if area_px < 96.0 * 96.0: return "m"
    return "l"
def _finite_float(x):
    if x is None:
        return None
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return None
    except Exception:
        return None

# -------------------- COCO80 --------------------
COCO80_NAMES = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
 "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
 "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
 "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
 "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
 "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant",
 "bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave",
 "oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]

COCO80_ALIASES = {
    "couch": ["couch", "sofa"],
    "cell phone": ["cell phone", "mobile phone", "smartphone", "cellphone"],
    "tv": ["tv", "television", "monitor"],
    "dining table": ["dining table", "table"],
    "potted plant": ["potted plant", "house plant", "plant"],
    "teddy bear": ["teddy bear", "stuffed animal", "plush toy"],
    "handbag": ["handbag", "purse", "bag"],
    "backpack": ["backpack", "rucksack"],
    "airplane": ["airplane", "plane", "aircraft", "aeroplane"],
    "train": ["train", "locomotive"],
    "truck": ["truck", "lorry"],
    "boat": ["boat", "ship", "vessel"],
    "sports ball": ["sports ball", "ball"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "mitt"],
    "skateboard": ["skateboard", "skate board"],
    "tennis racket": ["tennis racket", "tennis racquet"],
    "wine glass": ["wine glass", "goblet"],
    "microwave": ["microwave", "microwave oven"],
    "refrigerator": ["refrigerator", "fridge"],
    "hair drier": ["hair drier", "hair dryer", "hairdryer"],
}

# -------------------- YOLO proposals --------------------
def get_proposals(img_bgr, yolo, device_idx=None, conf_thr=0.001, iou_nms=0.70, max_boxes=300, min_wh=0):
    pred = yolo.predict(
        img_bgr, conf=conf_thr, iou=iou_nms, max_det=int(max_boxes),
        verbose=False, device=device_idx if device_idx is not None else None
    )[0]
    if pred.boxes is None or pred.boxes.xyxy.numel() == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    boxes = pred.boxes.xyxy.detach().cpu()
    scores = pred.boxes.conf.detach().cpu()
    if hasattr(pred.boxes, "cls") and pred.boxes.cls is not None:
        cls = pred.boxes.cls.detach().cpu().to(torch.long).view(-1)
    else:
        cls = torch.zeros_like(scores, dtype=torch.long)

    if min_wh > 0:
        w = (boxes[:, 2] - boxes[:, 0])
        h = (boxes[:, 3] - boxes[:, 1])
        k = (w >= min_wh) & (h >= min_wh)
        boxes = boxes[k]; scores = scores[k]; cls = cls[k]

    if boxes.shape[0] > max_boxes:
        o = torch.argsort(scores, descending=True)[:max_boxes]
        boxes = boxes[o]; scores = scores[o]; cls = cls[o]

    return boxes.numpy().astype(np.float32), scores.numpy().astype(np.float32), cls.numpy().astype(np.int64)

# -------------------- text embeds --------------------
def build_text_embeds(model, arch, names, device, prompt_ens=1, dtype=torch.float16):
    tokenizer = open_clip.get_tokenizer(arch)
    templates = ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    texts = []
    seg = [0]
    for w in names:
        for tplt in templates:
            texts.append(tplt.format(w))
        seg.append(len(texts))
    amp = (device.type == "cuda" and dtype == torch.float16)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=amp, dtype=torch.float16):
        te = tokenizer(texts).to(device)
        E = model.encode_text(te)
        E = E / E.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    d = E.shape[-1]
    T = torch.zeros((len(names), d), device=E.device, dtype=E.dtype)
    for i in range(len(names)):
        s, e = seg[i], seg[i + 1]
        T[i] = E[s:e].mean(dim=0)
    return (T / T.norm(dim=-1, keepdim=True).clamp(min=1e-12)).to(dtype=dtype)

def build_text_embeds_aliases(model, arch, base_names, alias_dict, device, prompt_ens=1, dtype=torch.float16):
    tokenizer = open_clip.get_tokenizer(arch)
    templates = ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    out_vecs = []
    amp = (device.type == "cuda" and dtype == torch.float16)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=amp, dtype=torch.float16):
        for cname in base_names:
            aliases = alias_dict.get(cname, [cname])
            alias_vecs = []
            for alias in aliases:
                texts = [t.format(alias) for t in templates]
                te = tokenizer(texts).to(device)
                E = model.encode_text(te)
                E = E / E.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                alias_vecs.append(E.mean(dim=0))
            v = torch.stack(alias_vecs, dim=0).mean(dim=0)
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            out_vecs.append(v)
    T = torch.stack(out_vecs, dim=0).to(device)
    return T.to(dtype=dtype)

# -------------------- profiling helpers --------------------
def _now():
    return time.perf_counter()

def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

# -------------------- negative words parsing --------------------
_DEFAULT_NEG_WORDS = [
    "background", "texture", "pattern", "shadow", "reflection", "glare", "highlight",
    "edge", "corner", "border", "frame", "stripe", "line", "bar",
    "fabric", "curtain", "drapery", "valance", "wall", "floor", "ceiling",
    "poster", "banner", "signage", "label", "tag",
    "noise", "artifact", "blur", "bokeh",
    "sky", "road", "grass", "clutter", "stuff"
]

def _parse_neg_words(s: str):
    s = (s or "").strip()
    if not s:
        return list(_DEFAULT_NEG_WORDS)
    if s.startswith("@"):
        p = Path(s[1:])
        if p.exists():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
            return [x for x in lines if x]
        return list(_DEFAULT_NEG_WORDS)
    parts = [x.strip() for x in s.split(",")]
    parts = [x for x in parts if x]
    return parts if parts else list(_DEFAULT_NEG_WORDS)

def main():
    torch.backends.cudnn.benchmark = True
    proj_root = Path(__file__).resolve().parents[1]

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="./outputs/ovd_vis")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--yolo", default=str((proj_root.parent / "weights" / "yolov10n.pt")))

    # proposals
    ap.add_argument("--score_thr", type=float, default=0.001)
    ap.add_argument("--nms_iou", type=float, default=0.70)
    ap.add_argument("--min_box_wh", type=int, default=0)
    ap.add_argument("--max_boxes", type=int, default=300)
    ap.add_argument("--crop_expand", type=float, default=0.016)
    ap.add_argument("--shrink", type=float, default=0.0)

    # ROI prefilter
    ap.add_argument("--pre_roi_score_thr", type=float, default=0.0)
    ap.add_argument("--pre_roi_topk", type=int, default=0)

    # output
    ap.add_argument("--write_pred", type=int, default=1)
    ap.add_argument("--topdets", type=int, default=100)
    ap.add_argument("--open_pred_json", default="./infer/open_words.json")
    ap.add_argument("--support_pool_json", default="./infer/support_pool.jsonl")
    ap.add_argument("--write_support_pool", type=int, default=0)
    ap.add_argument("--pool_topk", type=int, default=10)
    ap.add_argument("--eff_json", default="./infer/efficiency.json")

        # candidate dump: scored ROI-CLIP candidates, JSONL side output
    # NOTE: this does NOT change open_words.json / score / gate / NMS / topdets.
    ap.add_argument("--candidate_dump", type=int, default=0)
    ap.add_argument("--candidate_jsonl", default="./infer/candidates_full.jsonl")
    ap.add_argument("--candidate_meta_json", default="./infer/candidate_dump_meta.json")

    ap.add_argument("--resume", type=int, default=0, help="if 1 and open_pred_json exists, skip processed image_ids")

    # CLIP
    ap.add_argument("--clip_arch", default="ViT-L-14-336")
    ap.add_argument("--clip_ckpt", default="openai")
    ap.add_argument("--t", type=float, default=0.02)
    ap.add_argument("--prompt_ens", type=int, default=1)
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--roi_bs", type=int, default=48)

    # scoring
    ap.add_argument("--score_mode", default="geo", choices=["geo", "clip", "obj"])
    ap.add_argument("--geo_w", type=float, default=0.50)
    ap.add_argument("--geo_small_boost", type=float, default=0.00)
    ap.add_argument("--geo_eps", type=float, default=1e-6)
    ap.add_argument("--small_fuse", default="harm", choices=["same", "harm", "min"])
    ap.add_argument("--coco80_syn", type=int, default=1)

    # misc
    ap.add_argument("--progress_every", type=int, default=50)
    ap.add_argument("--pbar", type=int, default=1)
    ap.add_argument("--opencv_threads", type=int, default=0)

    # gate
    ap.add_argument("--gate_enable", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=1.25)
    ap.add_argument("--delta_m", type=float, default=0.02)
    ap.add_argument("--sem_tau", type=float, default=0.76)

    ap.add_argument("--gate_mode", default="hybrid", choices=["open", "margin80", "hybrid"])

    ap.add_argument("--gate_score_thr", type=float, default=0.05)
    ap.add_argument("--gate_margin_thr", type=float, default=0.05)

    # NEW (optional): size-aware thresholds (small objects). -1 means auto.
    ap.add_argument("--gsize_enable", type=int, default=1)
    ap.add_argument("--gsize_mode", default="coco", choices=["ratio", "coco"])

    ap.add_argument("--gsize_thr", type=float, default=0.02)
    ap.add_argument("--gsize_coco_scale", type=float, default=1.0)
    ap.add_argument("--gsize_gamma", type=float, default=1.10)
    ap.add_argument("--gsize_delta", type=float, default=-0.02)
    ap.add_argument("--gate_score_thr_s", type=float, default=-1.0, help="small override for gate_score_thr")
    ap.add_argument("--gate_margin_thr_s", type=float, default=-1.0, help="small override for gate_margin_thr")
    ap.add_argument("--delta_m_s", type=float, default=-1.0, help="small override for delta_m")

    # yolo-clip consistency (score-only)
    ap.add_argument("--yolo_cls_weight", type=float, default=0.10)

    # FAISS / RAM
    ap.add_argument("--faiss_enable", type=int, default=1)
    ap.add_argument("--faiss_use_gpu", type=int, default=1)
    ap.add_argument("--faiss_dir", default=str(proj_root / "assets" / "lexicon_ViTL14_336_openai"))
    ap.add_argument("--faiss_topk", type=int, default=1024)

    ap.add_argument("--ram_enable", type=int, default=1)
    ap.add_argument("--ram_topm", type=int, default=24)
    ap.add_argument("--ram_alpha", type=float, default=0.08)
    ap.add_argument("--ram_beta", type=float, default=0.04)

    # dynamic topk
    ap.add_argument("--auto_topk", type=int, default=1)
    ap.add_argument("--topk_min", type=int, default=300)
    ap.add_argument("--topk_max", type=int, default=300)
    ap.add_argument("--topk", type=int, default=32)

    # roi sharpen / tiny refine
    ap.add_argument("--roi_sharpen", type=int, default=1)
    ap.add_argument("--tiny_area_ratio", type=float, default=0.005)
    ap.add_argument("--tiny_expand", type=float, default=0.35)
    ap.add_argument("--tiny_feat_alpha", type=float, default=0.5)

    # COCO ann (for image_id mapping)
    ap.add_argument("--coco_ann", default="../datasets/coco/annotations/instances_val2017.json")

    # profiling
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--profile_warmup", type=int, default=5)

    # hallucination suppression / cleanup
    ap.add_argument("--obj_thr", type=float, default=0.01)
    ap.add_argument("--out_score_thr", type=float, default=0.0015)
    ap.add_argument("--post_nms", type=int, default=1)
    ap.add_argument("--post_nms_iou", type=float, default=0.6)
    ap.add_argument("--neg_enable", type=int, default=1)
    ap.add_argument("--neg_delta", type=float, default=0.12)
    ap.add_argument("--neg_words", default="", help="comma list or @file.txt ; empty uses built-in defaults")

    args = ap.parse_args()

    # OpenCV threads
    try:
        cv2.setNumThreads(int(args.opencv_threads))
    except Exception:
        pass

    # DDP & device
    is_ddp, rank, local_rank, world_size = ddp_setup_if_possible()
    dev = torch.device(f"cuda:{local_rank}" if (torch.cuda.is_available() and is_ddp)
                       else (args.device if "cuda" in args.device else "cpu"))
    use_fp16 = (dev.type == "cuda" and int(args.fp16) == 1)
    model_dtype = torch.float16 if use_fp16 else torch.float32
    MEAN = _MEAN.to(dev, dtype=model_dtype)
    STD  = _STD.to(dev, dtype=model_dtype)

    if is_rank0():
        print(f"[Ultralytics] using: {_uly_mod.__file__}")
        print(f"[Ultralytics] local root: {_ULY_ROOT}")

    # YOLO load (torch2.6 safe)
    _old_torch_load = torch.load
    def _torch_load_no_safe(*a, **k):
        k.setdefault("weights_only", False)
        return _old_torch_load(*a, **k)
    torch.load = _torch_load_no_safe
    try:
        yolo = YOLO(args.yolo)
    finally:
        torch.load = _old_torch_load

    # YOLO class names -> COCO80 index (optional)
    yolo2co80_tensor = None
    try:
        yolo_names = getattr(yolo, "names", None)
        if yolo_names is None and hasattr(yolo, "model"):
            yolo_names = getattr(yolo.model, "names", None)
        if isinstance(yolo_names, dict):
            yolo_names_list = [yolo_names[i] for i in sorted(yolo_names.keys())]
        elif isinstance(yolo_names, (list, tuple)):
            yolo_names_list = list(yolo_names)
        else:
            yolo_names_list = None

        if yolo_names_list is not None:
            name2co = {n: i for i, n in enumerate(COCO80_NAMES)}
            yolo2co80_idx = [name2co.get(str(yn), -1) for yn in yolo_names_list]
            hit = sum(1 for v in yolo2co80_idx if v >= 0)
            if is_rank0():
                print(f"[YOLO] class map built: {hit}/{len(yolo2co80_idx)} matched to COCO80")
            yolo2co80_tensor = torch.tensor([int(v) for v in yolo2co80_idx], device=dev, dtype=torch.long)
        else:
            if is_rank0():
                print("[YOLO] WARN: no class names, yolo_cls_weight will be disabled.")
    except Exception as e:
        if is_rank0():
            print("[YOLO] WARN: failed to build yolo->coco80 map:", e)

    # CLIP load
    try:
        model, _, _ = open_clip.create_model_and_transforms(
            args.clip_arch, pretrained=args.clip_ckpt, device=dev,
            precision="fp16" if use_fp16 else "fp32"
        )
    except TypeError:
        model, _, _ = open_clip.create_model_and_transforms(
            args.clip_arch, pretrained=args.clip_ckpt, device=dev
        )
        if use_fp16:
            model.half()
    model.to(dev).eval()

    if is_rank0():
        try:
            p0 = next(model.parameters())
            print(f"[CLIP] device={p0.device} dtype={p0.dtype}")
        except Exception:
            pass

    size_s = infer_clip_size(args.clip_arch)
    temperature = max(float(args.t), 1e-6)

    # build FAISS lexicon (open mode)
    vocab_all = None
    T_all = None
    faiss_index = None
    faiss_gpu = False

    try:
        import faiss
        if is_rank0():
            print(f"[FAISS] dir={args.faiss_dir}")
        vtxt = Path(args.faiss_dir) / "vocab.txt"
        vnp  = Path(args.faiss_dir) / "T.npy"
        vidx = Path(args.faiss_dir) / "index.faiss"
        if int(args.faiss_enable) == 1 and vtxt.exists() and vnp.exists() and vidx.exists():
            vocab_all = [ln.strip() for ln in vtxt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            T_all = torch.tensor(np.load(str(vnp)).astype(np.float32), dtype=torch.float32, device=dev).to(dtype=model_dtype)
            faiss_index = faiss.read_index(str(vidx))
            if int(args.faiss_use_gpu) == 1 and torch.cuda.is_available():
                try:
                    res = faiss.StandardGpuResources()
                    co = faiss.GpuClonerOptions(); co.useFloat16 = True
                    gpu_id = dev.index if dev.index is not None else 0
                    faiss_index = faiss.index_cpu_to_gpu(res, gpu_id, faiss_index, co)
                    faiss_gpu = True
                    if is_rank0():
                        print("[FAISS] GPU index enabled")
                except Exception as e:
                    if is_rank0():
                        print("[FAISS] GPU index failed, fallback CPU:", e)
                    faiss_gpu = False
            else:
                if is_rank0():
                    print("[FAISS] CPU index enabled")
        else:
            raise RuntimeError("FAISS index files missing, fallback to online text encoding")
    except Exception as e:
        if is_rank0():
            print("[FAISS] unavailable, fallback online text | reason:", e)
        vfile1 = proj_root / "assets" / "vocab" / "lvis_v1.txt"
        if vfile1.exists():
            vocab_all = [ln.strip() for ln in vfile1.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            vocab_all = COCO80_NAMES
        T_all = build_text_embeds(model, args.clip_arch, vocab_all, dev, prompt_ens=args.prompt_ens, dtype=model_dtype)
        faiss_index = None
        faiss_gpu = False

    # build T80 (for scoring/gating)
    if int(args.coco80_syn) == 1:
        T80 = build_text_embeds_aliases(model, args.clip_arch, COCO80_NAMES, COCO80_ALIASES,
                                        dev, prompt_ens=args.prompt_ens, dtype=model_dtype)
    else:
        T80 = build_text_embeds(model, args.clip_arch, COCO80_NAMES, dev, prompt_ens=args.prompt_ens, dtype=model_dtype)

    # negative prototypes
    TNEG = None
    neg_words = _parse_neg_words(args.neg_words)
    if int(args.neg_enable) == 1:
        try:
            TNEG = build_text_embeds(model, args.clip_arch, neg_words, dev, prompt_ens=args.prompt_ens, dtype=model_dtype)
            if is_rank0():
                print(f"[NEG] enabled, n_neg={len(neg_words)}  neg_delta={float(args.neg_delta):.3f}")
        except Exception as e:
            TNEG = None
            if is_rank0():
                print("[NEG] failed to build negative text embeds, disabled. reason:", e)
    else:
        if is_rank0():
            print("[NEG] disabled")

    # COCO image_id mapping
    coco_img_id = {}
    ann = None
    if Path(args.coco_ann).exists():
        with open(args.coco_ann, "r", encoding="utf-8") as f:
            ann = json.load(f)
        for im in ann.get("images", []):
            coco_img_id[im.get("file_name", "")] = im.get("id", None)
    else:
        if is_rank0():
            print(f"[COCO] WARNING: coco_ann not found -> {args.coco_ann}")

    def resolve_image_id(file_name: str, mapping: dict):
        iid = mapping.get(file_name, None)
        if iid is not None:
            return iid
        stem = Path(file_name).stem
        digits = "".join(ch for ch in stem if ch.isdigit())
        if digits:
            try:
                return int(digits)
            except Exception:
                return None
        return None

    # shard
    all_paths = imgs(args.images)
    is_ddp_run = (dist.is_initialized() and dist.get_world_size() > 1)
    sub_paths = shard_list(all_paths, world_size, rank) if is_ddp_run else all_paths

    if is_rank0():
        anns_len = len(ann.get("images", [])) if isinstance(ann, dict) else 0
        mapped = sum(1 for p in all_paths if resolve_image_id(Path(p).name, coco_img_id) is not None)
        print(f"[COCO] ann images={anns_len} files={len(all_paths)} mapped={mapped}")

    # outputs
    part_json_open = Path(args.open_pred_json).with_suffix(f".rank{rank}.json") if is_ddp_run else Path(args.open_pred_json)
    part_json_support = Path(args.support_pool_json).with_suffix(f".rank{rank}.jsonl") if is_ddp_run else Path(args.support_pool_json)
    part_json_eff  = Path(args.eff_json).with_suffix(f".rank{rank}.json") if is_ddp_run else Path(args.eff_json)

    if int(args.candidate_dump) == 1:
        part_candidate_jsonl = (
            Path(args.candidate_jsonl).with_suffix(f".rank{rank}.jsonl")
            if is_ddp_run else Path(args.candidate_jsonl)
        )
    else:
        part_candidate_jsonl = None
    
    if int(args.candidate_dump) == 1 and is_rank0():
        candidate_meta = {
            "schema_version": "scored_candidate_v1",
            "created_by": str(Path(__file__).name),
            "command_line": " ".join(sys.argv),
            "paths": {
                "images": str(args.images),
                "coco_ann": str(args.coco_ann),
                "yolo": str(args.yolo),
                "faiss_dir": str(args.faiss_dir),
                "open_pred_json": str(args.open_pred_json),
                "eff_json": str(args.eff_json),
                "candidate_jsonl": str(args.candidate_jsonl),
            },
            "yolo_config": {
                "score_thr": float(args.score_thr),
                "nms_iou": float(args.nms_iou),
                "obj_thr": float(args.obj_thr),
                "max_boxes": int(args.max_boxes),
                "min_box_wh": int(args.min_box_wh),
                "pre_roi_score_thr": float(args.pre_roi_score_thr),
                "pre_roi_topk": int(args.pre_roi_topk),
            },
            "clip_config": {
                "clip_arch": str(args.clip_arch),
                "clip_ckpt": str(args.clip_ckpt),
                "t": float(args.t),
                "prompt_ens": int(args.prompt_ens),
                "fp16": int(args.fp16),
            },
            "postprocess_config": {
                "gate_enable": int(args.gate_enable),
                "gate_mode": str(args.gate_mode),
                "gate_score_thr": float(args.gate_score_thr),
                "gate_margin_thr": float(args.gate_margin_thr),
                "neg_enable": int(args.neg_enable),
                "neg_delta": float(args.neg_delta),
                "out_score_thr": float(args.out_score_thr),
                "post_nms": int(args.post_nms),
                "post_nms_iou": float(args.post_nms_iou),
                "topdets": int(args.topdets),
            },
            "candidate_dump": {
                "enabled": True,
                "format": "jsonl",
                "type": "scored_candidate_dump",
                "can_analyze_filters": [
                    "gate_failed",
                    "neg_failed",
                    "out_score_thr_failed",
                    "post_nms_suppressed",
                    "topdets_truncated",
                ],
                "cannot_recover_pre_roi_filters": [
                    "obj_thr",
                    "pre_roi_score_thr",
                    "pre_roi_topk",
                    "max_boxes",
                    "min_box_wh",
                ],
            },
            "note": "Candidate dump is a side output. It does not change open_words.json, score, gate, NMS, or topdets.",
        }
        safe_write_json(candidate_meta, args.candidate_meta_json)



    # resume support (rank0 only for non-ddp; ddp resume is complicated -> disable)
    processed_ids = set()
    if int(args.resume) == 1 and (not is_ddp_run) and os.path.isfile(args.open_pred_json):
        old = safe_read_json_list(args.open_pred_json)
        for it in old:
            if isinstance(it, dict) and "image_id" in it:
                try:
                    processed_ids.add(int(it["image_id"]))
                except Exception:
                    pass
        if is_rank0():
            print(f"[RESUME] loaded processed image_ids: {len(processed_ids)}")

    outs_open_local = [] if (is_ddp_run or int(args.resume) != 1) else safe_read_json_list(args.open_pred_json)
    outs_support_local = []

    candidate_f = None
    if int(args.candidate_dump) == 1:
        os.makedirs(os.path.dirname(str(part_candidate_jsonl)) or ".", exist_ok=True)
        candidate_f = open(str(part_candidate_jsonl), "w", encoding="utf-8")
        if is_rank0():
            print(f"[CANDIDATE_DUMP] enabled -> {part_candidate_jsonl}")

    # profiling accumulators
    prof = {
        "n_images": 0,
        "sum_prop_raw": 0,
        "sum_roi_enc": 0,
        "sum_tiny_enc": 0,
        "sum_kept": 0,
        "sum_written": 0,
        "timing": {
            "sum_yolo": 0.0,
            "sum_full_img": 0.0,
            "sum_roi_enc": 0.0,
            "sum_scoring_gate": 0.0,
            "sum_total": 0.0,
        },
        "latency_samples_ms": [],
        "notes": {
            "device": str(dev),
            "fp16": bool(use_fp16),
            "faiss_gpu": bool(faiss_gpu),
            "neg_enable": bool(int(args.neg_enable) == 1 and TNEG is not None),
            "neg_delta": float(args.neg_delta),
            "post_nms": bool(int(args.post_nms) == 1),
            "post_nms_iou": float(args.post_nms_iou),
            "obj_thr": float(args.obj_thr),
            "out_score_thr": float(args.out_score_thr),
            "gate_mode": str(args.gate_mode),
            "gsize_enable": bool(int(args.gsize_enable) == 1),
            "write_support_pool": bool(int(args.write_support_pool) == 1),
            "support_pool_json": str(args.support_pool_json),
            "pool_topk": int(args.pool_topk),

        }
    }

    p_every = max(1, int(args.progress_every))
    use_pbar = (int(args.pbar) == 1) and is_rank0() and (len(sub_paths) > 0)
    bar = make_pbar(total=len(sub_paths), desc=f"R{rank} OVD", enable=use_pbar)

    amp_enabled = (dev.type == "cuda" and use_fp16)

    def _is_small(area_px: torch.Tensor, area_ratio: torch.Tensor) -> torch.Tensor:
        if int(args.gsize_enable) != 1:
            return torch.zeros_like(area_px, dtype=torch.bool)
        if args.gsize_mode == "coco":
            thr_px = (32.0 * 32.0) * float(args.gsize_coco_scale)
            return area_px < thr_px
        return area_ratio < float(args.gsize_thr)

    with torch.inference_mode():
        for idx_img, fp in enumerate(sub_paths, 1):
            file_name = Path(fp).name
            image_id = resolve_image_id(file_name, coco_img_id)
            if image_id is None:
                if bar: bar.update(1)
                continue
            if (not is_ddp_run) and int(args.resume) == 1 and int(image_id) in processed_ids:
                if bar: bar.update(1)
                continue

            bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if bgr is None:
                if bar: bar.update(1)
                continue
            H_img, W_img = bgr.shape[:2]
            candidates_img = []

            if int(args.profile) == 1:
                _sync(dev); t_total0 = _now()

            # 1) YOLO proposals
            if int(args.profile) == 1:
                _sync(dev); t0 = _now()
            boxes_xyxy, obj_scores, yolo_cls = get_proposals(
                bgr, yolo,
                device_idx=(dev.index if dev.type == "cuda" else None),
                conf_thr=args.score_thr, iou_nms=args.nms_iou,
                max_boxes=args.max_boxes, min_wh=args.min_box_wh
            )
            R_raw = int(boxes_xyxy.shape[0])
            if int(args.profile) == 1:
                _sync(dev); t1 = _now()
                prof["timing"]["sum_yolo"] += (t1 - t0)

            if R_raw == 0:
                if bar: bar.update(1)
                continue

            # hard obj threshold before ROI encoding
            obj_thr = float(args.obj_thr)
            if obj_thr > 0.0 and obj_scores.size > 0:
                k = np.nonzero(obj_scores >= obj_thr)[0]
                if k.size == 0:
                    if bar: bar.update(1)
                    continue
                if k.size < obj_scores.size:
                    boxes_xyxy = boxes_xyxy[k]
                    obj_scores = obj_scores[k]
                    yolo_cls   = yolo_cls[k]
                    R_raw = int(boxes_xyxy.shape[0])

            # ROI prefilter
            R_after = R_raw
            pre_thr = float(args.pre_roi_score_thr)
            pre_topk = int(args.pre_roi_topk)
            if R_after > 0 and (pre_thr > 0.0 or pre_topk > 0):
                scores_np = obj_scores.copy()
                keep_mask = np.ones(R_after, dtype=bool)
                if pre_thr > 0.0:
                    keep_mask &= (scores_np >= pre_thr)
                idx_keep = np.nonzero(keep_mask)[0]
                if pre_topk > 0 and idx_keep.size > pre_topk:
                    idx_sorted = idx_keep[np.argsort(scores_np[idx_keep])[::-1][:pre_topk]]
                    idx_keep = idx_sorted
                if idx_keep.size > 0 and idx_keep.size < R_after:
                    boxes_xyxy = boxes_xyxy[idx_keep]
                    obj_scores = obj_scores[idx_keep]
                    yolo_cls   = yolo_cls[idx_keep]
                    R_after = int(boxes_xyxy.shape[0])

            # shrink (optional)
            if float(args.shrink) > 0:
                sh = float(args.shrink)
                boxes2 = []
                for x1, y1, x2, y2 in boxes_xyxy:
                    w = x2 - x1; h = y2 - y1
                    boxes2.append([x1 + sh*w, y1 + sh*h, x2 - sh*w, y2 - sh*h])
                boxes_xyxy = np.array(boxes2, np.float32)

            # 2) full image embedding + lexicon selection
            if int(args.profile) == 1:
                _sync(dev); t0 = _now()

            rgb_full = _preprocess_full_cv2_rgb(bgr, size_s)
            full = _to_tensor_and_normalize(rgb_full[None, ...], dev, model_dtype, MEAN, STD)

            with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
                gE = model.encode_image(full)
                gE = gE / gE.norm(dim=-1, keepdim=True).clamp(min=1e-12)

            glob_all = (gE @ T_all.t().to(gE.dtype)) / temperature  # [1, N_all]
            cap = int(T_all.shape[0])

            if int(args.auto_topk) == 1:
                R_tmp = int(len(boxes_xyxy))
                if R_tmp <= 10: K_auto = int(args.topk_min)
                elif R_tmp > 30: K_auto = int(args.topk_max)
                else: K_auto = (int(args.topk_min) + int(args.topk_max)) // 2
            else:
                K_auto = int(args.topk)

            if faiss_index is not None:
                Kq = min(max(int(args.faiss_topk), K_auto), cap)
                q = gE.detach().float().cpu().numpy()
                Ii = None
                try:
                    _, Ii = faiss_index.search(q, Kq)
                except Exception as e:
                    if is_rank0():
                        print("[FAISS] search failed -> fallback global topk:", e)
                if Ii is not None and len(Ii) > 0:
                    faiss_idx = torch.tensor(Ii[0], dtype=torch.long, device=dev)
                    glob_idx  = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)
                    idx_sel = torch.unique(torch.cat([faiss_idx, glob_idx], dim=0))
                else:
                    idx_sel = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)
            else:
                idx_sel = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)

            T_img = T_all.index_select(0, idx_sel).to(dtype=gE.dtype)

            # RAM prior
            if int(args.ram_enable) == 1:
                tag_ids = torch.topk(glob_all, k=min(int(args.ram_topm), cap), dim=1).indices.squeeze(0)
                prior_tag = (idx_sel.unsqueeze(1) == tag_ids.unsqueeze(0)).any(dim=1).float()
                glob_boost = glob_all[0, idx_sel].to(dtype=gE.dtype)
            else:
                prior_tag = torch.zeros(idx_sel.numel(), device=dev, dtype=gE.dtype)
                glob_boost = torch.zeros_like(prior_tag)

            if int(args.profile) == 1:
                _sync(dev); t1 = _now()
                prof["timing"]["sum_full_img"] += (t1 - t0)

            # 3) ROI encoding + tiny refine
            R = int(len(boxes_xyxy))
            if R == 0:
                if bar: bar.update(1)
                continue

            if int(args.profile) == 1:
                _sync(dev); t0 = _now()

            bs = max(1, int(args.roi_bs))
            feats = []
            with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
                for st in range(0, R, bs):
                    ed = min(R, st + bs)
                    batch_rgb = np.empty((ed - st, size_s, size_s, 3), dtype=np.uint8)
                    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy[st:ed]):
                        area_ratio = ((x2 - x1) * (y2 - y1)) / float(W_img * H_img + 1e-6)
                        if area_ratio < 0.01:
                            e = max(float(args.crop_expand), 0.08)
                        elif area_ratio < 0.04:
                            e = max(float(args.crop_expand), 0.04)
                        else:
                            e = float(args.crop_expand)

                        ex1, ey1, ex2, ey2 = _expand_xyxy(x1, y1, x2, y2, e, W_img, H_img)
                        roi_rgb = _crop_resize_cv2_rgb(bgr, ex1, ey1, ex2, ey2, size_s)

                        if int(args.roi_sharpen) == 1 and area_ratio < 0.02:
                            blur = cv2.GaussianBlur(roi_rgb, (0, 0), 1.0)
                            roi_rgb = cv2.addWeighted(roi_rgb, 1.5, blur, -0.5, 0)

                        batch_rgb[i] = roi_rgb

                    crops = _to_tensor_and_normalize(batch_rgb, dev, model_dtype, MEAN, STD)
                    fe = model.encode_image(crops)
                    fe = fe / fe.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    feats.append(fe)

            rE = torch.cat(feats, dim=0)

            tiny_enc = 0
            if float(args.tiny_area_ratio) > 0.0:
                tiny_thr = float(args.tiny_area_ratio)
                tiny_expand = float(args.tiny_expand)
                tiny_alpha = float(args.tiny_feat_alpha)
                tiny_alpha = max(0.0, min(1.0, tiny_alpha))

                wh = np.maximum(boxes_xyxy[:rE.shape[0], 2:4] - boxes_xyxy[:rE.shape[0], 0:2], 1.0)
                area = wh[:, 0] * wh[:, 1]
                area_ratio_np = area / float(W_img * H_img + 1e-6)
                tiny_idx_np = np.nonzero(area_ratio_np < tiny_thr)[0]
                tiny_enc = int(tiny_idx_np.size)

                if tiny_enc > 0:
                    batch_rgb_tiny = np.empty((tiny_enc, size_s, size_s, 3), dtype=np.uint8)
                    for ii, bid in enumerate(tiny_idx_np):
                        x1, y1, x2, y2 = boxes_xyxy[bid]
                        ex1, ey1, ex2, ey2 = _expand_xyxy(x1, y1, x2, y2, tiny_expand, W_img, H_img)
                        batch_rgb_tiny[ii] = _crop_resize_cv2_rgb(bgr, ex1, ey1, ex2, ey2, size_s)

                    crops_tiny = _to_tensor_and_normalize(batch_rgb_tiny, dev, model_dtype, MEAN, STD)
                    with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
                        fe_tiny = model.encode_image(crops_tiny)
                        fe_tiny = fe_tiny / fe_tiny.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                    idx_t = torch.from_numpy(tiny_idx_np).to(device=dev, dtype=torch.long)
                    base_feat = rE.index_select(0, idx_t)
                    fused = tiny_alpha * base_feat + (1.0 - tiny_alpha) * fe_tiny.to(dtype=base_feat.dtype)
                    fused = fused / fused.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    rE.index_copy_(0, idx_t, fused)

            if int(args.profile) == 1:
                _sync(dev); t1 = _now()
                prof["timing"]["sum_roi_enc"] += (t1 - t0)

            # 4) scoring + gate
            if int(args.profile) == 1:
                _sync(dev); t0 = _now()

            with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
                # open-vocab logits on selected lexicon
                logits_img = (rE @ T_img.to(dtype=rE.dtype).t()) / temperature
                if int(args.ram_enable) == 1:
                    logits_img = logits_img + float(args.ram_alpha) * prior_tag.view(1, -1) + float(args.ram_beta) * glob_boost.view(1, -1)

                probs_img = torch.softmax(logits_img.float(), dim=1)
                top1v, top1i = torch.max(logits_img, dim=1)  # top1 logit (open)
                p1 = probs_img.gather(1, top1i.view(-1, 1)).squeeze(1)  # clip_p1

                # semantic suppression for open margin (logit unit)
                Ssim = (T_img @ T_img.t()).to(dtype=logits_img.dtype)
                S_top1 = Ssim.index_select(0, top1i)
                _mask = (S_top1 >= float(args.sem_tau))
                comp32 = logits_img.float().masked_fill(_mask, float("-inf")).max(dim=1).values
                comp = comp32.to(logits_img.dtype)
                margin_open_logit = top1v - comp

                # COCO80 scoring
                logits80 = (rE @ T80.to(dtype=rE.dtype).t()) / temperature
                probs80 = torch.softmax(logits80.float(), dim=1)
                p80 = probs80.max(dim=1).values
                top2v80, _ = torch.topk(logits80.float(), k=2, dim=1)
                v1_80 = top2v80[:, 0]
                v2_80 = top2v80[:, 1]
                margin80 = v1_80 - v2_80
                best80_idx = torch.argmax(logits80, dim=1)

                # negative/background margin in logit unit
                if TNEG is not None:
                    logits_neg = (rE @ TNEG.to(dtype=rE.dtype).t()) / temperature
                    max_neg = logits_neg.max(dim=1).values
                    neg_margin_logit = top1v - max_neg
                else:
                    max_neg = None
                    neg_margin_logit = None

            obj = torch.as_tensor(obj_scores[:len(p1)], device=dev, dtype=rE.dtype)

            # box size for size-aware
            w_box = torch.clamp(torch.as_tensor(boxes_xyxy[:len(p1), 2] - boxes_xyxy[:len(p1), 0], device=dev, dtype=torch.float32), min=1.0)
            h_box = torch.clamp(torch.as_tensor(boxes_xyxy[:len(p1), 3] - boxes_xyxy[:len(p1), 1], device=dev, dtype=torch.float32), min=1.0)
            area_px = w_box * h_box
            area_ratio = area_px / max(1.0, float(W_img * H_img))
            small_mask = _is_small(area_px, area_ratio)

            # (optional) fused COCO80 score for gating
            w_geo = torch.full_like(area_px, float(args.geo_w), dtype=torch.float32, device=dev)
            if int(args.gsize_enable) == 1 and float(args.geo_small_boost) != 0.0:
                w_geo = torch.where(small_mask, torch.clamp(w_geo + float(args.geo_small_boost), 0.0, 1.0), w_geo)

            def fuse_geo(p, o, w, eps):
                p = torch.clamp(p.float(), float(eps), 1.0)
                o = torch.clamp(o.float(), float(eps), 1.0)
                return torch.exp(w * torch.log(p) + (1.0 - w) * torch.log(o))

            def fuse_harm(p, o, eps):
                p = torch.clamp(p.float(), float(eps), 1.0)
                o = torch.clamp(o.float(), float(eps), 1.0)
                return 2.0 / (1.0 / p + 1.0 / o)

            def fuse_min(p, o):
                return torch.minimum(p.float(), o.float())

            if args.score_mode == "clip":
                s_all = p80.float()
            elif args.score_mode == "obj":
                s_all = obj.float()
            else:
                s_all = fuse_geo(p80, obj, w_geo, float(args.geo_eps))

            if args.small_fuse == "harm":
                s_small = fuse_harm(p80, obj, float(args.geo_eps))
                s_80 = torch.where(small_mask, s_small, s_all)
            elif args.small_fuse == "min":
                s_small = fuse_min(p80, obj)
                s_80 = torch.where(small_mask, s_small, s_all)
            else:
                s_80 = s_all

            # YOLO-CLIP consistency (score-only on s_80)
            if float(args.yolo_cls_weight) > 0.0 and yolo2co80_tensor is not None and len(yolo_cls) >= len(best80_idx):
                alpha = float(args.yolo_cls_weight)
                ycls = torch.from_numpy(yolo_cls[:len(best80_idx)]).to(device=dev, dtype=torch.long)
                valid = (ycls >= 0) & (ycls < yolo2co80_tensor.numel())
                co80_from_yolo = torch.full_like(ycls, -1, device=dev)
                co80_from_yolo[valid] = yolo2co80_tensor[ycls[valid]]
                same = (co80_from_yolo >= 0) & (co80_from_yolo == best80_idx)
                diff = (co80_from_yolo >= 0) & (~same)
                w_align = torch.ones_like(s_80, dtype=torch.float32)
                w_align = torch.where(same, w_align * (1.0 + alpha), w_align)
                w_align = torch.where(diff, w_align * (1.0 - alpha), w_align)
                w_align = torch.clamp(w_align, 0.0, 1.5)
                s_80 = s_80 * w_align.to(s_80.dtype)

            # gate
            if int(args.gate_enable) == 1:
                if args.gate_mode == "open":
                    if int(args.gsize_enable) == 1:
                        gamma_box = torch.where(
                            small_mask,
                            torch.tensor(float(args.gsize_gamma), device=dev, dtype=top1v.dtype),
                            torch.tensor(float(args.gamma), device=dev, dtype=top1v.dtype)
                        )
                        delta_small = float(args.delta_m_s) if float(args.delta_m_s) > 0 else float(args.delta_m + args.gsize_delta)
                        delta_box = torch.where(
                            small_mask,
                            torch.tensor(delta_small, device=dev, dtype=top1v.dtype),
                            torch.tensor(float(args.delta_m), device=dev, dtype=top1v.dtype)
                        )
                        keep = (top1v >= gamma_box) & (margin_open_logit >= delta_box)
                    else:
                        keep = (top1v >= float(args.gamma)) & (margin_open_logit >= float(args.delta_m))
                else:
                    # margin80/hybrid uses s_80 + margin80, with optional small overrides
                    gs = float(args.gate_score_thr)
                    gm = float(args.gate_margin_thr)
                    if int(args.gsize_enable) == 1:
                        gs_s = float(args.gate_score_thr_s) if float(args.gate_score_thr_s) > 0 else (gs + 0.01)
                        gm_s = float(args.gate_margin_thr_s) if float(args.gate_margin_thr_s) > 0 else (gm + 0.01)
                        thr_s = torch.where(small_mask, torch.tensor(gs_s, device=dev), torch.tensor(gs, device=dev))
                        mar_s = torch.where(small_mask, torch.tensor(gm_s, device=dev), torch.tensor(gm, device=dev))
                        base_keep = (s_80 >= thr_s.to(s_80.dtype))
                        margin_keep = (margin80 >= mar_s.to(margin80.dtype))
                    else:
                        base_keep = (s_80 >= gs)
                        margin_keep = (margin80 >= gm)

                    if args.gate_mode == "margin80":
                        keep = base_keep & margin_keep
                    else:
                        keep_open = (margin_open_logit >= float(args.delta_m))
                        keep = base_keep & margin_keep & keep_open
            else:
                keep = torch.ones_like(p80, dtype=torch.bool)

            gate_pass = keep.clone()

            # Keep a copy of the legacy gate decision before negative filtering.
            # This is support-pool evidence only; it should not be treated as the selector itself.
            legacy_gate_keep = keep.clone()

            # negative gate
            negative_gate_keep = torch.ones_like(keep, dtype=torch.bool)
            if int(args.neg_enable) == 1 and neg_margin_logit is not None:
                negative_gate_keep = (neg_margin_logit >= float(args.neg_delta))
                keep = keep & negative_gate_keep

            # Compatibility alias for candidate_dump branch.
            # gate_pass is legacy gate before negative filtering;
            # neg_pass is the negative/background gate.
            neg_pass = negative_gate_keep.clone()

            kept_cnt = int(keep.sum().item())




            out_score_thr = float(args.out_score_thr)

            # ------------------------------------------------------------
            # Legacy support_pool export is disabled.
            #
            # New route:
            #   --candidate_dump 1
            #   -> candidates_full.jsonl
            #   -> align.py
            #   -> build_teacher_support_pool.py
            #
            # This avoids maintaining two inconsistent support-pool schemas.
            # ------------------------------------------------------------

            rows_open = []



            for k, (x1, y1, x2, y2) in enumerate(boxes_xyxy[:len(p1)]):
                score_open = float((p1[k].float() * obj[k].float()).item())
                out_score_thr_pass = bool(score_open >= out_score_thr) if out_score_thr > 0.0 else True

                X = float(max(0.0, x1))
                Y = float(max(0.0, y1))
                Wb = float(max(1.0, x2 - x1))
                Hb = float(max(1.0, y2 - y1))
                bb = [X, Y, Wb, Hb]
                xyxy = [float(x1), float(y1), float(x2), float(y2)]

                best_local = int(top1i[k].item())
                best_global = int(idx_sel[best_local].item())
                label = str(vocab_all[best_global])
                label_id = int(best_global)

                area_k = float(Wb * Hb)
                size_k = _size_bucket(area_k)

                coco80_id = int(best80_idx[k].item())
                coco80_name = COCO80_NAMES[coco80_id] if 0 <= coco80_id < len(COCO80_NAMES) else ""

                neg_m = _finite_float(neg_margin_logit[k].item()) if neg_margin_logit is not None else None
                max_neg_k = _finite_float(max_neg[k].item()) if max_neg is not None else None

                gate_pass_k = bool(gate_pass[k].item())
                neg_pass_k = bool(neg_pass[k].item())
                pre_nms_keep_k = bool(gate_pass_k and neg_pass_k and out_score_thr_pass)

                candidate_index = len(candidates_img)

                candidate_rec = {
                    "schema_version": "scored_candidate_v1",
                    "image_id": int(image_id),
                    "file_name": str(file_name),
                    "source_image": str(fp),
                    "image_w": int(W_img),
                    "image_h": int(H_img),
                    "candidate_id": int(candidate_index),
                    "proposal_rank": int(k),
                    "bbox": bb,

                    "bbox_xyxy": xyxy,
                    "label": label,
                    "label_id": int(label_id),
                    "raw_score": _finite_float(score_open),
                    "score": _finite_float(score_open),
                    "objectness": _finite_float(obj[k].float().item()),
                    "clip_p1": _finite_float(p1[k].float().item()),
                    "p1": _finite_float(p1[k].float().item()),
                    "score_geo": _finite_float(np.sqrt(max(0.0, float(obj[k].float().item()) * float(p1[k].float().item())))),
                    "open_top1_logit": _finite_float(top1v[k].float().item()),
                    "open_comp_logit": _finite_float(comp[k].float().item()),
                    "margin_open_logit": _finite_float(margin_open_logit[k].float().item()),
                    "coco80_id": int(coco80_id),
                    "coco80_name": str(coco80_name),
                    "coco80_pmax": _finite_float(p80[k].float().item()),
                    "margin80": _finite_float(margin80[k].float().item()),
                    "gate_score80": _finite_float(s_80[k].float().item()),
                    "neg_max_logit": max_neg_k,
                    "neg_margin_logit": neg_m,
                    "size": str(size_k),
                    "area_px": _finite_float(area_k),
                    "area_ratio": _finite_float(area_k / max(1.0, float(W_img * H_img))),
                    "small_mask": int(bool(small_mask[k].item())),
                    "score_base": _finite_float(score_open),
                    "base_score": _finite_float(score_open),
                    "gate_pass": bool(gate_pass_k),

                    "neg_pass": bool(neg_pass_k),
                    "out_score_thr_pass": bool(out_score_thr_pass),
                    "pre_nms_keep": bool(pre_nms_keep_k),
                    "post_nms_keep": False,
                    "topdets_keep": False,
                    "filter_reasons": [],
                }

                candidates_img.append(candidate_rec)

                if not pre_nms_keep_k:
                    continue

                rec = {
                    "image_id": int(image_id),
                    "label": label,
                    "label_id": label_id,
                    "bbox": bb,
                    "score": float(score_open),
                    "objectness": float(obj[k].float().item()),
                    "clip_p1": float(p1[k].float().item()),
                    "p1": float(p1[k].float().item()),
                    "score_geo": float(np.sqrt(max(0.0, float(obj[k].float().item()) * float(p1[k].float().item())))),
                    "open_top1_logit": float(top1v[k].float().item()),
                    "open_comp_logit": float(comp[k].float().item()),
                    "margin_open_logit": float(margin_open_logit[k].float().item()),
                    "coco80_id": int(coco80_id),
                    "coco80_name": str(coco80_name),
                    "coco80_pmax": float(p80[k].float().item()),
                    "margin80": float(margin80[k].float().item()),
                    "gate_score80": float(s_80[k].float().item()),
                    "neg_max_logit": max_neg_k,
                    "neg_margin_logit": neg_m,
                    "size": str(size_k),
                }

                rows_open.append((score_open, bb, xyxy, rec, candidate_index))

            # sort by score desc
            rows_open.sort(key=lambda z: z[0], reverse=True)

            pre_nms_candidate_indices = set([int(r[4]) for r in rows_open])

            if int(args.post_nms) == 1 and len(rows_open) > 1:
                boxes_n = np.array([r[2] for r in rows_open], dtype=np.float32)
                scores_n = np.array([r[0] for r in rows_open], dtype=np.float32)
                keep_idx = nms_xyxy_np(boxes_n, scores_n, float(args.post_nms_iou))
                if keep_idx.size > 0 and keep_idx.size < len(rows_open):
                    rows_open = [rows_open[int(i)] for i in keep_idx.tolist()]

            post_nms_candidate_indices = set([int(r[4]) for r in rows_open])
            for ci in pre_nms_candidate_indices:
                candidates_img[ci]["post_nms_keep"] = bool(ci in post_nms_candidate_indices)

            rows_open = rows_open[:max(1, int(args.topdets))]

            topdets_candidate_indices = set([int(r[4]) for r in rows_open])
            for ci in post_nms_candidate_indices:
                candidates_img[ci]["topdets_keep"] = bool(ci in topdets_candidate_indices)

            for cand in candidates_img:
                reasons = []
                if not bool(cand.get("gate_pass", False)):
                    reasons.append("gate_failed")
                if not bool(cand.get("neg_pass", False)):
                    reasons.append("neg_failed")
                if not bool(cand.get("out_score_thr_pass", False)):
                    reasons.append("out_score_thr_failed")
                if bool(cand.get("pre_nms_keep", False)) and not bool(cand.get("post_nms_keep", False)):
                    reasons.append("post_nms_suppressed")
                if bool(cand.get("post_nms_keep", False)) and not bool(cand.get("topdets_keep", False)):
                    reasons.append("topdets_truncated")
                cand["filter_reasons"] = reasons

            for _s, _bb, _xyxy, rec, _candidate_index in rows_open:
                outs_open_local.append(rec)

            if candidate_f is not None:
                for cand in candidates_img:
                    candidate_f.write(json.dumps(cand, ensure_ascii=False) + "\n")
                candidate_f.flush()


            if int(args.profile) == 1:
                _sync(dev); t1 = _now()
                prof["timing"]["sum_scoring_gate"] += (t1 - t0)

            if int(args.profile) == 1:
                _sync(dev); t_total1 = _now()
                prof["timing"]["sum_total"] += (t_total1 - t_total0)

            # update profiling counters
            prof["n_images"] += 1
            prof["sum_prop_raw"] += int(R_raw)
            prof["sum_roi_enc"] += int(R_after)
            prof["sum_tiny_enc"] += int(tiny_enc)
            prof["sum_kept"] += int(kept_cnt)
            prof["sum_written"] += int(len(rows_open))

            if int(args.profile) == 1 and prof["n_images"] > int(args.profile_warmup):
                ms = (t_total1 - t_total0) * 1000.0
                prof["latency_samples_ms"].append(float(ms))

            if bar:
                bar.update(1)
                if (idx_img % 10) == 0:
                    bar.set_postfix_str(f"raw={R_raw} roi={R_after} tiny={tiny_enc} keep={kept_cnt} w={len(rows_open)} | {Path(fp).name}")
            else:
                if is_rank0() and (idx_img % p_every == 0):
                    print(f"[R{rank}] {idx_img}/{len(sub_paths)} outs={len(outs_open_local)}")

    if bar:
        bar.close()
    if candidate_f is not None:
        candidate_f.close()
        if is_rank0():
            print(f"[CANDIDATE_DUMP] wrote jsonl: {part_candidate_jsonl}")

    # write outputs
    if int(args.write_pred) == 1:
        if is_ddp_run:
            safe_write_json(outs_open_local, part_json_open)
            if int(args.write_support_pool) == 1 and is_rank0():
                print("[LEGACY_SUPPORT_POOL_DISABLED] use --candidate_dump 1 and build_teacher_support_pool.py instead")

            safe_write_json(prof, part_json_eff)
        else:
            safe_write_json(outs_open_local, args.open_pred_json)
            if int(args.write_support_pool) == 1 and is_rank0():
                print("[LEGACY_SUPPORT_POOL_DISABLED] use --candidate_dump 1 and build_teacher_support_pool.py instead")

            safe_write_json(prof, args.eff_json)

        barrier()

        if is_rank0() and is_ddp_run:
            # merge open_words
            pred_path = Path(args.open_pred_json)
            merged = []
            for r in range(world_size):
                pj = pred_path.with_suffix(f".rank{r}.json")
                if pj.exists():
                    with open(pj, "r", encoding="utf-8") as f:
                        merged.extend(json.load(f))
                    try: pj.unlink()
                    except Exception: pass
            safe_write_json(merged, pred_path)
            print(f"[OK] wrote open_words: {pred_path}  n={len(merged)}")
            # legacy support_pool jsonl is disabled.
            if int(args.write_support_pool) == 1:
                print("[LEGACY_SUPPORT_POOL_DISABLED] use --candidate_dump 1 and build_teacher_support_pool.py instead")


            # merge eff
            eff_path = Path(args.eff_json)
            merged_prof = None
            for r in range(world_size):
                ej = eff_path.with_suffix(f".rank{r}.json")
                if ej.exists():
                    with open(ej, "r", encoding="utf-8") as f:
                        p = json.load(f)
                    try: ej.unlink()
                    except Exception: pass
                    if merged_prof is None:
                        merged_prof = p
                    else:
                        merged_prof["n_images"] += p.get("n_images", 0)
                        merged_prof["sum_prop_raw"] += p.get("sum_prop_raw", 0)
                        merged_prof["sum_roi_enc"] += p.get("sum_roi_enc", 0)
                        merged_prof["sum_tiny_enc"] += p.get("sum_tiny_enc", 0)
                        merged_prof["sum_kept"] += p.get("sum_kept", 0)
                        merged_prof["sum_written"] += p.get("sum_written", 0)
                        for k in merged_prof["timing"].keys():
                            merged_prof["timing"][k] += p.get("timing", {}).get(k, 0.0)
                        merged_prof["latency_samples_ms"].extend(p.get("latency_samples_ms", []))
            if merged_prof is None:
                merged_prof = prof
            safe_write_json(merged_prof, eff_path)
            print(f"[OK] wrote efficiency: {eff_path}")

        barrier()

if __name__ == "__main__":
    main()
