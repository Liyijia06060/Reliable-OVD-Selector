import torch
from pathlib import Path
import open_clip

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


def build_text_embeds(model, arch, names, device, prompt_ens=1, dtype=torch.float16):
    tokenizer = open_clip.get_tokenizer(arch)
    templates = (
        ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    )
    texts = []
    seg = [0]
    for w in names:
        for tplt in templates:
            texts.append(tplt.format(w))
        seg.append(len(texts))
    amp = device.type == "cuda" and dtype == torch.float16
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
    templates = (
        ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    )
    out_vecs = []
    amp = device.type == "cuda" and dtype == torch.float16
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


_DEFAULT_NEG_WORDS = [
    "background",
    "texture",
    "pattern",
    "shadow",
    "reflection",
    "glare",
    "highlight",
    "edge",
    "corner",
    "border",
    "frame",
    "stripe",
    "line",
    "bar",
    "fabric",
    "curtain",
    "drapery",
    "valance",
    "wall",
    "floor",
    "ceiling",
    "poster",
    "banner",
    "signage",
    "label",
    "tag",
    "noise",
    "artifact",
    "blur",
    "bokeh",
    "sky",
    "road",
    "grass",
    "clutter",
    "stuff",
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
