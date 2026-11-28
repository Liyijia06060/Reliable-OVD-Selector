"""Recursive YAML configuration with explicit paths and dotted overrides."""

from copy import deepcopy
from pathlib import Path
import json
import yaml

RESOURCE = Path(__file__).parent / "resources"
DEFAULT = {
    "experiment": "main",
    "candidate_pool": "all",
    "protocol": "legacy",
    "feature_mode": "strict",
    "device": "cpu",
    "paths": {},
    "selector": {"threshold": 0.70, "sha256": None},
    "postprocess": {"nms_iou": 0.60, "max_detections": 100, "grouping": "category"},
    "alignment": {"mode": "legacy_fallback", "clip_text_thr": 0.30, "clip_margin_thr": 0.02},
    "evidence": {
        "enrich": True,
        "clip_arch": "ViT-L-14-336",
        "temperature": 0.02,
        "enrich_topk": 10,
        "fp16": 1,
        "enrich_batch_size": 64,
        "enrich_candidates_per_chunk": 64,
        "text_chunk_size": 20000,
        "consistency_pad": 0.08,
        "jitter_ratio": 0.05,
        "jitter_cos_weight": 0.5,
        "coco80_prompt_ens": 1,
        "enrich_max_images": 0,
        "progress_every": 20,
    },
    "upstream": json.loads((RESOURCE / "upstream_defaults.json").read_text()),
    "seed": 20260705,
}


def merge(base, extra):
    out = deepcopy(base)
    for k, v in extra.items():
        out[k] = (
            merge(out.get(k, {}) if isinstance(out.get(k), dict) else {}, v) if isinstance(v, dict) else deepcopy(v)
        )
    return out


def load_yaml(path, seen=()):
    p = Path(path).resolve()
    if p in seen:
        raise ValueError("Configuration inheritance cycle")
    data = yaml.safe_load(p.read_text(encoding="utf8")) or {}
    parents = data.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    out = {}
    for parent in parents:
        out = merge(out, load_yaml(p.parent / parent, (*seen, p)))
    for key, value in data.get("paths", {}).items():
        if value:
            data["paths"][key] = str((p.parent / Path(value)).resolve())
    return merge(out, data)


def resolve(name=None, config=None, overrides=()):
    from .experiments.registry import REGISTRY

    extra = load_yaml(config) if config else {}
    name = name or extra.get("experiment", "main")
    if name not in REGISTRY:
        raise ValueError(f"Unknown experiment {name}")
    # Editable installs locate release assets beside the source; wheel users run
    # from the downloaded repository or provide paths through a YAML config.
    root = Path(__file__).resolve().parents[2]
    if not (root / "src/reliable_ovd_selector/config.py").is_file():
        root = Path.cwd()
    out = merge(
        DEFAULT,
        {
            "paths": {
                "selector": str(root / "models/Selector.joblib"),
                "faiss": str(root / "assets/lexicons/lexicon_ViTL14_336_openai"),
            }
        },
    )
    out = merge(out, REGISTRY[name])
    out = merge(out, extra)
    out["experiment"] = name
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError("Overrides use key=value")
        keys = key.split(".")
        target = out
        for part in keys[:-1]:
            target = target.setdefault(part, {})
        target[keys[-1]] = yaml.safe_load(value)
    for key, value in out.get("paths", {}).items():
        if value:
            out["paths"][key] = str(Path(value).resolve())
    if out["candidate_pool"] not in {"all", "pre_nms_keep", "endpoint"}:
        raise ValueError("Explicit candidate_pool is required")
    expected_pool = (
        "pre_nms_keep"
        if out.get("method") in {"b5", "rescue"}
        else ("endpoint" if out.get("method") == "frozen" else "all")
    )
    if out.get("method") != "historical" and out["candidate_pool"] != expected_pool:
        raise ValueError(f"Method {out.get('method')} requires candidate_pool={expected_pool}")
    if out["postprocess"].get("ranking_score", "upstream_score") != "upstream_score":
        raise ValueError("Support scores must not replace upstream ranking")
    return out
