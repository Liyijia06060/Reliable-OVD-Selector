"""GT-free evidence and separate supervised support labeling."""

from types import SimpleNamespace
from pathlib import Path
from .features import matrix
from .labeling import load_gt, add_support_labels
from ..utils.io import read_rows, write_rows, write_json


def evidence(rows, config):
    if config["evidence"].get("enrich") and rows:
        from .evidence import enrich_rows_with_clip

        args = SimpleNamespace(
            **{k: v for k, v in config["evidence"].items() if k != "enrich"},
            images=config["paths"]["images"],
            faiss_dir=config["paths"]["faiss"],
            clip_ckpt=config["paths"]["clip_checkpoint"],
            device=config["device"],
        )
        enriched, failed = enrich_rows_with_clip(rows, args, {})
        if failed:
            raise RuntimeError(f"Visual feature extraction failed: {failed}")
    else:
        enriched = {}
    _, rows, report = matrix(rows, config["feature_mode"])
    report["enriched"] = enriched
    return rows, report


def label(rows, gt_path, protocol="standard"):
    gt, categories, names, _, _ = load_gt(str(gt_path))
    if protocol not in {"legacy", "standard"}:
        raise ValueError("Unknown support supervision protocol")
    if protocol == "standard":
        # Standard consumes the separately aligned proposed label, never reference fallback.
        for r in rows:
            if "align_mapped" not in r:
                raise ValueError("Standard supervision requires explicit taxonomy alignment first")
        prepared = []
        for row in rows:
            r = dict(row)
            if not r["align_mapped"]:
                for key in ("category_id", "mapped_category_id", "aligned_category_id"):
                    r.pop(key, None)
            prepared.append(r)
        return add_support_labels(prepared, gt, categories, {}, 0.5, 0)
    return add_support_labels(rows, gt, categories, names, 0.5, 1)


def build(input_path, gt_path, output, protocol="legacy"):
    out, stats = label(read_rows(input_path), gt_path, protocol)
    p = Path(output)
    write_rows(p / "support_labeled.jsonl", out)
    write_json(p / "support_stats.json", {"protocol": protocol, **stats})
    return out, stats
