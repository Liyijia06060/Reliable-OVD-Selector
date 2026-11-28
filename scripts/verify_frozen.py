"""Compare preserved frozen upstream against the modular pipeline on a real image."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from reliable_ovd_selector.cli import runtime_environment
from reliable_ovd_selector.config import resolve
from reliable_ovd_selector.utils.io import read_rows, write_json, exclusive_directory
from reliable_ovd_selector.upstream.extraction import extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    runtime_environment()
    cfg = resolve("main", a.config)
    cfg["paths"]["images"] = str(Path(a.image).resolve())
    cfg["paths"].pop("gt", None)
    cfg["paths"].pop("candidates", None)
    out = exclusive_directory(a.output)
    oldout = out / "original"
    oldout.mkdir()
    spec = importlib.util.spec_from_file_location("original_frozen", a.original)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = dict(cfg["upstream"])
    args.update(
        images=cfg["paths"]["images"],
        out=str(oldout),
        device=cfg["device"],
        yolo=cfg["paths"]["yolo"],
        clip_ckpt=cfg["paths"]["clip_checkpoint"],
        faiss_dir=cfg["paths"]["faiss"],
        coco_ann=str(oldout / "no_annotations.json"),
        resume=0,
        candidate_dump=1,
        open_pred_json=str(oldout / "open_words.json"),
        eff_json=str(oldout / "efficiency.json"),
        support_pool_json=str(oldout / "support.jsonl"),
        candidate_jsonl=str(oldout / "candidates_full.jsonl"),
        candidate_meta_json=str(oldout / "candidate_dump_meta.json"),
    )
    with patch("argparse.ArgumentParser.parse_args", return_value=SimpleNamespace(**args)):
        mod.main()
    newer = extract(cfg, out / "modular")
    older = read_rows(oldout / "candidates_full.jsonl")
    assert len(older) == len(newer)
    differences = []
    for i, (x, y) in enumerate(zip(older, newer)):
        for key in sorted(set(x) | set(y)):
            if key == "image_path":
                continue
            if x.get(key) != y.get(key):
                differences.append({"row": i, "field": key, "old": x.get(key), "new": y.get(key)})
    oldpred = read_rows(oldout / "open_words.json")
    newpred = read_rows(out / "modular/open_words.json")
    report = {
        "candidate_count": len(newer),
        "differences": differences,
        "endpoint_equal": oldpred == newpred,
        "endpoint_count": len(oldpred),
        "candidate_order_compared": True,
        "gt_used": False,
    }
    write_json(out / "comparison.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "differences"}))
    if differences or oldpred != newpred:
        raise AssertionError("Frozen behavior differs; inspect comparison.json")


if __name__ == "__main__":
    main()
