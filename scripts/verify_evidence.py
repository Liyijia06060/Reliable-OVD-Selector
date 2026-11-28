"""Compare original and modular enrichment on the same real candidate rows."""

import argparse
from copy import deepcopy
import importlib.util
from types import SimpleNamespace
import json
import numpy as np
from reliable_ovd_selector.cli import runtime_environment
from reliable_ovd_selector.config import resolve
from reliable_ovd_selector.support.evidence import enrich_rows_with_clip
from reliable_ovd_selector.support.features import FEATURES, matrix
from reliable_ovd_selector.utils.io import read_rows, write_json, exclusive_directory


def main():
    ap = argparse.ArgumentParser()
    for flag in ("original", "config", "input", "output"):
        ap.add_argument("--" + flag, required=True)
    a = ap.parse_args()
    runtime_environment()
    cfg = resolve("main", a.config)
    out = exclusive_directory(a.output)
    rows = read_rows(a.input)
    older = deepcopy(rows)
    newer = deepcopy(rows)
    opts = SimpleNamespace(
        **{k: v for k, v in cfg["evidence"].items() if k != "enrich"},
        images=cfg["paths"]["images"],
        faiss_dir=cfg["paths"]["faiss"],
        clip_ckpt=cfg["paths"]["clip_checkpoint"],
        device=cfg["device"],
    )
    spec = importlib.util.spec_from_file_location("original_evidence", a.original)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_counts, old_failed = old.enrich_rows_with_clip(older, opts, {})
    new_counts, new_failed = enrich_rows_with_clip(newer, opts, {})
    x, _, _ = matrix(older)
    y, _, _ = matrix(newer)
    report = {
        "candidates": len(rows),
        "features": FEATURES,
        "max_absolute_feature_difference": float(np.max(np.abs(x - y))),
        "exact_feature_matrix_equal": bool(np.array_equal(x, y)),
        "old_failures": dict(old_failed),
        "new_failures": dict(new_failed),
        "counts_equal": dict(old_counts) == dict(new_counts),
    }
    write_json(out / "comparison.json", report)
    print(json.dumps(report))
    assert report["exact_feature_matrix_equal"] and not old_failed and not new_failed


if __name__ == "__main__":
    main()
