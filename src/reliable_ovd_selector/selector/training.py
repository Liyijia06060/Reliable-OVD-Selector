"""Image-disjoint development, validation selection and train+val refit."""

import joblib
import numpy as np
from . import training_legacy as legacy
from ..support.features import FEATURES, matrix, FEATURE_VERSION
from ..utils.io import write_json, sha256, exclusive_directory


def train(rows, output, features=None, seed=20260705, feature_mode="strict", excluded_ids=()):
    output = exclusive_directory(output)
    features = list(FEATURES if features is None else features)
    excluded_ids = set(int(i) for i in excluded_ids)
    trainable = [
        r
        for r in rows
        if r.get("support_trainable") == 1
        and r.get("support_target") in (0, 1)
        and not str(r.get("support_state", "")).startswith("UNMAPPED")
    ]
    if any(int(r["image_id"]) in excluded_ids for r in trainable):
        raise ValueError("Final evaluation images detected in selector development data")
    x, prepared, imputation = matrix(trainable, feature_mode, features)
    y = np.asarray([r["support_target"] for r in prepared], dtype=np.int64)
    ids = np.asarray([int(r["image_id"]) for r in prepared], dtype=np.int64)
    tr, va, te, used_seed = legacy.split_image_ids(ids, y, seed, 0.15, 0.15)
    assert not tr & va and not tr & te and not va & te
    xtr, ytr, _, _ = legacy.subset(x, y, ids, prepared, tr)
    xva, yva, _, _ = legacy.subset(x, y, ids, prepared, va)
    xte, yte, _, rte = legacy.subset(x, y, ids, prepared, te)
    best, search = legacy.choose_best_model(xtr, ytr, xva, yva, legacy.DEFAULT_C_GRID, seed, 15, "auroc")
    pva = best["model"].predict_proba(xva)[:, 1]
    threshold, sweep = legacy.threshold_sweep(yva, pva, legacy.DEFAULT_SWEEP)
    final = legacy.make_model(best["C"], seed)
    final.fit(np.concatenate([xtr, xva]), np.concatenate([ytr, yva]))
    pte = final.predict_proba(xte)[:, 1]
    from datetime import datetime, timezone
    from importlib import metadata
    import hashlib
    import json

    development_hash = hashlib.sha256()
    for row in prepared:
        development_hash.update(json.dumps(row, sort_keys=True).encode())
        development_hash.update(b"\n")
    meta = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "development_digest": development_hash.hexdigest(),
        "versions": {p: metadata.version(p) for p in ("numpy", "scikit-learn", "joblib")},
        "candidate_count": len(prepared),
        "feature_version": FEATURE_VERSION,
        "features": features,
        "seed_requested": seed,
        "split_seed_used": used_seed,
        "best_C": best["C"],
        "c_search": search,
        "validation": legacy.evaluate_probs(yva, pva),
        "internal_test": legacy.evaluate_probs(yte, pte),
        "validation_sweep": sweep,
        "best_f1_diagnostic": threshold,
        "feature_imputation": imputation,
        "excluded_image_count": len(excluded_ids),
        "split_counts": {"train": len(tr), "validation": len(va), "test": len(te)},
        "threshold_note": "0.70 is the published main operating point; select new operating points only on held-out validation.",
    }
    model_path = output / "selector.joblib"
    joblib.dump({"model": final, "features": features, "metadata": meta}, model_path)
    joblib.dump(best["model"], output / "selector_validation.joblib")
    for name, values in [("train", tr), ("validation", va), ("test", te)]:
        write_json(output / (name + "_image_ids.json"), sorted(values))
    legacy.export_predictions(output / "internal_test_predictions.jsonl", rte, yte, pte, "internal_test")
    meta["sha256"] = sha256(model_path)
    write_json(output / "metrics.json", meta)
    return meta
