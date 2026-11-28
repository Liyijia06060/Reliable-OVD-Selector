"""Discrimination and calibration on mapped, trainable candidates only."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def binary_metrics(y, scores, bins=15):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid binary support scores")
    if not set(y) <= {0, 1}:
        raise ValueError("Support targets must be binary")
    if not len(y):
        return {"n": 0, "AUROC": None, "AUPR": None, "Brier": None, "ECE": None}
    ece = 0.0
    for i in range(bins):
        mask = (scores >= i / bins) & ((scores < (i + 1) / bins) if i + 1 < bins else scores <= 1)
        if mask.any():
            ece += mask.mean() * abs(scores[mask].mean() - y[mask].mean())
    both = len(set(y)) == 2
    return {
        "n": len(y),
        "AUROC": float(roc_auc_score(y, scores)) if both else None,
        "AUPR": float(average_precision_score(y, scores)) if y.sum() else None,
        "Brier": float(brier_score_loss(y, scores)),
        "ECE": float(ece),
    }


def evaluate_candidates(rows, field="support_score"):
    selected = [
        r
        for r in rows
        if r.get("support_trainable") == 1
        and r.get("support_target") in (0, 1)
        and not str(r.get("support_state", "")).startswith("UNMAPPED")
    ]
    return binary_metrics([r["support_target"] for r in selected], [r[field] for r in selected])
