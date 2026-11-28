"""Tie-aware threshold risk–coverage; report its integration convention."""

import numpy as np


def curve(y, scores):
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) != len(s) or not np.all(np.isfinite(s)) or not set(y) <= {0, 1}:
        raise ValueError("Invalid risk-coverage input")
    if not len(y):
        return {"points": [], "RC_AUC": None, "integration": "trapezoid; origin risk 0; complete score ties"}
    order = np.argsort(-s, kind="stable")
    s = s[order]
    errors = np.cumsum(1 - y[order])
    ends = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    coverage = (ends + 1) / len(s)
    risk = errors[ends] / (ends + 1)
    area = (
        float(np.trapezoid(np.r_[0.0, risk], np.r_[0.0, coverage]))
        if hasattr(np, "trapezoid")
        else float(np.trapz(np.r_[0.0, risk], np.r_[0.0, coverage]))
    )
    return {
        "points": [
            {"threshold": float(s[i]), "coverage": float(c), "risk": float(r), "accepted": int(i + 1)}
            for i, c, r in zip(ends, coverage, risk)
        ],
        "RC_AUC": area,
        "integration": "trapezoid; origin risk 0; complete score ties",
    }


def threshold_points(rows, thresholds):
    valid = [r for r in rows if r.get("support_trainable") == 1 and r.get("support_target") in (0, 1)]
    points = []
    for t in thresholds:
        kept = [r for r in valid if r["support_score"] >= t]
        points.append(
            {
                "threshold": t,
                "coverage": len(kept) / len(valid) if valid else None,
                "all_candidate_coverage": sum(r["support_score"] >= t for r in rows) / len(rows) if rows else 0,
                "labeled_candidates": len(valid),
                "risk": sum(1 - r["support_target"] for r in kept) / len(kept) if kept else None,
                "accepted": len(kept),
            }
        )
    return points
