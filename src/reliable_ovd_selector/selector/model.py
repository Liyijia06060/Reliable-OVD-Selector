"""Trusted selector loading with exact schema and positive-class validation."""

from pathlib import Path
import warnings
import joblib
import numpy as np
from ..support.features import FEATURES, FEATURE_VERSION, matrix
from ..utils.io import sha256

KNOWN_MAIN_SHA256 = "9a05050830e7c94c94a52915a254ea457da5d4bd709edb4c7184e18178fb6786"


class SupportSelector:
    def __init__(self, path, trusted_sha256=None, expected_features=None):
        self.path = Path(path)
        self.sha256 = sha256(self.path)
        # A digest in an author-controlled local config explicitly identifies trusted bytes.
        expected_hash = trusted_sha256 or KNOWN_MAIN_SHA256
        if self.sha256 != expected_hash:
            raise ValueError("Untrusted joblib: supply the reviewed model SHA256 in selector.sha256")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = joblib.load(self.path)
        self.load_warnings = [str(w.message) for w in caught]
        for message in self.load_warnings:
            warnings.warn(message, stacklevel=2)
        if isinstance(obj, dict):
            self.model = next((obj[k] for k in ("model", "pipeline", "clf") if k in obj), None)
            self.features = list(obj.get("features", obj.get("metadata", {}).get("features", FEATURES)))
            self.metadata = obj.get("metadata", {})
        else:
            self.model, self.features, self.metadata = obj, list(FEATURES), {}
        if self.metadata.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise ValueError("Selector feature version mismatch")
        expected_features = list(FEATURES if expected_features is None else expected_features)
        if self.features != expected_features:
            raise ValueError("Selector feature order differs from the requested schema")
        if self.model is None or int(getattr(self.model, "n_features_in_", -1)) != len(self.features):
            raise ValueError("Selector input dimension mismatch")
        steps = getattr(self.model, "named_steps", {})
        if "scaler" not in steps or "lr" not in steps:
            raise ValueError("Expected StandardScaler + LogisticRegression pipeline")
        classes = list(self.model.classes_)
        if classes != [0, 1]:
            raise ValueError(f"Expected binary support classes [0, 1], got {classes}")

    def score(self, rows, mode="strict"):
        x, prepared, report = matrix(rows, mode, self.features)
        scores = self.model.predict_proba(x)[:, 1] if len(x) else np.empty(0)
        if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Invalid selector support scores")
        result = []
        for row, score in zip(prepared, scores):
            row["support_score"] = row["support_prob"] = float(score)
            result.append(row)
        return result, report
