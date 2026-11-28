from pathlib import Path
import os
from copy import deepcopy
import json
import numpy as np
import pytest
from reliable_ovd_selector.support.features import FEATURES, matrix
from reliable_ovd_selector.selector.inference import select, postprocess
from reliable_ovd_selector.selector.model import SupportSelector
from reliable_ovd_selector.selector.training import train
from reliable_ovd_selector.utils.io import sha256
from conftest import ROOT, legacy


def test_feature_order_matches_author():
    assert FEATURES == legacy("5_train_selector.py").FEATURES == legacy("4_support_pool.py").FEATURES


@pytest.mark.parametrize("feature", FEATURES)
def test_strict_rejects_invalid(candidate, feature):
    candidate[feature] = float("nan")
    with pytest.raises(ValueError, match=feature):
        matrix([candidate])


def test_legacy_defaults_equal_author():
    r = {"image_id": 1, "bbox": [0, 0, 10, 10], "label": "cat", "objectness": 0.2, "clip_p1": 0.3}
    old = legacy("4_support_pool.py").add_support_labels([r], {}, {17: "cat"}, {"cat": 17}, 0.5, 0)[0]
    with pytest.warns(UserWarning):
        x, _, report = matrix([r], "legacy")
    assert np.array_equal(x, np.asarray([[old[0][k] for k in FEATURES]], np.float32))
    assert report["counts"]["crop_consistency"] == 1


def test_no_gt_dependency(candidate):
    x, _, _ = matrix([candidate])
    changed = deepcopy(candidate)
    changed.update(best_any_iou=1.0, best_same_iou=1.0, gt_category_id=90, support_target=0, category_id=90)
    y, _, _ = matrix([changed])
    assert np.array_equal(x, y)


def test_acceptance_boundary_and_original_ranking(candidate):
    a = {**candidate, "candidate_id": 1, "score_base": 0.8, "support_score": 0.70}
    b = {**candidate, "candidate_id": 2, "bbox": [20, 0, 10, 10], "score_base": 0.1, "support_score": 0.99}
    c = {**candidate, "candidate_id": 3, "support_score": np.nextafter(0.7, 0)}
    pred, stats = select([b, c, a])
    assert [p["candidate_id"] for p in pred] == [1, 2]
    assert [p["score"] for p in pred] == [0.8, 0.1]
    assert stats["abstained"] == 1


def test_category_nms_and_top100(candidate):
    rows = [
        {**candidate, "candidate_id": i, "bbox": [i * 20, 0, 10, 10], "score_base": 1 - i / 1000} for i in range(110)
    ]
    rows.append({**candidate, "category_id": 18, "score_base": 0.99})
    pred = postprocess(rows)
    assert len(pred) == 100
    assert len([r for r in pred if r["bbox"] == [0, 0, 10, 10]]) == 2


def test_empty():
    assert select([])[0] == []
    assert matrix([])[0].shape == (0, 17)


def training_rows():
    return [
        {
            **{k: float(y) + i * 0.001 for k in FEATURES},
            "image_id": i,
            "bbox": [0, 0, 10, 10],
            "label": "cat",
            "support_target": y,
            "support_trainable": 1,
            "support_state": "SUPPORTED" if y else "BACKGROUND",
        }
        for i in range(40)
        for y in (0, 1)
    ]


def test_train_split_refit_serialization(tmp_path):
    rows = training_rows()
    meta = train(rows, tmp_path / "train")
    ids = [
        set(json.loads((tmp_path / "train" / (k + "_image_ids.json")).read_text()))
        for k in ["train", "validation", "test"]
    ]
    assert [len(s) for s in ids] == [28, 6, 6]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    model_path = tmp_path / "train/selector.joblib"
    selector = SupportSelector(model_path, sha256(model_path))
    scored, _ = selector.score(rows)
    assert all(0 <= r["support_score"] <= 1 for r in scored)
    assert meta["internal_test"]["n"] == 12


def test_training_excludes_unmapped_and_eval_ids(tmp_path):
    rows = training_rows()
    with pytest.raises(ValueError, match="Final evaluation"):
        train(rows, tmp_path / "leak", excluded_ids=[1])


def test_untrusted_model_never_loaded(tmp_path):
    p = tmp_path / "bad.joblib"
    p.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Untrusted"):
        SupportSelector(p)


@pytest.mark.integration
def test_existing_author_selector(candidate):
    p = Path(os.environ.get("RELIABLE_OVD_SELECTOR_MODEL", ROOT / "models/Selector.joblib"))
    assert p.is_file(), "Bundled author Selector is missing"
    s = SupportSelector(p)
    assert s.features == FEATURES
    assert s.model.named_steps["lr"].C == 10.0
    out, _ = s.score([candidate])
    x, _, _ = matrix([candidate])
    assert out[0]["support_score"] == s.model.predict_proba(x)[0, 1]
