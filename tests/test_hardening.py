import json
from copy import deepcopy
import pytest
from reliable_ovd_selector.support.pool import label
from reliable_ovd_selector.support.features import matrix
from reliable_ovd_selector.config import resolve
from reliable_ovd_selector.utils.assets import check
from reliable_ovd_selector.pipeline import fingerprint


def test_standard_order_and_rejected_stale_mapping(tmp_path):
    gt = tmp_path / "gt.json"
    gt.write_text(
        json.dumps(
            {
                "images": [{"id": 1}],
                "categories": [{"id": 17, "name": "cat"}],
                "annotations": [{"image_id": 1, "category_id": 17, "bbox": [0, 0, 10, 10]}],
            }
        )
    )
    rows = [
        {
            "image_id": 1,
            "candidate_id": i,
            "bbox": [0, 0, 10, 10],
            "label": "cat",
            "align_mapped": i % 2,
            "category_id": 17,
            "mapped_category_id": 17,
        }
        for i in range(3)
    ]
    out, _ = label(rows, gt, "standard")
    assert [r["candidate_id"] for r in out] == [0, 1, 2]
    assert [r["support_state"] for r in out] == ["UNMAPPED_OVERLAP", "SUPPORTED", "UNMAPPED_OVERLAP"]
    assert rows[0]["category_id"] == 17


def test_feature_version_rejected(candidate):
    candidate["feature_version"] = "incompatible"
    with pytest.raises(ValueError, match="version"):
        matrix([candidate])


def test_baseline_does_not_require_selector():
    assert not any(r["asset"] == "selector" for r in check(resolve("base")))
    assert not any(r["asset"] == "selector" for r in check(resolve("main"), False, False))


def test_cache_includes_source_identity():
    cfg = resolve()
    a, assets = fingerprint(cfg)
    assert len(assets["package_source"]) == 64
    cfg = deepcopy(cfg)
    cfg["selector"]["threshold"] = 0.71
    assert fingerprint(cfg)[0] != a


def test_corrupt_image_refused_before_model(tmp_path):
    # Preflight is exercised through the same validator called by extraction.
    from reliable_ovd_selector.upstream.extraction import validate_images

    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unreadable"):
        validate_images([p])


def test_stage_resume_rejects_changed_parameters_and_repairs_corruption(tmp_path, candidate):
    from reliable_ovd_selector.pipeline import run
    from reliable_ovd_selector.utils.io import write_rows, read_rows

    source = tmp_path / "candidates.jsonl"
    write_rows(source, [candidate])
    cfg = resolve("base", overrides=["paths.candidates=" + source.as_posix()])
    out = tmp_path / "run"
    assert run(cfg, out)["status"] == "completed"
    first = read_rows(out / "predictions.json")
    with pytest.raises(FileExistsError):
        run(cfg, out)
    assert run(cfg, out, resume=True)["status"] == "completed"
    (out / "predictions.json").write_text("[]")
    run(cfg, out, resume=True)
    assert read_rows(out / "predictions.json") == first
    changed = deepcopy(cfg)
    changed["base_threshold"] = 1
    with pytest.raises(ValueError, match="Resume refused"):
        run(changed, out, resume=True)


def test_empty_cached_pipeline(tmp_path):
    from reliable_ovd_selector.pipeline import run

    source = tmp_path / "empty.jsonl"
    source.write_text("")
    cfg = resolve("base", overrides=["paths.candidates=" + source.as_posix()])
    run(cfg, tmp_path / "empty_run")
    assert json.loads((tmp_path / "empty_run/predictions.json").read_text()) == []


def test_candidate_pool_cannot_mislabel_method():
    with pytest.raises(ValueError, match="requires candidate_pool"):
        resolve("main", overrides=["candidate_pool=pre_nms_keep"])


def test_unlabeled_sweep_does_not_invent_risk():
    from reliable_ovd_selector.evaluation.risk_coverage import threshold_points

    result = threshold_points([{"support_score": 0.8}], [0.7])[0]
    assert result["risk"] is None and result["coverage"] is None
    assert result["all_candidate_coverage"] == 1


def test_fixed_image_subset_without_copying_dataset(tmp_path):
    from reliable_ovd_selector.upstream.extraction import image_paths

    for n in (1, 2, 3):
        (tmp_path / f"{n:012d}.jpg").write_bytes(b"fixture")
    assert [p.name for p in image_paths(tmp_path, [1, 3])] == ["000000000001.jpg", "000000000003.jpg"]
    with pytest.raises(ValueError, match="not found"):
        image_paths(tmp_path, [4])
