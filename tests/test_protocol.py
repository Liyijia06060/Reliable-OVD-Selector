import json
import pytest
from reliable_ovd_selector.support.labeling import add_support_labels
from reliable_ovd_selector.support.geometry import iou_xywh
from reliable_ovd_selector.alignment import rescue
from reliable_ovd_selector.config import resolve
from reliable_ovd_selector.alignment.api import align
from reliable_ovd_selector.candidates.schema import image_id, upstream_score
from reliable_ovd_selector.candidates import rescore, build_predictions
from reliable_ovd_selector.pipeline import run_legacy
from conftest import legacy, ROOT


@pytest.mark.parametrize(
    "label,box,state,target",
    [
        ("cat", [0, 0, 10, 10], "SUPPORTED", 1),
        ("dog", [0, 0, 10, 10], "SEMANTIC_MISMATCH", 0),
        ("cat", [30, 0, 10, 10], "BACKGROUND", 0),
        ("unknown", [0, 0, 10, 10], "UNMAPPED_OVERLAP", None),
        ("unknown", [30, 0, 10, 10], "UNMAPPED_BACKGROUND", None),
    ],
)
def test_support_states(label, box, state, target):
    r = {"image_id": 1, "label": label, "bbox": box}
    args = (
        [r],
        {1: [{"bbox": [0, 0, 10, 10], "category_id": 17}]},
        {17: "cat", 18: "dog"},
        {"cat": 17, "dog": 18},
        0.5,
        0,
    )
    new = add_support_labels(*args)
    old = legacy("4_support_pool.py").add_support_labels(*args)
    assert new == old
    assert new[0][0]["support_state"] == state and new[0][0]["support_target"] == target


def test_fallback_explicit():
    r = {"image_id": 1, "bbox": [0, 0, 10, 10], "label": "unknown", "coco80_name": "cat"}
    args = ([r], {}, {17: "cat"}, {"cat": 17}, 0.5)
    assert add_support_labels(*args, 0)[0][0]["support_trainable"] == 0
    assert add_support_labels(*args, 1)[0][0]["mapped_by"] == "coco80_fallback"
    cfg = resolve("main")
    assert align([r], cfg)[0]["category_id"] == 17


@pytest.mark.parametrize("name", ["scene.jpg", "holiday.png", "000000009590.jpg"])
def test_stable_image_ids(name):
    assert image_id(name) == image_id(name)
    if name[0].isdigit():
        assert image_id(name) == 9590
    else:
        assert image_id(name) > 2**52


def test_iou_boundary():
    assert iou_xywh([0, 0, 10, 10], [0, 0, 5, 10]) == 0.5


def test_no_gt_score_fallback():
    with pytest.raises(KeyError):
        upstream_score({"gt_score": 0.8})


def test_rescore_and_b5_exact_compatibility(tmp_path, candidate):
    rows = [
        {
            **candidate,
            "candidate_id": i,
            "score": 0.1 + i * 0.1,
            "raw_score": 0.1 + i * 0.1,
            "label": "cat" if i % 2 else "dog",
            "bbox": [i, 0, 10, 10],
            "pre_nms_keep": i % 2 == 0,
        }
        for i in range(6)
    ]
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = tmp_path / "old"
    b = tmp_path / "new"
    run_legacy(legacy("1_rescore.py"), ["--candidates", source, "--out_dir", a])
    run_legacy(rescore, ["--candidates", source, "--out_dir", b])
    assert (a / "rescored_v15.jsonl").read_text() == (b / "rescored_v15.jsonl").read_text()
    for module, path in [(legacy("2_build_pred.py"), a), (build_predictions, b)]:
        run_legacy(module, ["--rescored_jsonl", path / "rescored_v15.jsonl", "--out_json", path / "pred.json"])
    assert json.loads((a / "pred.json").read_text()) == json.loads((b / "pred.json").read_text())


@pytest.mark.parametrize("level", [1, 2])
def test_rescue_preserves_box_and_score(candidate, level):
    rule = {
        "level": level,
        "source_label": "cat",
        "allowed_targets": [{"target_name": "dog", "target_category_id": 18}],
    }
    candidate["coco80_name"] = "dog"
    ok, name, cid, _ = rescue.choose_target(candidate, rule)
    assert ok
    result = rescue.make_row(candidate, rule, name, cid)
    old = legacy("3_L_apply.py").make_row(candidate, rule, name, cid)
    assert result == old
    assert result["bbox"] == candidate["bbox"] and result["score"] == candidate["score"]


def test_fixed_data_ids_hash():
    from reliable_ovd_selector.utils.io import sha256

    assert (
        sha256(ROOT / "src/reliable_ovd_selector/resources/train20k_image_ids.json")
        == "28dc039ad68aad8f33b457874f664b2d9148ae0cd4ad39f8c8150f97c62cda88"
    )
