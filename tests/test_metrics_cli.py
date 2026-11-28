import json
import subprocess
import sys
import pytest
from reliable_ovd_selector.config import resolve, load_yaml
from reliable_ovd_selector.evaluation.candidate_metrics import binary_metrics
from reliable_ovd_selector.evaluation.risk_coverage import curve
from reliable_ovd_selector.evaluation.reliability_metrics import outcomes
from reliable_ovd_selector.evaluation.coco_metrics import evaluate
from reliable_ovd_selector.utils.io import write_rows, read_rows, exclusive_directory


def gt():
    return {
        "info": {},
        "images": [
            {"id": 1, "file_name": "1.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "2.jpg", "width": 100, "height": 100},
        ],
        "categories": [{"id": 17, "name": "cat"}, {"id": 18, "name": "dog"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 17, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0}],
    }


def test_reliability_definition():
    rows = [
        {"image_id": 1, "category_id": c, "bbox": b, "score": s}
        for c, b, s in [
            (17, [0, 0, 10, 10], 0.9),
            (17, [0, 0, 10, 10], 0.8),
            (18, [0, 0, 10, 10], 0.7),
            (17, [50, 0, 10, 10], 0.6),
        ]
    ]
    m, r = outcomes(rows, gt())
    assert [x["outcome"] for x in r] == ["TP", "DUP", "MC", "HAL"]
    assert m["UNR"] == 0.5 and m["HOR"] == 0.25 and m["FPPI"] == 0.5


def test_coco_perfect_and_empty(tmp_path):
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(gt()))
    pred = [{"image_id": 1, "category_id": 17, "bbox": [0, 0, 10, 10], "score": 0.9}]
    assert evaluate(pred, p)["AP"] == pytest.approx(1)
    assert evaluate([], p)["AP"] == 0


def test_binary_hand_calculation():
    m = binary_metrics([0, 1], [0.1, 0.9])
    assert m["AUROC"] == 1 and m["AUPR"] == 1
    assert m["Brier"] == pytest.approx(0.01) and m["ECE"] == pytest.approx(0.1)


def test_risk_ties_and_empty():
    c = curve([0, 1, 1], [0.9, 0.9, 0.2])
    assert [x["accepted"] for x in c["points"]] == [2, 3]
    assert c["points"][0]["risk"] == 0.5
    assert curve([], [])["RC_AUC"] is None


def test_config_inheritance_and_override(tmp_path):
    (tmp_path / "base.yaml").write_text("selector:\n  threshold: 0.4\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\npostprocess:\n  nms_iou: 0.5\n")
    cfg = resolve("main", tmp_path / "child.yaml", ["selector.threshold=0.8"])
    assert cfg["selector"]["threshold"] == 0.8 and cfg["postprocess"]["nms_iou"] == 0.5


def test_config_cycle(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("extends: a.yaml")
    with pytest.raises(ValueError, match="cycle"):
        load_yaml(p)


@pytest.mark.parametrize("ext", ["json", "jsonl"])
def test_io_roundtrip(tmp_path, ext):
    p = tmp_path / ("rows." + ext)
    write_rows(p, [{"name": "猫", "score": 0.7}])
    assert read_rows(p) == [{"name": "猫", "score": 0.7}]


def test_refuses_overwrite(tmp_path):
    (tmp_path / "keep.txt").write_text("preserve")
    with pytest.raises(FileExistsError):
        exclusive_directory(tmp_path)


@pytest.mark.parametrize("args", [["list"], ["show", "main"], ["run", "main", "--dry-run"], ["doctor"]])
def test_cli_without_gpu(args):
    p = subprocess.run([sys.executable, "-m", "reliable_ovd_selector.cli", *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)


def test_nested_synthetic_history(tmp_path):
    from reliable_ovd_selector.experiments.history import collect

    p = tmp_path / "summary.json"
    # Synthetic parsing fixture; not a measured experiment.
    p.write_text(json.dumps({"results": {"AP": 0.5}, "private_path": "excluded"}))
    result = collect(tmp_path)
    assert result[0]["metrics"]["AP"] == 0.5
    assert "private_path" not in result[0]["metrics"]


def test_yaml_selects_experiment(tmp_path):
    p = tmp_path / "experiment.yaml"
    p.write_text("experiment: b5\n")
    cfg = resolve(config=p)
    assert cfg["method"] == "b5" and cfg["candidate_pool"] == "pre_nms_keep"


@pytest.mark.parametrize("command", ["predict", "infer", "dump-candidates"])
def test_image_dry_run_is_gt_free(tmp_path, command):
    from reliable_ovd_selector.cli import dispatch, parser

    p = tmp_path / "paths.yaml"
    p.write_text("paths:\n  gt: absent.json\n  candidates: absent.jsonl\n")
    result = dispatch(parser().parse_args([command, "--config", str(p), "--dry-run"]))
    assert "gt" not in result["config"]["paths"]
    assert "candidates" not in result["config"]["paths"]
    assets = {r["asset"] for r in result["assets"]}
    assert {"images", "yolo", "clip_checkpoint", "faiss"} <= assets
    assert ("selector" in assets) == (command != "dump-candidates")


def test_apply_requires_candidates_and_honors_input(tmp_path):
    from reliable_ovd_selector.cli import dispatch, parser

    with pytest.raises(ValueError, match="requires --input"):
        dispatch(parser().parse_args(["apply-selector", "--dry-run"]))
    p = tmp_path / "candidates.jsonl"
    result = dispatch(parser().parse_args(["apply-selector", "--input", str(p), "--dry-run"]))
    assert result["config"]["paths"]["candidates"] == str(p)
    assert {r["asset"] for r in result["assets"]} == {"selector"}


def test_build_predictions_honors_topk(tmp_path):
    from reliable_ovd_selector.cli import dispatch, parser

    rows = [{"image_id": 1, "bbox": [i * 20, 0, 10, 10], "label": "cat",
             "score_v15": 0.9 - i * 0.1, "pre_nms_keep": True} for i in range(3)]
    p = tmp_path / "rescored.jsonl"
    write_rows(p, rows)
    out = tmp_path / "predictions"
    dispatch(parser().parse_args(["build-predictions", "--input", str(p), "--output", str(out),
                                  "--set", "postprocess.max_detections=1"]))
    assert len(read_rows(out / "predictions.json")) == 1


@pytest.mark.parametrize("args", [["results"], ["run", "cross_owlv2"]])
def test_unpublished_results_require_explicit_source(args):
    from reliable_ovd_selector.cli import dispatch, parser

    with pytest.raises(ValueError, match="results are not distributed"):
        dispatch(parser().parse_args(args))
