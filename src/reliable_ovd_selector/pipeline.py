"""Reproducible experiment lifecycle with hash-checked stage checkpoints."""

from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import traceback
import numpy as np
import yaml
from .utils.io import read_rows, write_rows, write_json, sha256, exclusive_directory, new_run
from .utils.assets import require
from .selector.model import SupportSelector
from .selector.inference import select, postprocess
from .candidates.schema import upstream_score, category_id
from .alignment.api import align
from .support.features import FEATURE_VERSION


def fingerprint(config):
    assets = {}
    for key, value in config.get("paths", {}).items():
        if not value:
            continue
        p = Path(value)
        if p.is_file():
            assets[key] = sha256(p)
        elif p.is_dir() and key == "faiss":
            assets[key] = {
                q.name: sha256(q) for q in sorted(p.iterdir()) if q.name in {"T.npy", "vocab.txt", "index.faiss"}
            }
        elif p.is_dir() and key == "images":
            from .upstream.extraction import image_paths

            ids_path = config["paths"].get("image_ids")
            selected_ids = json.loads(Path(ids_path).read_text()) if ids_path else None
            assets[key] = {q.name: sha256(q) for q in image_paths(p, selected_ids)}
    source = {
        p.relative_to(Path(__file__).parent).as_posix(): sha256(p)
        for p in sorted(Path(__file__).parent.rglob("*"))
        if p.suffix in {".py", ".json", ".yaml"}
    }
    assets["package_source"] = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    text = json.dumps({"config": config, "assets": assets, "feature_version": FEATURE_VERSION}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest(), assets


def run_legacy(module, args):
    import sys

    old = sys.argv
    try:
        sys.argv = [module.__name__, *map(str, args)]
        module.main()
    finally:
        sys.argv = old


def evaluate(predictions, gt_path):
    from .evaluation.reliability_metrics import outcomes
    from .evaluation.coco_metrics import evaluate as coco

    gt = json.loads(Path(gt_path).read_text(encoding="utf8"))
    metrics, records = outcomes(predictions, gt)
    metrics.update(coco(predictions, gt_path))
    return metrics, records


def predictions(rows, config, output):
    method = config.get("method", "support")
    pp = config["postprocess"]
    tau = config["selector"]["threshold"]
    if method in {"support", "shuffled", "post_align", "density"}:
        selector = SupportSelector(config["paths"]["selector"], config["selector"].get("sha256"))
        scored, imputed = selector.score(rows, config["feature_mode"])
        write_json(output / "feature_report.json", imputed)
        if method == "shuffled":
            rng = np.random.default_rng(config["seed"])
            values = rng.permutation([r["support_score"] for r in scored])
            for r, value in zip(scored, values):
                r["support_score"] = r["support_prob"] = float(value)
        write_rows(output / "support_scores.jsonl", scored)
        if method == "post_align":
            selected, stats = select(scored, tau, pp["nms_iou"], pp["max_detections"], "open")
            selected = [r for r in align(selected, config) if category_id(r) is not None]
            return selected, stats
        mapped = align(scored, config)
        if method == "density":
            target, _ = select(mapped, tau, pp["nms_iou"], pp["max_detections"])
            # Fixed candidates/NMS imply monotone count for thresholded score prefixes.
            scores = sorted(set(upstream_score(r) for r in mapped))
            lo, hi = 0, len(scores) - 1
            best = (float("inf"), 0.0, [])
            while lo <= hi:
                mid = (lo + hi) // 2
                t = scores[mid]
                pred = postprocess([r for r in mapped if upstream_score(r) >= t], pp["nms_iou"], pp["max_detections"])
                diff = abs(len(pred) - len(target))
                if (diff, t) < best[:2]:
                    best = (diff, t, pred)
                if len(pred) > len(target):
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best[2], {
                "target_count": len(target),
                "count_difference": best[0] if scores else 0,
                "base_threshold": best[1],
                "threshold_purpose": "matched output budget diagnostic",
            }
        return select(mapped, tau, pp["nms_iou"], pp["max_detections"], pp["grouping"])
    if method == "base":
        mapped = align(rows, config)
        kept = [r for r in mapped if upstream_score(r) >= config.get("base_threshold", 0.0)]
        return postprocess(kept, pp["nms_iou"], pp["max_detections"]), {"candidates": len(rows)}
    if method == "frozen":
        kept = [r for r in rows if r.get("topdets_keep")]
        return [r for r in align(kept, config) if category_id(r) is not None], {"candidate_pool": "endpoint"}
    if method in {"b5", "rescue"}:
        from .candidates import rescore, build_predictions
        from .alignment import rescue
        from .config import RESOURCE

        source = output / "rescore_input.jsonl"
        write_rows(source, rows)
        run_legacy(rescore, ["--candidates", source, "--out_dir", output / "rescore"])
        raw = output / "b5_open.json"
        run_legacy(
            build_predictions,
            [
                "--rescored_jsonl",
                output / "rescore/rescored_v15.jsonl",
                "--out_json",
                raw,
                "--candidate_pool",
                "pre_nms_keep",
                "--nms_iou",
                pp["nms_iou"],
                "--topdets",
                pp["max_detections"],
            ],
        )
        mapped = align(read_rows(raw), config)
        accepted = [r for r in mapped if category_id(r) is not None]
        if method == "rescue":
            write_rows(output / "aligned.json", accepted)
            write_rows(output / "unmapped.json", [r for r in mapped if category_id(r) is None])
            args = [
                "--l_map",
                RESOURCE / config["rescue_rule"],
                "--pred_aligned",
                output / "aligned.json",
                "--pred_unmapped",
                output / "unmapped.json",
            ]
            for flag, name in [
                ("out_rescued_only", "rescued.json"),
                ("out_unmapped_after", "unmapped_after.json"),
                ("out_merged", "rescued_merged.json"),
                ("out_stats", "rescue_stats.json"),
                ("out_label_summary", "rescue_labels.tsv"),
                ("out_audit_sample", "rescue_audit.jsonl"),
            ]:
                args.extend(["--" + flag, output / name])
            run_legacy(rescue, args)
            accepted = read_rows(output / "rescued_merged.json")
        return accepted, {"candidate_pool": "pre_nms_keep", "B5_NMS": "class_agnostic", "rescue_gt_used": False}
    raise ValueError(f"Unsupported runnable method: {method}")


def _run(config, output=None, resume=False, extract_only=False):
    if config.get("method") == "historical":
        from .experiments.history import collect

        source = config["paths"].get("history")
        records = collect(source)
        key = config.get("upstream_name", "").lower()
        return [r for r in records if key in r.get("source", "").lower()]
    cache_input = config["paths"].get("candidates")
    require(config, needs_images=not bool(cache_input), needs_selector=False if extract_only else None)
    digest, assets = fingerprint(config)
    output = Path(output) if output else new_run("outputs", config["experiment"])
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if resume:
        previous = json.loads(manifest_path.read_text(encoding="utf8"))
        if previous["fingerprint"] != digest:
            raise ValueError("Resume refused: parameters/resources changed")
        manifest = previous
    else:
        exclusive_directory(output)
        manifest = {
            "fingerprint": digest,
            "experiment": config["experiment"],
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "assets": assets,
            "python": platform.python_version(),
            "feature_version": FEATURE_VERSION,
            "steps": {},
            "command": __import__("sys").argv,
            "dependencies": {p: metadata.version(p) for p in ["numpy", "scikit-learn", "joblib", "PyYAML"]},
        }
        for package in ["torch", "torchvision", "ultralytics", "open_clip_torch", "faiss-cpu", "pycocotools"]:
            try:
                manifest["dependencies"][package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                manifest["dependencies"][package] = None
        try:
            manifest["git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            manifest["git_commit"] = None
    (output / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    write_json(manifest_path, manifest)

    def cached(stage, file):
        return (resume and manifest["steps"].get(stage) == sha256(file)) if file.is_file() else False

    def complete(stage, file):
        manifest["steps"][stage] = sha256(file)
        write_json(manifest_path, manifest)

    try:
        candidate_path = output / "candidates_full.jsonl"
        if cached("candidates", candidate_path):
            rows = read_rows(candidate_path)
        elif cache_input:
            rows = read_rows(cache_input)
            write_rows(candidate_path, rows)
            complete("candidates", candidate_path)
        else:
            from .upstream.extraction import extract

            rows = extract(config, output / "upstream")
            write_rows(candidate_path, rows)
            complete("candidates", candidate_path)
        if extract_only:
            manifest["status"] = "completed_extraction"
        else:
            evidence_path = output / "evidence.jsonl"
            if cached("evidence", evidence_path):
                rows = read_rows(evidence_path)
            else:
                from .support.pool import evidence

                ecfg = deepcopy(config)
                if cache_input:
                    ecfg["evidence"]["enrich"] = bool(config.get("recompute_evidence", False))
                rows, report = (
                    evidence(rows, ecfg)
                    if config.get("method") in {"support", "post_align", "shuffled", "density"}
                    else (rows, {"features_required": False})
                )
                write_rows(evidence_path, rows)
                write_json(output / "evidence_report.json", report)
                complete("evidence", evidence_path)
            pred_path = output / "predictions.json"
            if cached("predictions", pred_path):
                pred = read_rows(pred_path)
            else:
                pred, stats = predictions(rows, config, output)
                write_rows(pred_path, pred)
                write_json(output / "selection_stats.json", stats)
                complete("predictions", pred_path)
            if config["paths"].get("gt"):
                # Evaluation-only annotations are loaded after prediction is complete.
                metrics, records = evaluate(pred, config["paths"]["gt"])
                write_json(output / "metrics.json", metrics)
                from .experiments.history import write_csv

                write_csv(output / "summary.csv", [{"experiment": config["experiment"], **metrics}])
                write_rows(output / "prediction_records.jsonl", records)
            if config.get("visualize") and config["paths"].get("images"):
                from .utils.visualize import draw_predictions

                draw_predictions(config["paths"]["images"], pred, output / "visualizations")
            manifest["status"] = "completed"
        manifest["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        (output / "run.log").write_text("Completed successfully.\n", encoding="utf8")
    except Exception:
        manifest["status"] = "failed"
        manifest["error"] = traceback.format_exc()
        write_json(manifest_path, manifest)
        (output / "run.log").write_text(manifest["error"], encoding="utf8")
        raise
    return {"output": str(output.resolve()), "status": manifest["status"]}


def run(config, output=None, resume=False, extract_only=False):
    """Keep console output in the completed run without changing failure safeguards."""
    if config.get("method") == "historical":
        return _run(config, output, resume, extract_only)
    from contextlib import redirect_stdout, redirect_stderr
    import io
    import sys

    class Tee:
        def __init__(self, stream, buffer):
            self.stream, self.buffer = stream, buffer

        def write(self, text):
            self.buffer.write(text)
            return self.stream.write(text)

        def flush(self):
            self.stream.flush()

        def isatty(self):
            return False

    target = Path(output) if output else new_run("outputs", config["experiment"])
    capture = io.StringIO()
    with redirect_stdout(Tee(sys.stdout, capture)), redirect_stderr(Tee(sys.stderr, capture)):
        result = _run(config, target, resume, extract_only)
    with (target / "run.log").open("a" if resume else "w", encoding="utf8") as f:
        f.write(capture.getvalue())
        f.write("Completed successfully.\n")
    return result
