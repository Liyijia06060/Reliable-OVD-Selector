"""Command line entry point. Heavy vision imports are deferred until inference."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from .config import resolve, RESOURCE
from .utils.io import read_rows, write_rows, write_json, exclusive_directory


def runtime_environment():
    cache = Path("outputs/runtime").resolve()
    for name in ["HF_HOME", "TORCH_HOME", "MPLCONFIGDIR", "YOLO_CONFIG_DIR", "TMP", "TEMP", "XDG_CACHE_HOME"]:
        p = cache / name.lower()
        p.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(p)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True


def parser():
    p = argparse.ArgumentParser(prog="reliable-ovd", description=__doc__)
    p.add_argument("--version", action="version", version="0.1.0")
    sub = p.add_subparsers(dest="command", required=True)
    for command in [
        "doctor",
        "list",
        "check-assets",
        "show",
        "run",
        "infer",
        "dump-candidates",
        "align",
        "rescore",
        "build-predictions",
        "build-support",
        "train-selector",
        "apply-selector",
        "predict",
        "evaluate",
        "sweep",
        "compare",
        "results",
        "select-data",
        "ablate",
    ]:
        s = sub.add_parser(command)
        if command in {"show", "run"}:
            s.add_argument("experiment", nargs="?")
        s.add_argument("--config")
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        s.add_argument("--input")
        s.add_argument("--images")
        s.add_argument("--gt")
        s.add_argument("--output")
        s.add_argument("--selector")
        s.add_argument("--sha256")
        s.add_argument("--device")
        s.add_argument("--threshold", type=float)
        s.add_argument("--feature-mode", choices=["strict", "legacy"])
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--resume", action="store_true")
        s.add_argument("--visualize", action="store_true")
        s.add_argument("--thresholds", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80")
        s.add_argument("--history")
        s.add_argument("--compare", nargs="+")
        s.add_argument("--regenerate", action="store_true")
        s.add_argument("--candidate-level", action="store_true")
        s.add_argument("--exclude-gt", action="append", default=[])
        s.add_argument("--allow-custom-development", action="store_true")
        s.add_argument("--features", help="Comma-separated explicit feature subset for retrained ablations")
    return p


def dispatch(args):
    from .experiments.registry import REGISTRY
    from .utils.assets import check

    name = getattr(args, "experiment", None)
    cfg = resolve(name, args.config, args.set)
    for key, value in [
        ("images", args.images),
        ("gt", args.gt),
        ("selector", args.selector),
        ("history", args.history),
    ]:
        if value:
            cfg["paths"][key] = str(Path(value).resolve())
    if args.device:
        cfg["device"] = args.device
    if args.threshold is not None:
        cfg["selector"]["threshold"] = args.threshold
    if args.sha256:
        cfg["selector"]["sha256"] = args.sha256
    if args.feature_mode:
        cfg["feature_mode"] = args.feature_mode
    if args.visualize:
        cfg["visualize"] = True
    c = args.command
    if args.input and c in {"run", "apply-selector"}:
        cfg["paths"]["candidates"] = str(Path(args.input).resolve())
    if c in {"predict", "infer", "dump-candidates"}:
        cfg["paths"].pop("candidates", None)
        cfg["paths"].pop("gt", None)
    if c == "apply-selector" and not cfg["paths"].get("candidates"):
        raise ValueError("apply-selector requires --input or paths.candidates")
    if c == "list":
        return REGISTRY
    if c == "show":
        return cfg
    if c == "doctor":
        packages = {}
        for package in [
            "numpy",
            "scikit-learn",
            "joblib",
            "PyYAML",
            "torch",
            "torchvision",
            "ultralytics",
            "open_clip_torch",
            "faiss-cpu",
            "pycocotools",
            "scipy",
            "pandas",
            "Pillow",
            "opencv-python",
        ]:
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = None
        return {
            "python": sys.version,
            "packages": packages,
            "assets": check(cfg, True),
            "selector_sklearn_reference": "1.7.2",
            "feature_version": "src4-17d-v1",
        }
    if c == "check-assets":
        return check(cfg, True)
    if args.dry_run:
        return {
            "dry_run": True,
            "command": c,
            "config": cfg,
            "assets": check(cfg, not bool(cfg["paths"].get("candidates")), False if c == "dump-candidates" else None),
        }
    if c in {"run", "predict", "infer", "dump-candidates", "apply-selector"}:
        from .pipeline import run

        return run(cfg, args.output, args.resume, extract_only=c == "dump-candidates")
    if c == "results":
        from .experiments.history import collect

        data = collect(args.history or cfg["paths"].get("history"))
        if args.output:
            write_json(args.output, data)
        return data
    if c == "compare":
        from .experiments.history import compare

        if not args.compare:
            raise ValueError("compare requires --compare metrics1.json metrics2.json")
        data = compare(args.compare)
        if args.output:
            write_json(args.output, data)
        return data
    if c == "select-data":
        from .support.selection_validation import verify

        if args.regenerate:
            from .support import data_selection
            from .pipeline import run_legacy

            if not args.gt or not args.output or not args.exclude_gt:
                raise ValueError("Regeneration requires --gt --output and --exclude-gt")
            exclusive_directory(args.output)
            cmd = ["--gt", args.gt, "--out_dir", args.output]
            for gt in args.exclude_gt:
                if not Path(gt).is_file():
                    raise FileNotFoundError(gt)
                cmd += ["--exclude_gt", gt]
            run_legacy(data_selection, cmd)
            return verify(args.output, args.exclude_gt)
        return verify(args.input or cfg["paths"].get("data_selection"), args.exclude_gt)
    if not args.output:
        raise ValueError(f"{c} requires --output")
    out = exclusive_directory(args.output)
    if c == "evaluate":
        from .pipeline import evaluate

        if args.candidate_level:
            from .evaluation.candidate_metrics import evaluate_candidates
            from .evaluation.risk_coverage import curve

            rows = read_rows(args.input)
            valid = [
                r
                for r in rows
                if r.get("support_trainable") == 1
                and r.get("support_target") in (0, 1)
                and not str(r.get("support_state", "")).startswith("UNMAPPED")
            ]
            metrics = evaluate_candidates(rows)
            write_json(out / "metrics.json", metrics)
            write_json(
                out / "risk_coverage.json",
                curve([r["support_target"] for r in valid], [r["support_score"] for r in valid]),
            )
            return metrics
        metrics, records = evaluate(read_rows(args.input), args.gt or cfg["paths"]["gt"])
        write_json(out / "metrics.json", metrics)
        write_rows(out / "prediction_records.jsonl", records)
        return metrics
    if c == "align":
        from .alignment.api import align

        rows = align(read_rows(args.input), cfg)
        write_rows(out / "aligned.jsonl", rows)
        return {"rows": len(rows), "mapped": sum(r["align_mapped"] for r in rows)}
    if c == "build-support":
        from .support.pool import evidence, label
        from .alignment.api import align

        rows = read_rows(args.input)
        if cfg.get("recompute_evidence", False):
            rows, _ = evidence(rows, cfg)
        from .support.features import matrix

        _, rows, feature_report = matrix(rows, cfg["feature_mode"])
        write_json(out / "feature_report.json", feature_report)
        if cfg["protocol"] == "standard":
            rows = align(rows, cfg)
        rows, stats = label(rows, args.gt or cfg["paths"]["gt"], cfg["protocol"])
        write_rows(out / "support_labeled.jsonl", rows)
        write_json(out / "support_stats.json", stats)
        return stats
    if c in {"rescore", "build-predictions"}:
        from .pipeline import run_legacy

        if c == "rescore":
            from .candidates import rescore as module

            cmd = ["--candidates", args.input, "--out_dir", out]
        else:
            from .candidates import build_predictions as module

            cmd = [
                "--rescored_jsonl",
                args.input,
                "--out_json",
                out / "predictions.json",
                "--candidate_pool",
                "pre_nms_keep",
                "--nms_iou", cfg["postprocess"]["nms_iou"],
                "--topdets", cfg["postprocess"]["max_detections"],
            ]
        run_legacy(module, cmd)
        return {"output": str(out)}
    if c in {"train-selector", "ablate"}:
        from .selector.training import train

        rows = read_rows(args.input)
        if not args.allow_custom_development:
            allowed = set(json.loads((RESOURCE / "train20k_image_ids.json").read_text()))
            if any(int(r["image_id"]) not in allowed for r in rows):
                raise ValueError(
                    "Training IDs outside the fixed train20k pool; use --allow-custom-development for a separate protocol"
                )
        excluded = set()
        for p in args.exclude_gt:
            excluded.update(int(i["id"]) for i in json.loads(Path(p).read_text())["images"])
        if c == "train-selector":
            features = args.features.split(",") if args.features else None
            return train(rows, out, features, cfg["seed"], cfg["feature_mode"], excluded)
        groups = json.loads((RESOURCE / "feature_groups.json").read_text())
        results = {}
        for group, features in groups.items():
            results[group] = train(rows, out / group, features, cfg["seed"], cfg["feature_mode"], excluded)
        write_json(out / "ablation_metrics.json", results)
        return results
    if c == "sweep":
        from .selector.model import SupportSelector
        from .pipeline import evaluate
        from .evaluation.risk_coverage import threshold_points

        rows = read_rows(args.input)
        scored, _ = SupportSelector(cfg["paths"]["selector"], cfg["selector"].get("sha256")).score(
            rows, cfg["feature_mode"]
        )
        thresholds = [float(v) for v in args.thresholds.split(",")]
        points = threshold_points(scored, thresholds)
        from .alignment.api import align
        from .selector.inference import select

        mapped = align(scored, cfg)
        for point in points:
            t = point["threshold"]
            sub = out / ("tau_" + format(t, ".3f"))
            sub.mkdir()
            pred, stats = select(mapped, t, cfg["postprocess"]["nms_iou"], cfg["postprocess"]["max_detections"])
            write_rows(sub / "predictions.json", pred)
            point.update(stats)
            if cfg["paths"].get("gt"):
                metrics, _ = evaluate(pred, cfg["paths"]["gt"])
                point["metrics"] = metrics
        write_json(out / "threshold_sweep.json", points)
        return points
    raise ValueError(f"Unknown command {c}")


def main():
    args = parser().parse_args()
    runtime_environment()
    try:
        result = dispatch(args)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
