"""Verify the author's frozen 20k image selection without resampling."""

from pathlib import Path
import csv
import json
from ..utils.io import sha256

EXPECTED_SHA256 = "28dc039ad68aad8f33b457874f664b2d9148ae0cd4ad39f8c8150f97c62cda88"


def verify(directory, excluded_gt=()):
    if not directory:
        raise ValueError("Supply original selection directory via --input or paths.data_selection")
    d = Path(directory)
    ids = json.loads((d / "train20k_image_ids.json").read_text())
    ranked = json.loads((d / "train20k_image_ids_ranked.json").read_text())
    gt = json.loads((d / "instances_train2017_train20k.json").read_text())
    report = json.loads((d / "selection_report.json").read_text())
    with (d / "train20k_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    idset = set(ids)
    names = {i["file_name"].lower() for i in gt["images"]}
    checks = {
        "sha256": sha256(d / "train20k_image_ids.json") == EXPECTED_SHA256,
        "unique_20000": len(ids) == len(idset) == 20000,
        "ranked_ids": len(ranked) == 20000 and set(ranked) == idset,
        "manifest": len(manifest) == 20000 and {int(r["image_id"]) for r in manifest} == idset,
        "annotations": len(gt["annotations"]) == 166930 and all(a["image_id"] in idset for a in gt["annotations"]),
        "images": len(gt["images"]) == 20000 and {i["id"] for i in gt["images"]} == idset,
        "categories": len(gt["categories"]) == 80,
        "report_counts": report["selected_images"] == len(ids)
        and report["selected_dataset"]["annotation_count"] == len(gt["annotations"]),
    }
    overlap = []
    for file in excluded_gt:
        target = json.loads(Path(file).read_text())["images"]
        overlap.append(
            {
                "source": Path(file).name,
                "ids": len(idset & {i["id"] for i in target}),
                "file_names": len(names & {i["file_name"].lower() for i in target}),
                "images": len(target),
            }
        )
    checks["supplied_exclusion_sets"] = all(x["ids"] == x["file_names"] == 0 for x in overlap)
    if not all(checks.values()):
        raise ValueError(f"Selection verification failed: {checks}")
    return {
        "checks": checks,
        "sha256": sha256(d / "train20k_image_ids.json"),
        "exclusion_sets": overlap,
        "full_val2017_independently_checked": any(x["images"] == 5000 for x in overlap),
        "unmet_categories": report["category_targets_unmet"],
        "selected_images": 20000,
        "annotations": 166930,
        "categories": 80,
    }
