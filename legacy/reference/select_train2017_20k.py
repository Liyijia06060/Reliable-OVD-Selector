#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


SMALL_MAX = 32.0 ** 2
MEDIUM_MAX = 96.0 ** 2


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--gt", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_select", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--min_cat_images", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1000)
    parser.add_argument(
        "--exclude_gt",
        action="append",
        default=[],
    )

    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        if compact:
            json.dump(
                value,
                file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        else:
            json.dump(
                value,
                file,
                ensure_ascii=False,
                indent=2,
            )


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def valid_bbox(annotation):
    bbox = annotation.get("bbox")

    if not isinstance(bbox, list) or len(bbox) != 4:
        return False

    try:
        width = float(bbox[2])
        height = float(bbox[3])
    except Exception:
        return False

    return (
        math.isfinite(width)
        and math.isfinite(height)
        and width > 0.0
        and height > 0.0
    )


def annotation_area(annotation):
    try:
        value = float(annotation.get("area", 0.0))

        if math.isfinite(value) and value > 0.0:
            return value
    except Exception:
        pass

    bbox = annotation.get("bbox", [0, 0, 0, 0])

    try:
        return max(0.0, float(bbox[2]) * float(bbox[3]))
    except Exception:
        return 0.0


def normalize_static(values):
    values = np.asarray(values, dtype=np.float32)

    if values.size == 0:
        return values

    lo = float(values.min())
    hi = float(values.max())

    if hi <= lo:
        return np.zeros_like(values)

    return (values - lo) / (hi - lo)


def main():
    args = parse_args()

    gt_path = Path(args.gt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("COCO train2017 deterministic 20k selection")
    print("GT             =", gt_path)
    print("Output         =", out_dir)
    print("Requested      =", args.n_select)
    print("Seed           =", args.seed)
    print("Min/category   =", args.min_cat_images)
    print("Batch size     =", args.batch_size)
    print("============================================================")

    gt = load_json(gt_path)

    images = sorted(
        gt.get("images", []),
        key=lambda row: int(row["id"]),
    )

    categories = sorted(
        gt.get("categories", []),
        key=lambda row: int(row["id"]),
    )

    annotations = gt.get("annotations", [])

    if not images:
        raise RuntimeError("GT 中没有 images")

    if not categories:
        raise RuntimeError("GT 中没有 categories")

    category_ids = [int(row["id"]) for row in categories]

    category_names = {
        int(row["id"]): str(row["name"])
        for row in categories
    }

    category_index = {
        category_id: index
        for index, category_id in enumerate(category_ids)
    }

    image_by_id = {
        int(row["id"]): row
        for row in images
    }

    annotations_by_image = defaultdict(list)

    for annotation in annotations:
        try:
            image_id = int(annotation["image_id"])
            category_id = int(annotation["category_id"])
        except Exception:
            continue

        if (
            image_id in image_by_id
            and category_id in category_index
            and valid_bbox(annotation)
        ):
            annotations_by_image[image_id].append(annotation)

    # ------------------------------------------------------------
    # 排除测试图：同时检查 image_id 和 file_name。
    # ------------------------------------------------------------

    excluded_ids = set()
    excluded_names = set()
    exclusion_sources = []

    for exclude_path_text in args.exclude_gt:
        exclude_path = Path(exclude_path_text)

        if not exclude_path.is_file():
            continue

        exclusion_gt = load_json(exclude_path)

        for row in exclusion_gt.get("images", []):
            try:
                excluded_ids.add(int(row["id"]))
            except Exception:
                pass

            file_name = str(row.get("file_name", "")).strip()

            if file_name:
                excluded_names.add(Path(file_name).name.lower())

        exclusion_sources.append(str(exclude_path))

    # ------------------------------------------------------------
    # 为每张图构建多标签及场景特征。
    # 只使用至少包含一个有效非 crowd 实例的图片。
    # ------------------------------------------------------------

    records = []

    for image in images:
        image_id = int(image["id"])
        file_name = str(image.get("file_name", ""))

        if (
            image_id in excluded_ids
            or Path(file_name).name.lower() in excluded_names
        ):
            continue

        image_annotations = annotations_by_image.get(image_id, [])

        regular_annotations = [
            annotation
            for annotation in image_annotations
            if int(annotation.get("iscrowd", 0)) == 0
        ]

        if not regular_annotations:
            continue

        present_categories = sorted({
            int(annotation["category_id"])
            for annotation in regular_annotations
            if int(annotation["category_id"]) in category_index
        })

        if not present_categories:
            continue

        n_small = 0
        n_medium = 0
        n_large = 0

        for annotation in regular_annotations:
            area = annotation_area(annotation)

            if area < SMALL_MAX:
                n_small += 1
            elif area < MEDIUM_MAX:
                n_medium += 1
            else:
                n_large += 1

        n_objects = len(regular_annotations)
        n_categories = len(present_categories)

        has_iscrowd = any(
            int(annotation.get("iscrowd", 0)) == 1
            for annotation in image_annotations
        )

        crowd_scene = bool(has_iscrowd or n_objects >= 10)
        small_dense = bool(n_small >= 5)
        multi_class = bool(n_categories >= 4)

        records.append({
            "image_id": image_id,
            "file_name": file_name,
            "categories": present_categories,
            "n_objects": n_objects,
            "n_categories": n_categories,
            "n_small": n_small,
            "n_medium": n_medium,
            "n_large": n_large,
            "has_small": n_small > 0,
            "has_medium": n_medium > 0,
            "has_large": n_large > 0,
            "has_iscrowd": has_iscrowd,
            "crowd_scene": crowd_scene,
            "small_dense": small_dense,
            "multi_class": multi_class,
        })

    n_eligible = len(records)
    n_select = int(args.n_select)

    if n_eligible < n_select:
        raise RuntimeError(
            f"合格图片只有 {n_eligible} 张，少于要求的 {n_select} 张"
        )

    print("total_images    =", len(images))
    print("eligible_images =", n_eligible)
    print("excluded_ids    =", len(excluded_ids))
    print("excluded_names  =", len(excluded_names))

    # ------------------------------------------------------------
    # 特征：
    # 80 类 presence + 尺度 presence + 目标数量 + 类别数量
    # + 拥挤场景 + 小目标密集 + 多类别场景。
    # ------------------------------------------------------------

    feature_names = []

    for category_id in category_ids:
        feature_names.append(
            f"cat:{category_id}:{category_names[category_id]}"
        )

    feature_names += [
        "size:has_small",
        "size:has_medium",
        "size:has_large",

        "object_count:1",
        "object_count:2_3",
        "object_count:4_7",
        "object_count:8_15",
        "object_count:16_plus",

        "category_count:1",
        "category_count:2",
        "category_count:3",
        "category_count:4_plus",

        "scene:crowd",
        "scene:small_dense",
        "scene:multi_class",
    ]

    n_categories_total = len(category_ids)
    n_features = len(feature_names)

    matrix = np.zeros(
        (n_eligible, n_features),
        dtype=np.uint8,
    )

    image_ids_array = np.asarray(
        [row["image_id"] for row in records],
        dtype=np.int64,
    )

    for row_index, row in enumerate(records):
        for category_id in row["categories"]:
            matrix[
                row_index,
                category_index[category_id],
            ] = 1

        offset = n_categories_total

        matrix[row_index, offset + 0] = int(row["has_small"])
        matrix[row_index, offset + 1] = int(row["has_medium"])
        matrix[row_index, offset + 2] = int(row["has_large"])

        n_objects = row["n_objects"]

        if n_objects == 1:
            matrix[row_index, offset + 3] = 1
        elif n_objects <= 3:
            matrix[row_index, offset + 4] = 1
        elif n_objects <= 7:
            matrix[row_index, offset + 5] = 1
        elif n_objects <= 15:
            matrix[row_index, offset + 6] = 1
        else:
            matrix[row_index, offset + 7] = 1

        n_image_categories = row["n_categories"]

        if n_image_categories == 1:
            matrix[row_index, offset + 8] = 1
        elif n_image_categories == 2:
            matrix[row_index, offset + 9] = 1
        elif n_image_categories == 3:
            matrix[row_index, offset + 10] = 1
        else:
            matrix[row_index, offset + 11] = 1

        matrix[row_index, offset + 12] = int(row["crowd_scene"])
        matrix[row_index, offset + 13] = int(row["small_dense"])
        matrix[row_index, offset + 14] = int(row["multi_class"])

    matrix_float = matrix.astype(np.float32)
    global_counts = matrix.sum(axis=0).astype(np.int64)

    # ------------------------------------------------------------
    # 目标配额：
    # 类别按全量频率比例，同时每类至少目标 200 张（若数据足够）。
    # 其他场景特征按全量比例，并给重点场景设置最低目标。
    # ------------------------------------------------------------

    targets = np.rint(
        n_select * global_counts / float(n_eligible)
    ).astype(np.int64)

    min_category_images = int(args.min_cat_images)

    for index in range(n_categories_total):
        targets[index] = min(
            int(global_counts[index]),
            max(
                int(targets[index]),
                min_category_images,
            ),
        )

    feature_to_index = {
        name: index
        for index, name in enumerate(feature_names)
    }

    scene_floors = {
        "scene:crowd": 1500,
        "scene:small_dense": 1500,
        "scene:multi_class": 2500,
    }

    for feature_name, floor in scene_floors.items():
        index = feature_to_index[feature_name]

        targets[index] = min(
            int(global_counts[index]),
            max(int(targets[index]), int(floor)),
        )

    feature_weights = np.ones(
        n_features,
        dtype=np.float32,
    )

    feature_weights[:n_categories_total] = 4.0

    feature_weights[
        n_categories_total:n_categories_total + 3
    ] = 1.5

    feature_weights[
        n_categories_total + 3:n_categories_total + 8
    ] = 1.2

    feature_weights[
        n_categories_total + 8:n_categories_total + 12
    ] = 1.2

    feature_weights[
        n_categories_total + 12:
    ] = 2.0

    # 稀有类别静态奖励。
    category_frequencies = np.maximum(
        global_counts[:n_categories_total].astype(np.float32),
        1.0,
    )

    inverse_rarity = 1.0 / np.sqrt(category_frequencies)

    rarity_score = (
        matrix_float[:, :n_categories_total]
        @ inverse_rarity
    )

    rarity_score = normalize_static(rarity_score)

    crowd_index = feature_to_index["scene:crowd"]
    small_dense_index = feature_to_index["scene:small_dense"]
    multi_class_index = feature_to_index["scene:multi_class"]

    structural_score = (
        0.40 * matrix_float[:, crowd_index]
        + 0.50 * matrix_float[:, small_dense_index]
        + 0.35 * matrix_float[:, multi_class_index]
    )

    structural_score = normalize_static(structural_score)

    rng = np.random.default_rng(int(args.seed))
    deterministic_tie = rng.random(n_eligible).astype(np.float32)

    static_score = (
        0.035 * rarity_score
        + 0.020 * structural_score
        + 0.000001 * deterministic_tie
    )

    # ------------------------------------------------------------
    # 分批贪心多标签采样。
    # 每批重新计算类别和场景缺口。
    # ------------------------------------------------------------

    selected_mask = np.zeros(n_eligible, dtype=bool)
    selected_order = []
    current_counts = np.zeros(n_features, dtype=np.int64)

    batch_size = max(1, int(args.batch_size))

    while len(selected_order) < n_select:
        remaining = n_select - len(selected_order)
        take = min(batch_size, remaining)

        deficits = np.maximum(
            targets - current_counts,
            0,
        ).astype(np.float32)

        normalized_deficits = deficits / np.maximum(
            targets.astype(np.float32),
            1.0,
        )

        dynamic_weights = (
            normalized_deficits * feature_weights
        ).astype(np.float32)

        scores = matrix_float @ dynamic_weights
        scores += static_score
        scores[selected_mask] = -np.inf

        available = int((~selected_mask).sum())

        if available < take:
            raise RuntimeError(
                f"剩余候选只有 {available} 张，但还需要 {take} 张"
            )

        candidate_indices = np.argpartition(
            scores,
            -take,
        )[-take:]

        order = np.lexsort((
            image_ids_array[candidate_indices],
            -scores[candidate_indices],
        ))

        chosen_indices = candidate_indices[order[:take]]

        selected_mask[chosen_indices] = True
        selected_order.extend(chosen_indices.tolist())

        current_counts += matrix[
            chosen_indices
        ].sum(axis=0).astype(np.int64)

        print(
            f"[SELECT] {len(selected_order)}/{n_select}",
            flush=True,
        )

    selected_order = selected_order[:n_select]
    selected_set = set(selected_order)

    if len(selected_set) != n_select:
        raise RuntimeError("选中索引存在重复")

    selected_records_ranked = [
        records[index]
        for index in selected_order
    ]

    selected_ids_ranked = [
        int(row["image_id"])
        for row in selected_records_ranked
    ]

    selected_ids_sorted = sorted(selected_ids_ranked)
    selected_id_set = set(selected_ids_sorted)

    if len(selected_id_set) != n_select:
        raise RuntimeError("最终 image_id 数量不等于 20000")

    leaked_ids = selected_id_set & excluded_ids

    leaked_names = {
        Path(row["file_name"]).name.lower()
        for row in selected_records_ranked
    } & excluded_names

    if leaked_ids or leaked_names:
        raise RuntimeError(
            "选中结果包含被排除测试图："
            f"ids={len(leaked_ids)}, names={len(leaked_names)}"
        )

    selected_feature_counts = matrix[
        np.asarray(selected_order, dtype=np.int64)
    ].sum(axis=0).astype(np.int64)

    # ------------------------------------------------------------
    # 输出 ID、文件名、排序清单和 COCO 子集标注。
    # ------------------------------------------------------------

    ids_path = out_dir / "train20k_image_ids.json"
    ranked_ids_path = out_dir / "train20k_image_ids_ranked.json"
    names_path = out_dir / "train20k_file_names.txt"
    manifest_csv_path = out_dir / "train20k_manifest.csv"
    subset_gt_path = out_dir / "instances_train2017_train20k.json"
    report_path = out_dir / "selection_report.json"

    write_json(ids_path, selected_ids_sorted)
    write_json(ranked_ids_path, selected_ids_ranked)

    with names_path.open("w", encoding="utf-8") as file:
        for row in sorted(
            selected_records_ranked,
            key=lambda item: int(item["image_id"]),
        ):
            file.write(str(row["file_name"]) + "\n")

    rank_map = {
        int(image_id): rank + 1
        for rank, image_id in enumerate(selected_ids_ranked)
    }

    with manifest_csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        fieldnames = [
            "selection_rank",
            "image_id",
            "file_name",
            "n_objects",
            "n_categories",
            "n_small",
            "n_medium",
            "n_large",
            "has_iscrowd",
            "crowd_scene",
            "small_dense",
            "multi_class",
            "category_ids",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in sorted(
            selected_records_ranked,
            key=lambda item: rank_map[int(item["image_id"])],
        ):
            writer.writerow({
                "selection_rank": rank_map[int(row["image_id"])],
                "image_id": int(row["image_id"]),
                "file_name": row["file_name"],
                "n_objects": row["n_objects"],
                "n_categories": row["n_categories"],
                "n_small": row["n_small"],
                "n_medium": row["n_medium"],
                "n_large": row["n_large"],
                "has_iscrowd": int(row["has_iscrowd"]),
                "crowd_scene": int(row["crowd_scene"]),
                "small_dense": int(row["small_dense"]),
                "multi_class": int(row["multi_class"]),
                "category_ids": ",".join(
                    str(value)
                    for value in row["categories"]
                ),
            })

    subset_images = [
        image_by_id[image_id]
        for image_id in selected_ids_sorted
    ]

    subset_annotations = [
        annotation
        for annotation in annotations
        if int(annotation.get("image_id", -1)) in selected_id_set
    ]

    subset_gt = {
        key: value
        for key, value in gt.items()
        if key not in {"images", "annotations"}
    }

    subset_gt["images"] = subset_images
    subset_gt["annotations"] = subset_annotations
    subset_gt["categories"] = categories

    write_json(
        subset_gt_path,
        subset_gt,
        compact=True,
    )

    feature_report = []

    for index, feature_name in enumerate(feature_names):
        global_count = int(global_counts[index])
        selected_count = int(selected_feature_counts[index])
        target_count = int(targets[index])

        feature_report.append({
            "feature": feature_name,
            "global_count": global_count,
            "global_rate": (
                global_count / n_eligible
                if n_eligible else 0.0
            ),
            "target_count": target_count,
            "selected_count": selected_count,
            "selected_rate": selected_count / n_select,
            "target_met": selected_count >= target_count,
        })

    category_report = feature_report[:n_categories_total]
    unmet_categories = [
        row
        for row in category_report
        if not row["target_met"]
    ]

    report = {
        "protocol": "coco_train2017_multilabel_balanced_20k_v1",
        "input_gt": str(gt_path),
        "input_gt_sha256": sha256_file(gt_path),
        "selection_seed": int(args.seed),
        "requested_images": n_select,
        "selected_images": len(selected_ids_sorted),
        "total_gt_images": len(images),
        "eligible_images": n_eligible,
        "selection_rules": {
            "source_split": "train2017 only",
            "requires_valid_non_crowd_annotation": True,
            "category_strategy": (
                "proportional image-level presence target "
                "with minimum target per category"
            ),
            "minimum_target_images_per_category": (
                min_category_images
            ),
            "object_size_thresholds": {
                "small_area_lt": SMALL_MAX,
                "medium_area_lt": MEDIUM_MAX,
                "large_area_ge": MEDIUM_MAX,
            },
            "object_count_bins": [
                "1",
                "2-3",
                "4-7",
                "8-15",
                "16+",
            ],
            "category_count_bins": [
                "1",
                "2",
                "3",
                "4+",
            ],
            "scene_minimum_targets": scene_floors,
            "selection_algorithm": (
                "deterministic batched greedy deficit balancing"
            ),
            "batch_size": batch_size,
        },
        "exclusions": {
            "exclude_gt_files": exclusion_sources,
            "excluded_image_id_count": len(excluded_ids),
            "excluded_file_name_count": len(excluded_names),
            "selected_excluded_id_count": len(leaked_ids),
            "selected_excluded_name_count": len(leaked_names),
        },
        "selected_dataset": {
            "annotation_count": len(subset_annotations),
            "category_count": len(categories),
            "first_20_sorted_ids": selected_ids_sorted[:20],
            "last_20_sorted_ids": selected_ids_sorted[-20:],
        },
        "category_target_unmet_count": len(unmet_categories),
        "category_targets_unmet": unmet_categories,
        "feature_report": feature_report,
        "outputs": {
            "image_ids_sorted": str(ids_path),
            "image_ids_ranked": str(ranked_ids_path),
            "file_names": str(names_path),
            "manifest_csv": str(manifest_csv_path),
            "subset_annotations": str(subset_gt_path),
            "selection_report": str(report_path),
        },
    }

    write_json(report_path, report)

    ids_sha256 = sha256_file(ids_path)

    with (
        out_dir / "train20k_image_ids.sha256.txt"
    ).open("w", encoding="utf-8") as file:
        file.write(ids_sha256 + "\n")

    print()
    print("================ SELECTION RESULT ================")
    print("selected_images       =", len(selected_ids_sorted))
    print("subset_annotations    =", len(subset_annotations))
    print("unmet_category_target =", len(unmet_categories))
    print("ids_sha256            =", ids_sha256)
    print("IDs                    =", ids_path)
    print("Ranked IDs             =", ranked_ids_path)
    print("Manifest               =", manifest_csv_path)
    print("Subset GT              =", subset_gt_path)
    print("Report                 =", report_path)
    print("==================================================")


if __name__ == "__main__":
    main()