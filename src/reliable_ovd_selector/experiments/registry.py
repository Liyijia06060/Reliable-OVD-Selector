"""Published conditions and explicitly separated historical branches."""

REGISTRY = {
    "main": {"description": "Full candidate support selection; historical fallback mapping", "method": "support"},
    "standard_m2": {
        "description": "Paper M2 mapping without COCO80 fallback",
        "method": "support",
        "protocol": "standard",
        "alignment": {"mode": "M2"},
    },
    "frozen": {"description": "Frozen upstream emitted endpoint", "method": "frozen", "candidate_pool": "endpoint"},
    "base": {"description": "Mapped full candidate pool, no extra acceptance", "method": "base"},
    "base_selective": {"description": "Base score >=0.0015", "method": "base", "base_threshold": 0.0015},
    "density_matched": {"description": "Base threshold chosen to match main prediction count", "method": "density"},
    "post_align": {"description": "Support selection and open-label NMS, then mapping", "method": "post_align"},
    "shuffled": {"description": "Candidate support scores permuted with fixed seed", "method": "shuffled"},
    "b5": {
        "description": "Historical B5 rescoring; pre_nms_keep; class-agnostic NMS",
        "method": "b5",
        "candidate_pool": "pre_nms_keep",
    },
    "rescue_l1": {
        "description": "Frozen L1 rules on unmapped B5 results",
        "method": "rescue",
        "rescue_rule": "L1.json",
        "candidate_pool": "pre_nms_keep",
    },
    "rescue_l2": {
        "description": "Frozen L2 rules on unmapped B5 results",
        "method": "rescue",
        "rescue_rule": "L2.json",
        "candidate_pool": "pre_nms_keep",
    },
}
CROSS_ARCH = {"groundingdino": 0.45, "owlvit": 0.80, "owlv2": 0.75, "yoloworld": 0.65, "detic": 0.80}
for name, tau in CROSS_ARCH.items():
    REGISTRY["cross_" + name] = {
        "description": f"Read user-supplied {name} results; dedicated selector required",
        "method": "historical",
        "upstream_name": name,
        "selector": {"threshold": tau},
    }
DATASETS = ("coco", "coco_fp", "coco_o", "kitti", "voc2012", "lvis_overlap")
for name in DATASETS:
    REGISTRY["dataset_" + name] = {
        "description": f"Frozen main selector on explicitly prepared {name} data",
        "method": "support",
        "dataset": name,
        "selector": {"threshold": 0.70},
    }
