"""Fixed taxonomy mapping has no access to annotation boxes."""

from types import SimpleNamespace
import json
from ..config import RESOURCE
from ..support.labeling import resolve_candidate_category
from ..support.features import normalize_name, alias_set


def align(rows, config):
    taxonomy = json.loads((RESOURCE / "coco80.json").read_text())["categories"]
    names = {int(c["id"]): c["name"] for c in taxonomy}
    mode = config["alignment"]["mode"]
    if mode == "legacy_fallback":
        byname = {}
        for cid, name in names.items():
            for alias in alias_set(name):
                byname[alias] = cid
            byname[normalize_name(name)] = cid
        result = []
        for row in rows:
            r = dict(row)
            cid, method = resolve_candidate_category(r, byname, 1)
            r.update(
                mapped_category_id=cid,
                aligned_category_id=cid,
                align_mapped=int(cid is not None),
                mapped_category_name=names.get(cid),
                align_method=method,
            )
            if cid is not None:
                r["category_id"] = cid
            result.append(r)
        return result
    from .coco import normalize_label, build_alias_map, ClipTextMapper, map_label_to_coco

    if mode not in {"M0", "M1", "M2", "M3"}:
        raise ValueError("Invalid mapping mode")
    args = SimpleNamespace(
        map_mode=mode,
        clip_text_thr=config["alignment"]["clip_text_thr"],
        clip_margin_thr=config["alignment"]["clip_margin_thr"],
    )
    norm = {normalize_label(v): v for v in names.values()}
    alias = build_alias_map(list(names.values()))
    name_to_id = {v: k for k, v in names.items()}
    mapper = None
    if mode in {"M2", "M3"}:
        mapper = ClipTextMapper(
            list(names.values()), config["device"], "ViT-L-14-336", config["paths"]["clip_checkpoint"]
        )
    result = []
    for row in rows:
        r = dict(row)
        info = map_label_to_coco(r.get("open_label", r.get("label", "")), norm, alias, mapper, name_to_id, args)
        cid = info.get("category_id")
        r.update(
            mapped_category_id=cid,
            aligned_category_id=cid,
            align_mapped=int(info["mapped"]),
            mapped_category_name=info.get("category_name"),
            align_method=info["method"],
        )
        if cid is not None:
            r["category_id"] = cid
        else:
            r.pop("category_id", None)
        result.append(r)
    return result
