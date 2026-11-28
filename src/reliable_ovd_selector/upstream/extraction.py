"""Frozen image inference with stable ordinary-image identities and no GT input."""

from pathlib import Path
import json
from types import SimpleNamespace
from time import perf_counter
from ..config import DEFAULT
from ..candidates.schema import image_id
from ..utils.io import read_rows, write_json
from ..utils.assets import validate_lexicon


def image_paths(source, selected_ids=None):
    p = Path(source)
    paths = (
        [p]
        if p.is_file()
        else sorted(x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    )
    if selected_ids is not None:
        wanted = set(int(i) for i in selected_ids)
        paths = [p for p in paths if image_id(p) in wanted]
        missing = wanted - {image_id(p) for p in paths}
        if missing:
            raise ValueError(f"Selected image IDs not found: {len(missing)}")
    if not paths:
        raise ValueError(f"No supported images in {source}")
    ids = [image_id(p) for p in paths]
    if len(ids) != len(set(ids)) or len({p.name for p in paths}) != len(paths):
        raise ValueError("Image identities collide; supply unique image filenames")
    return paths


def validate_images(paths):
    from PIL import Image

    for path in paths:
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception as exc:
            raise ValueError(f"Unreadable image: {path}") from exc


def extract(config, output):
    from .engine import run

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    lexicon = validate_lexicon(config["paths"]["faiss"])
    ids_path = config["paths"].get("image_ids")
    selected_ids = json.loads(Path(ids_path).read_text()) if ids_path else None
    paths = image_paths(config["paths"]["images"], selected_ids)
    validate_images(paths)
    args = dict(DEFAULT["upstream"])
    args.update(config["upstream"])
    args.update(
        images=config["paths"]["images"],
        image_paths=[str(p) for p in paths],
        image_ids={p.name: image_id(p) for p in paths},
        out=str(out),
        device=config["device"],
        yolo=config["paths"]["yolo"],
        clip_ckpt=config["paths"]["clip_checkpoint"],
        faiss_dir=config["paths"]["faiss"],
        coco_ann="",
        resume=0,
        candidate_dump=1,
        open_pred_json=str(out / "open_words.json"),
        eff_json=str(out / "efficiency.json"),
        support_pool_json=str(out / "unused_legacy_pool.jsonl"),
        candidate_jsonl=str(out / "candidates_full.jsonl"),
        candidate_meta_json=str(out / "candidate_dump_meta.json"),
    )
    start = perf_counter()
    run(SimpleNamespace(**args))
    rows = read_rows(out / "candidates_full.jsonl")
    counts = {}
    for r in rows:
        counts[r["image_id"]] = counts.get(r["image_id"], 0) + 1
    # Successful empty images have explicit completion records, unlike historical resume.
    write_json(
        out / "images_completed.json",
        [
            {"image_id": image_id(p), "file_name": p.name, "candidates": counts.get(image_id(p), 0), "completed": True}
            for p in paths
        ],
    )
    write_json(
        out / "extraction_manifest.json",
        {"lexicon": lexicon, "images": len(paths), "seconds": perf_counter() - start, "gt_used": False},
    )
    return rows
