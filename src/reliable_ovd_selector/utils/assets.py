"""Validate scientific resources before expensive imports and inference."""

from pathlib import Path
from .io import sha256


def check(config, needs_images=False, needs_selector=None):
    if config.get("method") == "historical":
        return []
    paths = config.get("paths", {})
    if needs_selector is None:
        needs_selector = config.get("method", "support") in {"support", "post_align", "shuffled", "density"}
    required = ["selector"] if needs_selector else []
    if needs_images:
        required += ["images", "yolo", "clip_checkpoint", "faiss"]
    result = []
    for name in required:
        value = paths.get(name)
        p = Path(value) if value else None
        exists = p is not None and p.exists()
        result.append(
            {
                "asset": name,
                "available": exists,
                "path": str(p) if p else None,
                "preparation": {
                    "selector": "Use the bundled models/Selector.joblib or a reviewed retrained checkpoint.",
                    "images": "Set paths.images to an image or image directory.",
                    "yolo": "Use the official THU-MIG/YOLOv10 yolov10n.pt checkpoint.",
                    "clip_checkpoint": "Use OpenAI CLIP ViT-L/14@336px weights; set a local checkpoint.",
                    "faiss": "Use the bundled assets/lexicons/lexicon_ViTL14_336_openai directory.",
                }[name],
            }
        )
        if exists and p.is_file() and name not in {"images"}:
            result[-1]["sha256"] = sha256(p)
    if needs_images and paths.get("faiss") and Path(paths["faiss"]).is_dir():
        for filename in ("vocab.txt", "T.npy", "index.faiss"):
            p = Path(paths["faiss"]) / filename
            result.append(
                {"asset": "faiss/" + filename, "available": p.is_file(), "sha256": sha256(p) if p.is_file() else None}
            )
    return result


def require(config, needs_images=False, needs_selector=None):
    report = check(config, needs_images, needs_selector)
    missing = [r for r in report if not r["available"]]
    if missing:
        raise FileNotFoundError(
            "Missing assets: "
            + "; ".join(f"{r['asset']}: {r.get('preparation', 'restore original FAISS files')}" for r in missing)
        )
    return report


def validate_lexicon(directory):
    import numpy as np
    import faiss

    d = Path(directory)
    vocab = [s.strip() for s in (d / "vocab.txt").read_text(encoding="utf8").splitlines() if s.strip()]
    t = np.load(d / "T.npy", allow_pickle=False)
    idx = faiss.read_index(str(d / "index.faiss"))
    if t.ndim != 2 or t.shape != (len(vocab), idx.d) or idx.ntotal != len(vocab):
        raise ValueError("FAISS vocabulary/vector/index shape mismatch")
    if not np.all(np.isfinite(t)) or not np.allclose(np.linalg.norm(t, axis=1), 1, atol=1e-4):
        raise ValueError("Original lexical vectors must be finite and normalized")
    if len(vocab) != 2260 or idx.d != 768:
        raise ValueError("Main protocol requires original 2260 x 768 lexical assets")
    # Index order is as important as dimensions.
    try:
        stored = idx.reconstruct_n(0, idx.ntotal)
        if not np.allclose(t, stored, atol=1e-5):
            raise ValueError("Index vector order/content differs from T.npy")
    except RuntimeError as e:
        raise ValueError("Lexical index cannot verify vector order") from e
    return {
        "terms": len(vocab),
        "dimension": idx.d,
        "normalized": True,
        "index_order_verified": True,
        "sha256": {p.name: sha256(p) for p in (d / "vocab.txt", d / "T.npy", d / "index.faiss")},
    }
