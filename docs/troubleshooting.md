# Troubleshooting
Missing assets: check-assets identifies the resource and preparation source; no model substitution occurs.

Image inference imports fail: install vision dependencies in the runtime actually used. Lightweight .venv supports training/cached evaluation, not a preinstalled GPU stack.

CUDA memory: lower upstream.roi_bs, evidence.enrich_batch_size and evidence.enrich_candidates_per_chunk; record changes. upstream.faiss_use_gpu=0 supports CPU FAISS.

Missing features: raw dumps need enrichment before strict selection. Inspect feature/evidence reports. Explicit legacy mode is a different missingness policy, not an invisible repair.

Joblib rejection: verify origin/hash; supply --sha256 after review. Dimension/order/version checks still apply. Use sklearn1.7.2 for historical serialization.

Output exists: use a new directory or identical-input --resume. Source edits intentionally invalidate prior fingerprints.

Unknown evaluation IDs: candidates and GT differ in image/category space. Never combine full COCO caches with Forerunner GT.

Paper/historical mismatch: inspect compatibility_notes before changing computations. Benchmark records are withheld; no exact manuscript reproduction is claimed.
