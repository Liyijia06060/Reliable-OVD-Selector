# Supervision
At IoU .5, mapped same-category overlap is SUPPORTED (1); without it, any-category overlap is SEMANTIC_MISMATCH (0), otherwise BACKGROUND (0). Crowd annotations are excluded. Unmapped overlap/no-overlap produces UNMAPPED_OVERLAP/UNMAPPED_BACKGROUND with trainable=0,target=null.

Legacy resolves existing category IDs, label aliases, then COCO80 fallback. Standard supervision consumes explicit taxonomy alignment, removes stale IDs on rejected mappings and preserves candidate order.

The original evaluator sometimes writes target0 for unmapped records; binary metrics also check trainability/state. Visual evidence remains GT-free. build-support checks features and can recompute them with --set recompute_evidence=true before using development GT. Standard and legacy supervision are different protocols, requiring explicit reporting.
