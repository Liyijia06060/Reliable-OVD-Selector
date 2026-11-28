# Selector training and inference

## Training

The CLI defaults to the packaged train20k IDs; --allow-custom-development explicitly establishes a different protocol. --exclude-gt rejects evaluation-image leakage. Retain mapped, trainable binary candidates, split unique image IDs 70/15/15 with seed 20260705, and preserve deterministic successive-seed retries if a partition lacks both classes.

Search C=[0.03,0.1,0.3,1,3,10] using StandardScaler and LogisticRegression(solver=liblinear,class_weight=balanced,max_iter=2000). Select by validation AUROC, then AUPR, lower Brier and lower ECE. Refit on train+validation and evaluate the untouched internal test. No detector or CLIP training occurs. Save split IDs, validation/refitted bundles, ordered features, search metrics, prediction diagnostics, dependencies and model hash.

The author checkpoint has C=10. Its fitted parameters are retained; training/validation result metadata is omitted from the public model artifact. Full retraining was not performed during release preparation. The full original training pool was not found ready for reuse; it can be rebuilt from the fixed images and authorized frozen resources. Main tau=0.70 is distinct from the diagnostic best-F1 threshold.

## Inference

predict/infer/dump-candidates remove GT and cached candidates. Numeric stems preserve COCO IDs; ordinary names get deterministic hash IDs within exact JSON integer range. Collisions and unreadable images fail. The author-model test loads the bundled models/Selector.joblib by default; RELIABLE_OVD_SELECTOR_MODEL can explicitly select another local copy.

The loader checks trusted bytes before deserialization, then exact ordered schema, declared version, input dimension and classes[0,1]. Strict evidence mode rejects missing/nonfinite values. Legacy imputation is explicit and reported. Accept support>=0.70; keep original score; category NMS .60; Top100.

Outputs retain rejected scored candidates, final predictions, counts and feature reports. GT is only used afterward for optional evaluation. See [features](support_features.md), [supervision](support_supervision.md) and [commands](reproduction.md).
