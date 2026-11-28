# Checkpoints

Selector.joblib retains the original trained main-method Selector and all fitted estimator state. Non-predictive training/validation scores, private paths and diagnostic records were removed from the serialized wrapper; its file hash therefore differs from the original archival bundle. No retraining was performed. It accepts the canonical 17 features and uses StandardScaler + LogisticRegression (C=10). SHA256: 9a05050830e7c94c94a52915a254ea457da5d4bd709edb4c7184e18178fb6786.

The default configuration loads this checkpoint. Place external YOLO/CLIP weights under the ignored models/local/ directory or configure their paths. See [model assets](../docs/model_assets.md).
