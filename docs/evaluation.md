# Metrics
pycocotools bbox AP uses IoU .50:.95,maxDets[1,10,100]. JSON AP/AP50/AP75/APs/APm/APl are fractions; multiply100 for manuscript points. Empty predictions work; image/category IDs must match evaluation annotations.

Naming analysis sorts by original score: unused same-category GT IoU>=.5 →TP; same-category already matched→DUP; other-category overlap→MC; no overlap→HAL. Crowd GT is excluded here. DUP is a detection error but not unsupported naming.

For N outputs/M images: UNR=(MC+HAL)/N,HOR=HAL/N,FPPI=HAL/M,density=N/M,Precision-TP=TP/N. FPPI specifically means background hallucinations in this paper, not all conventional false positives. Empty ratios return0 with explicit counts.

Candidate metrics before NMS exclude unmapped/nontrainable rows: AUROC, average precision/AUPR, Brier and15 equal-width-bin ECE. Undefined single-class measures return null. evaluate --candidate-level also exports risk–coverage. The original evaluator is retained for compatibility comparisons.

## Risk–coverage
Coverage is the accepted fraction of trainable mapped candidates; risk is the accepted negative fraction. Zero acceptance has undefined risk(null). Final detections/image is not candidate coverage.

curve() sorts descending, advances whole score ties and trapezoid-integrates with explicit origin(0,0). JSON records this convention. Historical rank-by-rank/tie or origin conventions can differ.

sweep saves per-threshold predictions, supervised coverage/risk and optional full metrics. Unlabeled input has null supervised measures and separate all-candidate acceptance coverage. Evaluation sweeps are diagnostic and cannot retune frozen target-domain thresholds.

Balanced logistic outputs require calibration assessment. Manuscript and historical candidate-metric records are not interchangeable; exact correspondence remains unresolved. No numerical benchmark results are distributed.
