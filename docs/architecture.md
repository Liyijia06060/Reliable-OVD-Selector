# Architecture
CLI → configuration → resource checks → pipeline stages. Vision imports are lazy, allowing CPU training, cached evaluation and dry-run without CUDA.

| Module | Responsibility | GT access |
|---|---|---|
| upstream | frozen proposals, CLIP crops, retrieval and gates | none in public extraction |
| candidates | IDs, XYWH schema, original scores, B5 | none |
| support/features,evidence | shared schema and visual evidence | none |
| support/labeling,pool | support supervision | development only |
| selector | trusted loading, training, selection, NMS | training labels only |
| alignment | fixed taxonomy and rescue rules | vocabulary only |
| evaluation | detection, naming, binary and RC metrics | evaluation only |
| experiments | registry and explicitly supplied local results | none |

predict removes annotations and cached candidates before execution. The engine constructs image identities from filenames. GT is loaded for evaluation only after prediction.

Runs store resolved config, hashes, candidates, evidence, scores, predictions and metrics. Resume validates parameter/resource/source fingerprint and stage output hashes; an interrupted stage is recomputed. Empty successful images are recorded. Internal historical DDP code remains, but the public workflow is validated on one GPU. All runtime caches are under outputs/runtime.

Completed runs also retain console output in run.log; failed runs preserve an exception traceback. Runs created before local Git initialization have null git_commit and retain their package source hash; commit metadata is not retroactively invented.

## Source correspondence
| Original | Package |
|---|---|
| inference.py | upstream runtime/detector/clip_encoder/lexical_retrieval/frozen_gating/engine/extraction |
| align.py | alignment/coco,api |
| 1_rescore.py | candidates/rescore |
| 2_build_pred.py | candidates/build_predictions |
| 3_L_apply.py | alignment/rescue and L1/L2 resources |
| 4_support_pool.py | support features/geometry/evidence/labeling/pool |
| 5_train_selector.py | selector training_legacy/training/model |
| eval.py | evaluation legacy and focused metrics |
| select_train2017_20k.py | support data_selection/selection_validation |

Numerical helpers were extracted from original definitions. Portability changes isolate paths, cache/output, resource checks and GT-free prediction. Formatting and unused-local removal do not alter arithmetic.

Real frozen comparison checks ordered candidate fields (excluding filesystem image_path) and endpoint predictions. CPU comparisons cover support labels, rescore, B5 and rescue. Nine unchanged reference scripts and their SHA256 digests are included under legacy/reference; the main Selector is distributed under models/, while private command notes, external upstream weights and raw rule metadata remain outside the repository.
