# Reliable-OVD-Selector

**Learning to Select: Reliability-Aware Filtering for Open-Vocabulary Object Detection**

[中文](README_zh-CN.md) · [Method](docs/method.md) · [Resources](docs/model_assets.md) · [Reproduction](docs/reproduction.md)

Reliable-OVD-Selector performs candidate-level reliability-aware selective prediction on a frozen open-vocabulary detector. A supervised, lightweight Support Selector estimates whether a proposed box–name pair has sufficient visual support. It changes acceptance, while the detector's original score continues to control ranking.

**Included resources:** the trained Selector and complete 2,260-term FAISS lexical bundle are included. All fitted model parameters and lexical files are preserved; unpublished result metadata is omitted from the Selector artifact. The main method requires neither Selector retraining nor lexicon rebuilding. Image inference also requires YOLOv10n and CLIP ViT-L/14@336px weights; see [resource requirements](docs/model_assets.md). Project licensing is awaiting author confirmation.

## Method

~~~mermaid
flowchart LR
 I[Image] --> U[Frozen YOLO + CLIP + FAISS]
 U --> C[Full candidate pool]
 C --> E[17-dimensional evidence]
 E --> S[StandardScaler + LogisticRegression]
 S --> A[Accept support score >= 0.70]
 A --> N[Original score / category NMS / Top-100]
 G[Development GT] -. supervision only .-> T[Selector training]
 E -. development candidates .-> T
 T -. learned parameters .-> S
~~~

The method combines candidate support supervision, 17 shared evidence fields and selective output evaluation. The selector does not move boxes, rewrite proposed names or train YOLO/CLIP. The complete method is supervised, not training-free.

The main operating point is support score ≥ 0.70. Ranking remains objectness × open-vocabulary probability, followed by category-wise NMS at IoU 0.60 and at most 100 predictions per image. Support scores are not assumed to be calibrated correctness probabilities.

Historical main behavior uses the full candidate pool and COCO80 fallback mapping. B5 instead uses pre_nms_keep, rescoring and class-agnostic NMS. Conservative M2 mapping and L1/L2 rescue are separate conditions. [Compatibility notes](docs/compatibility_notes.md) document these distinctions.

## Installation

Python 3.10+; the tested platform is Windows with Python 3.12. From the repository root:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[eval]"
python -m reliable_ovd_selector.cli --help
python -m reliable_ovd_selector.cli doctor
python -m reliable_ovd_selector.cli run main --dry-run
~~~

For image inference, install a matching PyTorch/torchvision pair using the [official installer](https://pytorch.org/get-started/locally/), then:

~~~powershell
python -m pip install -e ".[vision]"
~~~

On Linux use source .venv/bin/activate. Linux and multi-GPU execution have not been validated. requirements.txt installs the base package; requirements-dev.txt installs test/evaluation tools. Neither downloads models.

## Prepare data and models

Copy configs/paths.example.yaml to configs/paths.local.yaml and set the YOLOv10n, CLIP ViT-L-14-336 and image paths. Defaults already select models/Selector.joblib and assets/lexicons/lexicon_ViTL14_336_openai/. Paths inside YAML resolve against its directory; CLI paths resolve against the current directory. Use [COCO images and annotations](https://cocodataset.org/#download) for the documented development/evaluation protocol.

~~~powershell
Copy-Item configs/paths.example.yaml configs/paths.local.yaml
# Edit configs/paths.local.yaml to match the prepared resources.
python -m reliable_ovd_selector.cli check-assets --config configs/paths.local.yaml
~~~

The exact filenames, measured hashes, checkpoint trust requirements and available preparation routes are in [model_assets.md](docs/model_assets.md). The released Selector and three original lexical files are tracked in Git. Upstream YOLO/CLIP weights, datasets and caches remain external.

## Single-image inference and candidate extraction

Set paths.images to an actual image or directory:

~~~powershell
python -m reliable_ovd_selector.cli predict --config configs/paths.local.yaml --device cuda:0 --output outputs/prediction --visualize
python -m reliable_ovd_selector.cli dump-candidates --config configs/paths.local.yaml --device cuda:0 --output outputs/candidates
~~~

Both commands are GT-free and support ordinary filenames. predict produces scored candidates, final predictions, feature reports and optional visualizations. dump-candidates exports the full frozen pool. Use a new output directory for each run; --resume requires matching parameters, inputs and package source.

## Selector and training

SUPPORTED candidates are positive; SEMANTIC_MISMATCH and BACKGROUND are negative; UNMAPPED candidates are excluded from binary training. GT-derived IoUs and labels never enter the 17-feature matrix. The exact order and formulas are in [support_features.md](docs/support_features.md).

Development uses the author's deterministic, multilabel-balanced 20,000-image selection protocol on COCO train2017, with evaluation IDs and filenames excluded. The fixed IDs and sampler are included. Availability limits mean some balancing targets are unmet; do not claim exact target matching. This rule is author-designed, not learned by the selector.

Training splits by image into 70% training, 15% validation and 15% internal test. StandardScaler and balanced LogisticRegression use validation selection over C=[0.03,0.1,0.3,1,3,10], followed by train+validation refitting and an untouched internal test. [Data protocol](docs/data_selection_protocol.md) · [Training and inference](docs/selector.md).

The [reproduction guide](docs/reproduction.md) gives complete commands for visual evidence, Support Pool construction, retraining and loading a new model. The original trusted model is never overwritten.

## Evaluation and experiments

~~~powershell
python -m reliable_ovd_selector.cli list
python -m reliable_ovd_selector.cli show main
python -m reliable_ovd_selector.cli run main --config configs/evaluation.local.yaml --output outputs/main
python -m reliable_ovd_selector.cli results --history outputs/main/metrics.json
~~~

Prepare evaluation.local.yaml as described in the reproduction guide. Candidate caches and annotations must cover the same image/category space. Evaluation reports COCO AP, naming reliability, candidate discrimination/calibration and risk–coverage.

The registry includes main comparisons, B5, rescue and readers for user-supplied cross-architecture results. Dataset entries require explicitly prepared taxonomies; they do not convert native datasets. Dedicated external detector runtimes and official LVIS evaluation are not bundled. The ablate command trains six cumulative canonical-17D subsets; the historical ablation used 31 features and is identified separately. [Experiments](docs/experiments.md) · [Metrics](docs/evaluation.md) · [Cross-architecture protocol](docs/cross_architecture.md) · [Cross-dataset protocol](docs/cross_dataset.md).

## Publication status

The manuscript has not been formally published. Specific paper results, historical scores, ablation tables, prediction statistics and internal validation records are withheld. Evaluation commands compute metrics for your own runs; no benchmark score is preloaded.

This implementation is not a claim of complete manuscript reproduction. Known protocol differences remain documented in [compatibility notes](docs/compatibility_notes.md); [checks and scope](docs/verification.md) explain how to validate a local installation.

## Limitations

Proposal quality, incomplete annotations, background texture, semantic neighbors, small objects and occlusion remain limiting factors. Historical fallback supervision, crop differences and manuscript/run discrepancies affect exact reproduction. Support requires calibration assessment before probability interpretation. Full-COCO regeneration, full retraining, external-detector reruns, Linux and multi-GPU validation are not claimed.

## Citation and license

The supplied manuscript title is **Learning to Select: Reliability-Aware Filtering for Open-Vocabulary Object Detection**. Confirmed author/publication metadata and a public manuscript identifier are not available for this release; no DOI, venue or publication status is asserted.

The author has approved inclusion of the original Selector and lexical bundle. The project license remains to be selected; see [LICENSE_STATUS.md](LICENSE_STATUS.md). YOLOv10/Ultralytics, CLIP/OpenCLIP, FAISS, scikit-learn, COCO and other dependencies retain their respective licenses and terms.
