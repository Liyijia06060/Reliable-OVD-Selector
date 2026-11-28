# Reproduction commands

Run from the repository root after installing the package. Replace dataset paths with actual files; all output directories must be new. Configuration inheritance resolves each relative path against the YAML file that declares it.

## Image prediction

Copy configs/paths.example.yaml to configs/paths.local.yaml and fill in YOLO/CLIP weights and image paths. The original Selector and lexical bundle are already included and selected by default. With paths.images set to an image or directory:

~~~powershell
python -m reliable_ovd_selector.cli check-assets --config configs/paths.local.yaml
python -m reliable_ovd_selector.cli predict --config configs/paths.local.yaml --device cuda:0 --output outputs/prediction --visualize
python -m reliable_ovd_selector.cli dump-candidates --config configs/paths.local.yaml --device cuda:0 --output outputs/candidates
~~~

predict/infer/dump-candidates remove GT inputs. Ordinary names receive stable IDs. Missing resources fail; no alternate checkpoint or vocabulary is silently substituted.

## Development data and training

Prepare configs/development.local.yaml:

~~~yaml
extends:
  - paths.local.yaml
  - datasets/train20k.yaml
paths:
  images: ../assets/local/coco/train2017
  gt: ../assets/local/annotations/instances_train2017_train20k.json
~~~

paths.image_ids filters the existing image directory to the packaged fixed20k set and checks completeness. Use the author's saved selection artifacts and subset annotations; select-data verifies them. If they are unavailable, the preserved sampler can regenerate them from official train2017 annotations and excluded val2017 annotations into a new directory; compare the ID SHA256 before using that result.

~~~powershell
python -m reliable_ovd_selector.cli select-data --input assets/local/train20k_selection --exclude-gt assets/local/annotations/instances_val2017.json
python -m reliable_ovd_selector.cli dump-candidates --config configs/development.local.yaml --device cuda:0 --output outputs/development_candidates
python -m reliable_ovd_selector.cli build-support --config configs/development.local.yaml --device cuda:0 --input outputs/development_candidates/candidates_full.jsonl --set recompute_evidence=true --output outputs/development_support
python -m reliable_ovd_selector.cli train-selector --input outputs/development_support/support_labeled.jsonl --exclude-gt assets/local/annotations/instances_val2017.json --output outputs/selector_v1
~~~

The original checkpoint is unchanged. The new bundle's SHA256 is in outputs/selector_v1/metrics.json. To use it:

~~~powershell
$modelHash = (Get-FileHash outputs/selector_v1/selector.joblib -Algorithm SHA256).Hash.ToLowerInvariant()
python -m reliable_ovd_selector.cli apply-selector --config configs/paths.local.yaml --input outputs/development_support/support_labeled.jsonl --selector outputs/selector_v1/selector.joblib --sha256 $modelHash --output outputs/development_selected
~~~

That last command checks the newly trained model on development candidates; it is not an unbiased evaluation. Use separate evaluation data below. For the authorized original checkpoint, omit --selector/--sha256 when paths.local.yaml already points to it.

## Evaluation and comparisons

Prepare configs/evaluation.local.yaml:

~~~yaml
extends: paths.local.yaml
paths:
  images: ../assets/local/coco/val2017
  image_ids: null
  gt: ../assets/local/annotations/instances_val2017.json
  candidates: null
~~~

Run main and base on the same frozen candidate cache. main/evidence.jsonl contains the full enriched candidates; using it avoids regenerating different proposals.

~~~powershell
python -m reliable_ovd_selector.cli run main --config configs/evaluation.local.yaml --device cuda:0 --output outputs/main
python -m reliable_ovd_selector.cli run base --config configs/evaluation.local.yaml --input outputs/main/evidence.jsonl --output outputs/base
python -m reliable_ovd_selector.cli compare --compare outputs/main/metrics.json outputs/base/metrics.json
python -m reliable_ovd_selector.cli evaluate --input outputs/main/predictions.json --gt assets/local/annotations/instances_val2017.json --output outputs/evaluation
~~~

The evaluation GT is loaded after prediction. For candidate metrics and risk–coverage, attach evaluation labels only in a separate diagnostic pool, score it, then evaluate:

~~~powershell
python -m reliable_ovd_selector.cli build-support --config configs/evaluation.local.yaml --input outputs/main/evidence.jsonl --output outputs/evaluation_support
python -m reliable_ovd_selector.cli apply-selector --config configs/evaluation.local.yaml --input outputs/evaluation_support/support_labeled.jsonl --output outputs/evaluation_scored
python -m reliable_ovd_selector.cli evaluate --candidate-level --input outputs/evaluation_scored/support_scores.jsonl --output outputs/candidate_metrics
python -m reliable_ovd_selector.cli sweep --config configs/evaluation.local.yaml --input outputs/evaluation_support/support_labeled.jsonl --output outputs/sweep
python -m reliable_ovd_selector.cli results --history outputs/main/metrics.json
~~~

Do not use evaluation sweeps to tune the fixed model. ablate uses development data and canonical17 feature subsets; it does not reproduce historical31 ablations.

## Run lifecycle and validation

Runs store resolved config, model/lexical/input/source hashes, dependency versions, stage outputs, metrics and logs. --resume checks fingerprints and completed-file hashes. Interrupted stages are recomputed. Successful zero-detection images have explicit completion records. These generated files do not belong in Git.

~~~powershell
python -m pip install -e ".[dev,eval]"
python -m pytest -q
python -m ruff check src tests
python -m build
~~~

The author-model integration test uses the bundled models/Selector.joblib by default. RELIABLE_OVD_SELECTOR_MODEL optionally overrides that path. The included unchanged legacy reference scripts support lightweight numerical comparisons without private research directories. GPU comparison scripts under scripts/ require the full vision resources and are optional; their outputs should remain in ignored local run directories.
