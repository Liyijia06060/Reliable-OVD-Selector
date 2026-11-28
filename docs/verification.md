# Local checks and reproduction scope

The repository provides implementation checks, not a public record of unpublished experiments. Benchmark scores, internal verification logs and prediction statistics are not distributed.

After installing .[dev,eval], run:

~~~powershell
python -m pytest -q
python -m ruff check src tests
python -m build
python -m reliable_ovd_selector.cli doctor
python -m reliable_ovd_selector.cli check-assets --config configs/paths.example.yaml
~~~

Tests cover feature order, support labels, model loading, threshold boundaries, original-score ranking, NMS/Top-100, GT-free interfaces, B5/rescue compatibility, deterministic IDs and CLI/configuration behavior. Metric fixtures are synthetic examples, not manuscript scores. The model test uses the bundled trained Selector. Optional GPU comparisons are provided by the existing [scripts](../scripts) and require external YOLO/CLIP resources.

The public Selector retains its fitted estimator state and feature order; unrelated serialized experiment metadata is omitted. L1/L2 retain decision parameters while training statistics and real prediction examples are omitted. Full training and evaluation records remain private.

Full-COCO regeneration, full development-pool retraining, external-detector reproduction, Linux and multi-GPU validation are not claimed. Numerical or protocol correspondence between the manuscript and historical runs remains unresolved in places; see [compatibility notes](compatibility_notes.md). Run local checks with the documented dependency versions and distinguish interface checks from full scientific reproduction.
