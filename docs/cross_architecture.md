# Cross-architecture protocol

Compare raw and selected outputs from identical frozen upstream candidates. Each architecture requires a separately trained Selector with the same canonical 17 feature definitions; the main YOLO Selector must not be silently reused as an equivalent model.

| Registry entry | Protocol threshold |
|---|---:|
| cross_groundingdino | 0.45 |
| cross_owlvit | 0.80 |
| cross_owlv2 | 0.75 |
| cross_yoloworld | 0.65 |
| cross_detic | 0.80 |

These are experiment parameters, not performance results. The cross_* entries read only user-supplied local result files via --history or paths.history. They do not execute external detectors. Prepared canonical-17 candidates can be scored with apply-selector using a dedicated checkpoint and its reviewed digest; candidate generation must preserve that upstream's feature semantics.

Dedicated detector adapters, weights and full runtime integration are not bundled. Historical external selectors used scikit-learn 1.8.0, whereas the main model uses 1.7.2; loading across versions needs a separate compatibility check. Fresh end-to-end cross-model reproduction is not established. Manuscript and historical records differ, and exact correspondence remains unresolved. Their numerical results are withheld.
