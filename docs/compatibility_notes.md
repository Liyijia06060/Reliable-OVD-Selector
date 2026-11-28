# Compatibility and discrepancies
| Topic | Behavior/evidence |
|---|---|
| Selector Direct versus B5 | all candidates versus pre_nms_keep; original main.txt and build scripts |
| Mapping | legacy main preserves COCO80 fallback; standard_m2 is a separate protocol |
| Agreement | proposal/open-name comparison; COCO80/open-name fallback if proposal metadata absent |
| Crops | upstream expansion/sharpen/tiny fusion versus plain-crop enrichment |
| Missingness | strict errors by default, explicit legacy fills with reports |
| UNMAPPED | pool target=null; original evaluator may use0 plus trainable=0 |
| Ordinary files | deterministic IDs replace original skipping |
| Corrupt/empty images | explicit failure versus successful zero-output completion |
| Resume | source/parameter/resource/stage hashes rather than endpoint-based skipping |
| Standard supervision | rejected stale IDs removed, candidate order preserved |
| Ablation | historical31 versus current controlled17 |
| Scores | main keeps upstream score; B5 is a separately named rescoring branch |
| Lexical errors | fail instead of silent vocabulary/negative substitutions |
| Joblib | trusted digest before loading; dimension/order/classes validated |

Manuscript and historical evaluation records do not agree in all cases. Their exact correspondence remains unresolved, including candidate-level, cross-architecture and cross-dataset evaluations. Scores are withheld, and the implementation does not claim exact or complete manuscript reproduction. Hiding results does not resolve these discrepancies.

Nine unchanged author scripts are included under legacy/reference with SHA256 provenance. Packaged L1/L2 decisions retain the original rules with private source metadata, training statistics and real prediction examples omitted. The main Selector retains all fitted parameters, with non-predictive result metadata omitted; external upstream weights and private notes are excluded. Portable maintained modules preserve computations and document deliberate changes.
