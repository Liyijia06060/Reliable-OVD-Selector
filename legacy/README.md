# Reference implementations

reference/ contains nine unchanged author Python sources: frozen inference, taxonomy alignment, evaluation, rescoring, B5 prediction construction, L1/L2 application, Support Pool, Selector training and deterministic20k sampling. They are retained for numerical comparison and source provenance, not as the public entry points. Use the packaged CLI.

sha256.json records hashes of the original research assets and identifies which exact references are distributed. The reference Python files were checked for private absolute paths. Their bytes are preserved in Git; they are not reformatted with the maintained package.

models/Selector.joblib retains the original fitted Selector with non-predictive result metadata omitted; sha256.json distinguishes the original archival hash from the release hash. Private command notes, raw rule metadata and historical ablation notes remain in the author's external archive. Packaged L1/L2 rule files retain decision content while private source paths, training statistics and real prediction examples are omitted.

Original-to-module correspondence is documented in [architecture.md](../docs/architecture.md). No independent third-party license is assigned to these author sources; overall project licensing remains pending in [LICENSE_STATUS.md](../LICENSE_STATUS.md).
