# Repository rules
Original research assets outside this repository are read-only. All generated outputs and caches belong under outputs/.
Preserve feature order, numeric scales, upstream scores and candidate sources. Keep GT out of prediction.
Document scientific deviations; never silently substitute a lexicon, checkpoint, mapping or detector. Do not publish benchmark scores, private run records, prediction examples or result metadata embedded in models/rules. Preserve fitted model state and decision parameters.
Run pytest, ruff and package checks after algorithm changes. The author has authorized the exact bundled Selector and lexical bundle for publication; preserve the original lexical hashes and the documented release-model hash; a metadata-only model export must preserve all fitted estimator state. Keep other weights, private paths and unapproved licenses out of Git.
