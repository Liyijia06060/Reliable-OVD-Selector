# Deterministic train20k
Author-designed image balancing (stage A), frozen candidate/supervision generation (B) and supervised selector learning (C) are distinct.

The preserved sampler starts from COCO train2017 and retains images with valid non-crowd instances. It excludes evaluation IDs and lowercased filenames. A binary 95-column image matrix contains 80 categories, three size indicators, five object-count bins, four category-count bins and three scene indicators.

Areas: small <1024, medium 1024<=area<9216, large >=9216. Object bins: 1,2–3,4–7,8–15,16+. Category bins: 1,2,3,4+. Crowd scene means a crowd annotation or >=10 regular instances; small-dense means >=5 small instances; multi-class means >=4 categories.

Initial target_j=round(20000*global_count_j/eligible_count). Category targets have minimum 200 bounded by availability. Scene floors are 1500 crowd, 1500 small-dense, 2500 multi-class. Weights: categories4, sizes1.5, object bins1.2, category bins1.2, scenes2.

Each batch uses normalized positive deficits max(target-current,0)/max(target,1). Image score is the weighted deficit dot product plus .035*normalized rarity + .020*normalized structure + .000001*seeded tie value. Rarity sums inverse-square-root category frequencies; structure=.40*crowd+.50*small-dense+.35*multi-class. The original normalization helper is preserved. Seed20260705; batch1000. Original argpartition selects the batch, then lexsort orders descending score and image ID. Counts update between batches.

The fixed train20k image IDs are included, with sorted/ranked variants and the expected SHA256:
28dc039ad68aad8f33b457874f664b2d9148ae0cd4ad39f8c8150f97c62cda88.

select-data checks uniqueness, manifest/annotation integrity and exclusion of evaluation IDs and filenames. Some category, object-count and category-count balancing targets remain unmet because of data availability. Do not claim all targets are met; inspect locally generated selection reports when reproducing the protocol.

select-data verifies the saved selection; --regenerate with --gt, --exclude-gt and a new --output invokes the preserved algorithm. No replacement sample was drawn in this release.
