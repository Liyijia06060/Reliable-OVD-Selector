# Experiment registry
list enumerates22 entries; show resolves config; run NAME --dry-run avoids vision loading. YAML files under configs/experiments expose the main runnable comparisons; cross-architecture and dataset presets are available by registry name.
| Name | Source/operation |
|---|---|
| main | all; support>=.70; fallback; category NMS |
| standard_m2 | all; conservative M2, separate protocol |
| frozen | topdets_keep endpoint |
| base | mapped full pool, original score |
| base_selective | original score>=.0015 |
| density_matched | base threshold matches main final count |
| post_align | support/open-name NMS/Top100 then mapping |
| shuffled | fixed-seed support permutation |
| b5 | pre_nms_keep/rescore/class-agnostic NMS |
| rescue_l1,rescue_l2 | B5 plus explicit rules |
| five cross_* | user-supplied result readers, dedicated selectors |
| six dataset_* | frozen main selector, separate data configuration |

Raw/+Selector must share identical candidates/upstream. Dataset names do not convert annotations. Non-COCO sources need explicitly mapped GT, and official LVIS AP remains separate.

ablate trains six cumulative canonical17 subsets; the historical31 feature-group definition is retained separately as protocol metadata, without scores. sweep defaults .20,.30,.40,.50,.60,.70,.80; --thresholds sets another diagnostic grid. Never tune frozen target-domain thresholds using evaluation results.
