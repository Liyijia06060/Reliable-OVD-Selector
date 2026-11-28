# Evidence schema src4-17d-v1
Training and inference share matrix(), float32 inputs and exact order. Let z=(normalized image · text)/T, T=.02. Upstream logits include its lexical-pool/global-prior adjustments; enrichment uses plain crops and the complete lexicon.

| # | Field | Computation | Family |
|---:|---|---|---|
|1|objectness|YOLO proposal confidence|region|
|2|clip_p1|softmax open top-1 over upstream image vocabulary|visual-semantic|
|3|open_top1_logit|max upstream z|visual-semantic|
|4|margin_open_logit|top z minus strongest competitor after masking text similarity>=.76 to top text|distinctiveness|
|5|coco80_pmax|max reference softmax|reference|
|6|margin80|top minus second reference z|reference|
|7|gate_score80|original fused reference gate, below|reference|
|8|neg_margin_logit|open top z minus max over 35 nuisance prototypes|negative|
|9|area_ratio|max(w,1)*max(h,1)/(imageW*imageH)|region|
|10|small_mask|main size-aware area<32²|region|
|11|yolo_clip_agree|proposal-name/open-name alias agreement, reference-name fallback|reference|
|12|crop_consistency|clamped cosine plain crop versus 8%-padded crop|stability|
|13|jitter_consistency|.5*clamped mean cosine+.5*unchanged top-1 fraction over four5% shifts|stability|
|14|open_topk_entropy|-sum p log p over renormalized enrichment top10|lexical|
|15|open_top1_vs_topk_mean_gap|enrichment top1 z minus mean ranks2–10|lexical|
|16|open_top1_vs_coco_logit_gap|enrichment open top z minus max reference z|distinctiveness/reference|
|17|score_base|q=o*p; existing score_base/base_score/score preserved|upstream|

Main gate uses exp(.5 log p80+.5 log o), epsilon1e-6; small boxes use harmonic mean 2/(1/p80+1/o). YOLO/reference class alignment multiplies by1±alpha, alpha=.1, multiplier clamped[0,1.5]. This is gate evidence, not support probability.

Six fields are enriched with frozen CLIP: entropy, two logit gaps, crop/jitter consistency and name agreement. They do not overwrite upstream logits with plain-crop logits. Original exports omit proposal names/IDs, so name agreement commonly uses COCO80/open-name fallback. This qualification matters when interpreting manuscript reference agreement.

Strict mode rejects missing/nonfinite evidence. Existing fields may be deterministically derived. Legacy mode fills absent crop/jitter with1, other absent/nonfinite values with0, warning and recording counts/ratios. evidence_report records computed features; feature_report records imputation. Declared feature-version mismatch fails. Unversioned historical inputs require inspection of their producing manifests.

GT IoUs, correct categories and support targets never enter the 17-field matrix.
