# Method
For frozen proposal b_i with confidence o_i and proposed name l_i with open probability p_i, q_i=o_i*p_i is the upstream ranking score. The selector computes s_i=sigmoid(w^T StandardScaler(phi_i)+b). Accept iff s_i>=0.70, then sort by q_i, run category-wise NMS at IoU .60 and keep Top-100 per image.

The selector never moves boxes, replaces proposed names or multiplies q by s. Taxonomy mapping is an explicit evaluation/output operation; L1/L2 are separate rescue branches.

Historical main: all candidates → evidence → support → mapping → acceptance/category NMS/Top-100. Post-align: support → open-name NMS/Top-100 → mapping. Frozen endpoint uses topdets_keep. B5: pre_nms_keep → v15 rescoring → class-agnostic NMS.

The frozen engine preserves expansion .016, ROI sharpening, tiny-crop fusion, image lexical retrieval, global priors, prompt ensembles and 35 nuisance prototypes. All defaults are in resources/upstream_defaults.json. Raw/+Selector comparisons must share these settings.

Main preserves legacy COCO80 fallback. standard_m2 is a separate conservative mapping condition, not a silent numerical correction.
