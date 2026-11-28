# Cross-dataset protocol

Keep the main Selector and tau=0.70 frozen. Target-domain retraining, recalibration and threshold search are outside this protocol. Registry presets cover COCO, COCO-FP, COCO-O, KITTI, VOC2012 and the LVIS/COCO80 overlap; users must explicitly prepare the relevant images and annotations.

Dataset presets select the algorithm; they do not convert native category IDs. Prepare a COCO80-compatible taxonomy and consistent image-ID mapping for the packaged evaluator. KITTI/VOC native category IDs cannot be passed unchanged. Check annotation versions, filtering and split definitions before comparisons.

Official LVIS AP and COCO-style reliability use different annotation/evaluation conventions and must remain separate. The packaged COCO evaluator does not implement official LVIS evaluation. An earlier VOC preparation differs from a later corrected protocol; do not combine runs without checking those source definitions. Manuscript and historical records are not fully reconciled.

No cross-dataset numerical results or prediction statistics are included. New large-scale cross-dataset reproduction has not been established. See [reproduction commands](reproduction.md) and [compatibility notes](compatibility_notes.md).
