# Where did the models look?

ResNet’s positive Grad-CAM signal was most concentrated around the bones used to measure the angle. Both DINO attention maps gave those regions more weight than their size alone would suggest, while the frozen DINO regression head showed weaker overlap. These maps cannot establish that a model measured the endplate angles.

## Overlap across all test images

The combined L1 and S1 bone regions covered **3.8% (3.5% to 4.0%)** of the image on average after dilation by 5 mm. A uniform map would put this same share of its mass there. The last column subtracts each image’s area share from its saliency share before averaging.

| Model | Map | Mean mass inside (CI) | Mean excess over area (CI, percentage points) |
|---|---|---:|---:|
| ResNet-18 | Grad-CAM | 24.1% (20.9% to 27.1%) | 20.3 (17.2 to 23.1) |
| Frozen DINOv2 | Grad-CAM | 2.9% (2.3% to 3.6%) | -0.9 (-1.4 to -0.2) |
| Frozen DINOv2 | Attention | 5.6% (5.3% to 6.0%) | 1.8 (1.5 to 2.2) |
| Fine-tuned DINOv2 | Grad-CAM | 8.3% (6.5% to 10.1%) | 4.5 (2.8 to 6.2) |
| Fine-tuned DINOv2 | Attention | 5.8% (5.5% to 6.2%) | 2.1 (1.7 to 2.4) |

Intervals are 95% percentile intervals from 2000 bootstrap draws of 23 patient groups, using seed 42. Each draw keeps images from the same group together. The training-mean baseline ignores the image and has no spatial map.

## Reading the maps

Grad-CAM highlights features that locally support a larger predicted angle. We averaged spatial gradients of the degree output to weight channels at ResNet’s layer4 or the first convolution of each DINO regression head, then kept positive contributions. Negative contributions are invisible here. The coarse feature grids blur precise boundaries.

DINO attention shows how strongly the last classification token attended to patches, averaged across heads using eager attention. Both regressors use patch tokens and discard the classification token. Frozen DINO uses the eighth-from-last block, so its final attention comes from beyond the features used for prediction. Attention alone cannot explain the predicted angle.

We averaged each method’s maps across 5 frozen folds in full precision, then interpolated to the preprocessed image frame. Scores divide the mass inside the outlined region by total map mass before display scaling. The original slice and bone identification rules were reused. Dilation used native image spacing and nearest-neighbour mapping into the centred field. Masks were used only for scoring and outlines. A central location or surrounding anatomy could also explain overlap.

## Private slide panels

Cases are ranked separately by saved absolute error, using the bottom, central and top 4 ranks. For an odd cohort the central window takes the extra lower rank. Matching aliases identify shared cases across models. Colours are scaled to each map’s peak. Links require local MRI figures.

| Model | Error band | Cases in display order |
|---|---|---|
| ResNet-18 | [lowest](final/figures/mri/T13_resnet18_lowest.png) | P104, P038, P120, P162 |
| ResNet-18 | [median](final/figures/mri/T13_resnet18_median.png) | P121, P151, P135, P103 |
| ResNet-18 | [highest](final/figures/mri/T13_resnet18_highest.png) | P089, P083, P124, P157 |
| Frozen DINOv2 | [lowest](final/figures/mri/T13_dino_frozen_lowest.png) | P038, P099, P081, P162 |
| Frozen DINOv2 | [median](final/figures/mri/T13_dino_frozen_median.png) | P161, P151, P030, P069 |
| Frozen DINOv2 | [highest](final/figures/mri/T13_dino_frozen_highest.png) | P089, P103, P124, P157 |
| Fine-tuned DINOv2 | [lowest](final/figures/mri/T13_dino_ft2_lowest.png) | P104, P126, P030, P121 |
| Fine-tuned DINOv2 | [median](final/figures/mri/T13_dino_ft2_median.png) | P151, P103, P015, P059 |
| Fine-tuned DINOv2 | [highest](final/figures/mri/T13_dino_ft2_highest.png) | P089, P124, P162, P157 |

Regenerate with `uv run python -m lordosis.explain_report`. The original evaluation logged configuration hashes only. File times preceded evaluation and the refit configurations matched. The weight hashes establish stability during this explanation pass, with no independent historical weight digest.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Frozen split, checkpoint training membership and target scaling | PASS | 15 fold checkpoints, 23 test aliases |
| Explanation log and SHA-256 comparison | PASS | 2 log records, 25 unchanged files including the pretrained backbone, evaluation outputs and lock |
| Reference geometry and both bones visible | PASS | 23 aligned image and mask pairs |
| Finite nonnegative maps with positive mass, scores reproduced | PASS | 115 maps and 23 area shares |
| Distinct examples and nonempty exports | PASS | 9 private PNG/PDF pairs |
| Automated tests | PASS | 73 passed |
