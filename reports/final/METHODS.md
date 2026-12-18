# Methods

We tested whether a single sagittal MRI slice could predict the lumbar curve measured from bone outlines. We compared convolutional and transformer networks with the Mean baseline, which predicts the average training angle.

## Source and eligibility

**[TEAM TO FILL: dataset, recruitment dates, setting, ethics and mask provenance]**. Available header years span 2013–2018. We required paired sagittal NIfTI images and masks, removed duplicate images and grouped related records using identifiers and image hashes. Missing descriptors were counted and omitted from summaries without imputation. See [flow](figures/T05_flow.png) and [characteristics](tables/characteristics.md).

## Reference angle

Within ±3 slices of the geometric centre, the algorithm selects the largest canal area. If the canal is absent, it uses the largest labelled area. Ties favour the nearest slice to the centre, then the lower index.

Bone and disc regions are separated using 8-neighbour connectivity. Regions smaller than 20 mm² are discarded. The remaining regions are ordered by the height of their centres. A link requires a unique disc between consecutive bones that touches both, including diagonal contact.

Starting from the bottom, the first link with a lower bone at least 0.8 times the median bone area defines S1. The algorithm follows successive links up to L1. If this chain is incomplete, it tries the remaining slices in the same window in ranked order. It stops at the first complete chain and applies all checks there, including comparison with its immediate neighbours. If no chain is complete, the original slice stays in the gallery as excluded.

The algorithm fits the upper edge touching the disc above each target bone. If the upper disc cannot be identified at L1, the first bone pixel in each column supplies that edge.

The fit uses the central 80% of each edge in millimetres and minimises perpendicular distances. Tilt is positive when the front is lower. Lumbar lordosis (LL) equals S1 tilt minus L1 tilt. The masks do not independently verify level numbering.

![Artificial example of the two endplate fits](figures/T03_schematic.png)

Any [geometry flag](tables/exclusions.md) excluded the scan. Checks covered chain completeness, sacral size, fit quality, adjacent slices, angle range, border truncation and merged bones. The reference was derived before model fitting without manual correction.

## Predictor

We use the sagittal T2 slice saved as `slice_idx` during reference measurement. Within 3 slices of the middle, candidates are ranked by spinal canal area (total labelled area if the canal is absent throughout), then proximity to the middle and lower index. The first complete vertebral chain is used. This selection depends on the reference masks. The model receives only MRI intensities.

Header spacing determines a centred 280 × 280 mm square sampled bilinearly at 0.8 mm in both directions. Outside the scan we pad with zeros. We clip each resulting slice at its own 0.5th and 99.5th percentiles, map to [0, 1] and cache as float16. We resize bilinearly to 448 × 448 for ResNet-18 or 518 × 518 for DINOv2, repeat grayscale across three channels and apply fixed ImageNet means and standard deviations in float32.

## Training variation

Training defaults to `augment: light` and can use `none`. Independent uniform draws vary brightness and contrast by ±10%, gamma from 0.9 to 1.1, isotropic scale from 0.95 to 1.05 and translation by ±3% per axis. This mimics small changes in appearance and positioning while preserving angles. Validation and test skip augmentation.

See the [private augmentation grid](figures/mri/T06_augmentation.png). Slice selection requires masks in this workflow. For future use, an operator would need to supply a suitable slice or masks and check landmark visibility. Refer incomplete or poor-quality inputs for manual assessment.

## Development

We used all eligible scans without a formal sample-size calculation.

We divided subject groups into quintiles by mean lumbar lordosis (LL) and reserved 20% of groups by stratified random sampling.
StratifiedGroupKFold used the same quintiles to divide the remaining groups into 5 folds.
Both steps used seed 42. Each fold serves once as validation while the others supply training data.

ResNet-18 used a pretrained convolutional backbone and a linear regression head. DINOv2 ViT-B/14 used spatial patch features with a convolutional head. We compared DINOv2 (frozen) with DINOv2 (fine-tuned, 2 blocks) to assess the value of task-specific features. AdamW used cosine learning-rate decay and early stopping on validation MAE. Training-fold statistics scaled the targets, with predictions converted back to degrees.

Optuna used TPE with seed 42 and median pruning. Each study stopped at its trial budget or 4.0 hours. We minimised mean fold MAE and refitted the winning settings. [Search ranges and selected values](tables/search.md) cover the losses and learning rates. Frozen features skipped augmentation. See [search history](figures/slides/tuning_history.png), [final configurations](../../configs/final/) and [ensemble code](../../src/lordosis/final_eval.py).

## Evaluation

Each network prediction averaged 5 tuned fold models. The baseline always predicted the development mean. Errors are predictions minus mask-derived reference angles for 23 scans. Brackets show 95% percentile intervals from 2,000 patient-group bootstrap samples.

All measures except correlation are in degrees. MAE averages absolute errors. RMSE gives larger errors more weight. Bias is the mean signed error and SD measures its spread. The Bland–Altman limits describe individual agreement. Correlation is undefined for constant predictions.

We compared MAEs within the same bootstrap draws and explored errors by age, sex and scanner availability. Prediction plots show departures from identity and residual plots show systematic errors across angles. See [test estimates](tables/performance.md) and [plots](FIGURES.md).

## Interpretability

Grad-CAM highlights features that locally support a larger predicted angle. We averaged spatial gradients of the degree output to weight channels at ResNet-18’s layer4 or the first convolution of each DINO regression head, then kept positive contributions. Negative contributions are invisible here. The coarse feature grids blur precise boundaries.

DINO attention shows how strongly the last classification token attended to patches, averaged across heads using eager attention. Both regressors use patch tokens and discard the classification token. DINOv2 (frozen) uses the eighth-from-last block, so its final attention comes from beyond the features used for prediction. Attention alone cannot explain the predicted angle.

We averaged each method’s maps across 5 frozen folds in full precision, then interpolated to the preprocessed image frame. Scores divide the mass inside the outlined region by total map mass before display scaling. The original slice and bone identification rules were reused. Dilation used native image spacing and nearest-neighbour mapping into the centred field. Masks were used only for scoring and outlines. A central location or surrounding anatomy could also explain overlap.

See [overlap scores](tables/overlap.md) and [private examples](tables/examples.md).
