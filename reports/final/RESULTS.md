# Results

Of 173 folders, 115 scans qualified, with 92 for development and 23 for testing. ResNet-18 had the lowest test MAE at 5.2° compared with 7.4° for the Mean baseline. Individual prediction errors remained substantial.

## Cohort

| Stage | Remaining |
|---|---:|
| Folders | 173 |
| Sagittal image | 169 |
| Mask also present | 161 |
| Non-duplicate | 160 |
| Geometry accepted | 115 |
| Development branch | 92 |
| Test branch | 23 |

[Participant flow](figures/T05_flow.png) counts exclusions once. [Geometry flags](tables/exclusions.md) may overlap.

| Characteristic | Overall | Development | Test |
|---|---:|---:|---:|
| Volumes | 115 | 92 | 23 |
| Subject groups | 115 | 92 | 23 |
| Age in years, median (IQR) | 57.0 (41.5–68.0) | 58.0 (45.0–68.0) | 43.0 (37.5–61.0) |
| Age missing | 5 | 5 | 0 |
| Sex · F | 55 | 41 | 14 |
| Sex · M | 60 | 51 | 9 |
| Sex missing | 0 | 0 | 0 |
| Manufacturer · Philips Healthcare | 108 | 87 | 21 |
| Manufacturer missing | 7 | 5 | 2 |
| Scanner · Ingenia | 108 | 87 | 21 |
| Scanner missing | 7 | 5 | 2 |
| Field strength (T) · 1.5 | 114 | 92 | 22 |
| Field strength (T) · 3.0 | 1 | 0 | 1 |
| Field strength (T) missing | 0 | 0 | 0 |
| Study years | 2013–2018 | 2013–2018 | 2013–2018 |
| Study year missing | 0 | 0 | 0 |
| LL in degrees, mean (SD) | 46.5 (9.2) | 46.8 (8.7) | 45.2 (10.9) |
| LL in degrees, range | 12.9–69.9 | 26.1–69.9 | 12.9–59.1 |

Test participants were younger by median age and the lowest test angle fell below the development range. Missing descriptors were omitted from numeric summaries. See [angle distributions](figures/T05_angles.png).

## Development cross-validation

Mean absolute error (MAE) is in degrees. Default, winning trial and fresh refit give equal weight to each of the 5 validation folds. The last columns pool all 92 out-of-fold predictions and show patient-group bootstrap 95% confidence intervals. The baseline predicts the mean angle of each fold’s training patients.

Predictor|Complete|Pruned|Default|Winner|Refit|Pooled default|Pooled refit
---|---|---|---|---|---|---|---
Mean baseline|—|—|6.9|—|6.9|6.9 (5.8–8.0)|6.9 (5.8–8.0)
ResNet-18|17|8|5.0|4.0|4.0|5.0 (4.2–5.9)|4.0 (3.2–4.8)
DINOv2 (frozen)|51|49|5.8|5.0|5.0|5.8 (4.9–6.8)|5.0 (4.1–6.0)
DINOv2 (fine-tuned, 2 blocks)|5|1|5.5|5.6|5.5|5.5 (4.7–6.3)|5.5 (4.7–6.5)

The DINOv2 (fine-tuned, 2 blocks) refit differed slightly from its winning trial. Selection used the trial score. The refit supplies the saved predictions and checkpoints.

Using the same folds to tune and estimate performance can make these errors optimistic. See [selected settings](tables/search.md).

## Held-out evaluation

Each network prediction averaged 5 tuned fold models. The baseline always predicted the development mean. Errors are predictions minus mask-derived reference angles for 23 scans. Brackets show 95% percentile intervals from 2,000 patient-group bootstrap samples.

All measures except correlation are in degrees. MAE averages absolute errors. RMSE gives larger errors more weight. Bias is the mean signed error and SD measures its spread. The Bland–Altman limits describe individual agreement. Correlation is undefined for constant predictions.

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 7.4 [4.7, 10.7] | 10.8 [5.9, 15.3] | 1.6 [-2.4, 6.2] | 10.9 [5.8, 14.5] | -19.7 [-25.1, -11.7] | 23.0 [10.0, 33.9] | Undefined |
| ResNet-18 | 5.2 [3.2, 7.6] | 7.6 [4.2, 10.9] | 0.4 [-2.4, 3.7] | 7.7 [4.1, 10.8] | -14.8 [-19.4, -8.7] | 15.6 [6.5, 24.1] | 0.74 [0.55, 0.88] |
| DINOv2 (frozen) | 6.1 [4.1, 8.5] | 8.2 [5.0, 11.4] | -0.9 [-3.8, 2.7] | 8.3 [4.3, 11.6] | -17.2 [-21.9, -10.7] | 15.5 [5.2, 24.5] | 0.65 [0.45, 0.83] |
| DINOv2 (fine-tuned, 2 blocks) | 6.4 [4.4, 9.0] | 8.7 [5.4, 12.1] | 1.6 [-1.7, 5.3] | 8.7 [5.3, 11.8] | -15.5 [-20.5, -8.8] | 18.7 [10.1, 26.7] | 0.61 [0.27, 0.82] |

![Test MAE](figures/T12_mae.png)

[Agreement, prediction and residual plots for each predictor](FIGURES.md)

## Paired MAE differences

Negative values favour the first predictor. Each comparison uses the same patient groups on both sides. Intervals are unadjusted for multiple comparisons. A bound displayed as −0.0 is slightly below zero.

| Comparison | Difference (°) |
|---|---|
| Mean baseline minus ResNet-18 | 2.2 [0.5, 4.0] |
| Mean baseline minus DINOv2 (frozen) | 1.3 [-0.7, 3.3] |
| Mean baseline minus DINOv2 (fine-tuned, 2 blocks) | 1.0 [-0.8, 2.9] |
| ResNet-18 minus DINOv2 (frozen) | -0.9 [-1.9, -0.1] |
| ResNet-18 minus DINOv2 (fine-tuned, 2 blocks) | -1.3 [-2.8, −0.0] |
| DINOv2 (frozen) minus DINOv2 (fine-tuned, 2 blocks) | -0.3 [-2.1, 1.3] |

## Subgroups

Counts refer to patient groups. Age is in years. Wide intervals limit comparisons between subgroups.

### sex · F (n = 14)

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 6.2 [4.3, 8.2] | 7.3 [5.2, 9.0] | -1.1 [-4.9, 2.7] | 7.4 [5.1, 9.0] | -15.7 [-20.0, -9.1] | 13.4 [6.8, 17.7] | Undefined |
| ResNet-18 | 3.4 [2.0, 5.0] | 4.6 [2.7, 6.3] | -1.5 [-3.8, 0.7] | 4.5 [2.4, 5.9] | -10.4 [-14.1, -5.5] | 7.4 [2.9, 10.7] | 0.81 [0.62, 0.94] |
| DINOv2 (frozen) | 4.5 [2.9, 6.3] | 5.5 [3.5, 7.3] | -3.4 [-5.6, -1.1] | 4.5 [2.5, 5.9] | -12.2 [-15.6, -7.4] | 5.5 [0.8, 9.2] | 0.80 [0.49, 0.94] |
| DINOv2 (fine-tuned, 2 blocks) | 4.8 [3.0, 6.7] | 6.0 [3.7, 7.9] | -0.5 [-3.6, 2.5] | 6.2 [3.7, 7.9] | -12.7 [-17.5, -6.2] | 11.7 [6.2, 15.2] | 0.55 [0.06, 0.88] |

### sex · M (n = 9)

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 9.4 [3.0, 17.1] | 14.6 [3.6, 21.9] | 6.0 [-1.8, 15.1] | 14.2 [3.5, 18.3] | -21.8 [-27.4, -7.4] | 33.7 [6.1, 48.9] | Undefined |
| ResNet-18 | 7.9 [4.0, 12.9] | 10.7 [4.8, 16.2] | 3.3 [-2.7, 10.1] | 10.8 [4.5, 14.7] | -17.8 [-23.5, -7.6] | 24.4 [7.1, 36.9] | 0.68 [0.18, 0.92] |
| DINOv2 (frozen) | 8.6 [4.6, 13.8] | 11.2 [5.2, 16.6] | 3.0 [-3.5, 10.3] | 11.4 [4.9, 15.3] | -19.3 [-25.8, -8.7] | 25.4 [7.4, 37.7] | 0.62 [0.02, 0.90] |
| DINOv2 (fine-tuned, 2 blocks) | 8.9 [4.8, 14.3] | 11.6 [5.7, 17.4] | 4.8 [-1.6, 11.9] | 11.2 [5.1, 15.2] | -17.2 [-24.4, -5.0] | 26.9 [11.3, 39.2] | 0.63 [-0.12, 0.90] |

### age · 40–60 (n = 9)

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 2.9 [1.8, 4.2] | 3.5 [2.0, 4.9] | 0.2 [-2.0, 2.5] | 3.7 [1.8, 4.8] | -7.0 [-9.1, -3.5] | 7.4 [2.1, 11.1] | Undefined |
| ResNet-18 | 3.4 [1.8, 5.2] | 4.3 [2.2, 5.8] | -0.4 [-3.3, 2.4] | 4.5 [2.1, 6.0] | -9.3 [-12.7, -3.7] | 8.4 [2.7, 12.2] | 0.16 [-0.76, 0.82] |
| DINOv2 (frozen) | 4.1 [2.3, 5.8] | 4.8 [2.7, 6.4] | -2.0 [-4.7, 1.0] | 4.7 [1.8, 6.5] | -11.1 [-14.3, -5.8] | 7.2 [0.1, 12.7] | 0.25 [-0.77, 0.91] |
| DINOv2 (fine-tuned, 2 blocks) | 4.2 [2.6, 6.1] | 5.0 [3.1, 6.6] | 2.0 [-1.0, 5.0] | 4.8 [2.9, 5.8] | -7.5 [-10.1, -2.1] | 11.5 [5.9, 14.3] | -0.05 [-0.60, 0.44] |

### age · <40 (n = 8)

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 11.2 [4.4, 19.4] | 15.8 [5.2, 23.3] | 7.0 [-2.1, 17.3] | 15.2 [5.0, 19.1] | -22.8 [-29.4, -8.4] | 36.7 [9.3, 50.6] | Undefined |
| ResNet-18 | 6.4 [1.9, 12.5] | 10.4 [2.4, 16.7] | 4.3 [-1.2, 11.4] | 10.1 [2.4, 13.8] | -15.5 [-19.8, -5.0] | 24.2 [4.2, 37.3] | 0.79 [0.61, 0.98] |
| DINOv2 (frozen) | 8.4 [3.9, 14.1] | 11.5 [5.0, 17.4] | 2.7 [-4.1, 11.0] | 12.0 [4.3, 15.8] | -20.8 [-27.3, -8.8] | 26.2 [4.2, 39.9] | 0.63 [0.23, 0.92] |
| DINOv2 (fine-tuned, 2 blocks) | 9.2 [4.1, 15.3] | 12.4 [5.6, 18.3] | 3.9 [-3.6, 12.6] | 12.6 [5.4, 16.7] | -20.8 [-29.1, -7.0] | 28.7 [9.4, 41.5] | 0.57 [0.19, 0.95] |

### age · >60 (n = 6)

| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |
|---|---|---|---|---|---|---|---|
| Mean baseline | 9.1 [6.5, 11.4] | 9.6 [7.0, 11.5] | -3.3 [-9.8, 4.6] | 9.9 [2.9, 11.9] | -22.7 [-26.5, -11.9] | 16.2 [-4.0, 23.8] | Undefined |
| ResNet-18 | 6.2 [3.6, 8.7] | 6.9 [4.2, 9.0] | -3.7 [-7.9, 1.2] | 6.5 [2.4, 8.7] | -16.3 [-20.3, -8.9] | 9.0 [-1.5, 16.1] | 0.80 [0.44, 1.00] |
| DINOv2 (frozen) | 6.1 [3.8, 8.7] | 6.8 [4.2, 9.0] | -4.0 [-8.0, 0.4] | 6.0 [2.1, 8.1] | -15.7 [-19.7, -8.6] | 7.7 [-2.0, 14.6] | 0.82 [0.63, 1.00] |
| DINOv2 (fine-tuned, 2 blocks) | 6.1 [3.9, 8.3] | 6.7 [4.4, 8.5] | -2.1 [-6.9, 3.2] | 6.9 [3.1, 8.4] | -15.6 [-19.4, -6.2] | 11.5 [-0.3, 15.9] | 0.78 [0.27, 1.00] |

### scanner · Ingenia (n = 21)

All recorded scanners had this model. No other known scanner was available for comparison.

### scanner · Unknown (n = 2)

Missing metadata excluded from this comparison.

## Interpretation of the maps

ResNet-18’s positive Grad-CAM signal was most concentrated around the bones used to measure the angle. Both DINO attention maps gave those regions more weight than their size alone would suggest, while the frozen DINO regression head showed weaker overlap. These maps cannot establish that a model measured the endplate angles.

The combined L1 and S1 bone regions covered **3.8% (3.5% to 4.0%)** of the image on average after dilation by 5 mm. A uniform map would put this same share of its mass there. The last column subtracts each image’s area share from its saliency share before averaging.

| Model | Map | Mean mass inside (CI) | Mean excess over area (CI, percentage points) |
|---|---|---:|---:|
| ResNet-18 | Grad-CAM | 24.1% (20.9% to 27.1%) | 20.3 (17.2 to 23.1) |
| DINOv2 (frozen) | Grad-CAM | 2.9% (2.3% to 3.6%) | -0.9 (-1.4 to -0.2) |
| DINOv2 (frozen) | Attention | 5.6% (5.3% to 6.0%) | 1.8 (1.5 to 2.2) |
| DINOv2 (fine-tuned, 2 blocks) | Grad-CAM | 8.3% (6.5% to 10.1%) | 4.5 (2.8 to 6.2) |
| DINOv2 (fine-tuned, 2 blocks) | Attention | 5.8% (5.5% to 6.2%) | 2.1 (1.7 to 2.4) |

Intervals are 95% percentile intervals from 2000 bootstrap draws of 23 patient groups, using seed 42. Each draw keeps images from the same group together. The training-mean baseline ignores the image and has no spatial map.

[Private case panels](tables/examples.md) illustrate low, median and high errors. Attention can highlight regions unused by the regression head.

## Limitations and next steps

The paired MAE improvement over the mean was 2.2 [0.5, 4.0]° for ResNet-18. Male participants had higher observed MAE than female participants for this network, but the small subgroups and wide intervals preclude firm conclusions about fairness. The small test sample also limits precision for individual agreement.

Only one scanner model was recorded among known entries. **[TEAM TO FILL: confirm single-centre origin and supine acquisition]**. Transfer across centres, scanners or postures remains untested. Geometry exclusions may favour easier scans. The single slice omits surrounding anatomy and mask-based selection limits automation. The reference lacks independent reader validation and level errors could affect both training and evaluation. Validate mask-free selection against independent readers across centres and demographic groups before considering clinical use.
