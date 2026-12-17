# Frozen DINOv2 ViT-B/14 development results

Across 92 patients, the model missed the reference angle by 5.8° on average, compared with 6.9° for the training mean.
Validation error exceeded training error in 5 of 5 folds, suggesting overfitting.
These estimates may be optimistic because each validation fold also determined when to stop training.

The paired MAE difference has an upper confidence limit just below zero. It rounds to zero in the verification table, so the evidence for an improvement is borderline.

## Frozen features and GPU use

The frozen backbone processed 518 × 518 slices directly. After dropping the CLS token, we cached one 37 × 37 grid of 768 features per slice. Only the convolutional head learned from the angles. We used no augmentation because a transformed image would need a new grid.

Cache preparation took 6.9 s and peaked at 392.3 MiB of PyTorch-allocated GPU memory. Head training peaked at 206.5 MiB across both conditions. Training and validation averaged 0.185 s per epoch with original labels and 0.092 s with shuffled labels, excluding setup.
The original-label average includes an unusually slow first epoch (13.76 s).

## Best checkpoints

Mean absolute error (MAE) is in degrees. Training errors use unaugmented images at the selected checkpoint. The last row weights folds equally.

| Fold | Patients held out | Best epoch | Training MAE | Validation MAE | Training-mean MAE |
|---|---:|---:|---:|---:|---:|
| 0 | 19 | 16 | 2.5 | 6.8 | 6.5 |
| 1 | 18 | 31 | 3.5 | 4.5 | 6.8 |
| 2 | 19 | 15 | 1.4 | 6.1 | 7.1 |
| 3 | 18 | 15 | 1.9 | 5.2 | 5.8 |
| 4 | 18 | 6 | 3.1 | 6.3 | 8.2 |
| Mean ± SD | | | 2.5 ± 0.8 | 5.8 ± 0.9 | 6.9 ± 0.9 |

![Fold errors](final/figures/T09_folds.png)

## Out-of-fold predictions

Each patient contributes once. Brackets give 95% intervals from 2000 patient-group bootstrap samples of the saved predictions. Errors are predictions minus references in degrees. Correlation is unitless.

| Measure | Frozen DINOv2 ViT-B/14 | Training mean |
|---|---:|---:|
| MAE | 5.8 [4.9, 6.8] | 6.9 [5.8, 8.0] |
| RMSE | 7.6 [6.4, 8.9] | 8.7 [7.4, 10.0] |
| Bias | -0.3 [-1.8, 1.3] | 0.0 [-1.9, 1.8] |
| SD of errors | 7.7 [6.4, 8.8] | 8.7 [7.4, 10.0] |
| Lower agreement limit | -15.3 [-18.6, -11.8] | -17.1 [-20.2, -13.9] |
| Upper agreement limit | 14.7 [12.4, 16.9] | 17.1 [14.2, 20.1] |
| Pearson r | 0.51 [0.30, 0.66] | -0.09 [-0.30, 0.14] |

![Agreement](final/figures/T09_agreement.png)

## Shuffled labels

After shuffling angles across patients, MAE was 7.7 [6.3, 9.1]° versus 7.0 [5.9, 8.1]° for the corresponding training mean. The paired interval includes zero, so there is no clear difference.

## Training curves

Training curves use cached features without augmentation during updates. Validation curves use the held-out fold after each epoch.

### Fold 0

![Fold 0](final/figures/T09_curve_fold0.png)

### Fold 1

![Fold 1](final/figures/T09_curve_fold1.png)

### Fold 2

![Fold 2](final/figures/T09_curve_fold2.png)

### Fold 3

![Fold 3](final/figures/T09_curve_fold3.png)

### Fold 4

![Fold 4](final/figures/T09_curve_fold4.png)


Regenerate with `uv run python -m lordosis.cv_report --model dino_frozen` after saving the test results with `uv run pytest -q -o junit_family=legacy --junitxml=runs/t09_tests.xml`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Completion and provenance | PASS | Both conditions finished in 47.1 s combined, seed 42, commit `7f42ef3072` |
| Frozen groups, training membership and OOF coverage | PASS | 92 unique patients per condition, no test aliases or group overlap |
| Training-only mean and SD, checkpoint epoch, logs and prediction errors | PASS | 10 checkpoints, 233 epochs |
| Recomputed fold and pooled scores including intervals | PASS | 10 folds and both pooled results match |
| Seeded permutation and leakage alarm | PASS | Shuffled minus baseline MAE 0.8 [-0.3, 1.8]°, upper bound at or above zero |
| Overfitting comparison | PASS | Mean validation minus clean training MAE 3.3° |
| Paired OOF comparison | PASS | Model minus baseline MAE -1.1 [-2.1, 0.0]° |
| Automated tests | PASS | 64 passed |
| Slice hashes, revision, finite float32 grids and resource logs | PASS | 71 new grids, 21 reused, 10 fold logs |
| Figure exports | PASS | 7 PNG and PDF pairs |
