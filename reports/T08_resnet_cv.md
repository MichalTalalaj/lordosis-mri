# ResNet-18 development results

Across 92 patients, the model missed the reference angle by 5.0° on average, compared with 6.9° for the training mean.
Validation error exceeded training error in 5 of 5 folds, suggesting overfitting.
These estimates may be optimistic because each validation fold also determined when to stop training.

## Best checkpoints

Mean absolute error (MAE) is in degrees. Training errors use unaugmented images at the selected checkpoint. The last row weights folds equally.

| Fold | Patients held out | Best epoch | Training MAE | Validation MAE | Training-mean MAE |
|---|---:|---:|---:|---:|---:|
| 0 | 19 | 18 | 1.3 | 4.6 | 6.5 |
| 1 | 18 | 6 | 2.3 | 5.2 | 6.8 |
| 2 | 19 | 14 | 1.8 | 4.9 | 7.1 |
| 3 | 18 | 13 | 2.4 | 4.8 | 5.8 |
| 4 | 18 | 18 | 1.1 | 5.6 | 8.2 |
| Mean ± SD | | | 1.8 ± 0.6 | 5.0 ± 0.4 | 6.9 ± 0.9 |

![Fold errors](final/figures/T08_folds.png)

## Out-of-fold predictions

Each patient contributes once. Brackets give 95% intervals from 2000 patient-group bootstrap samples of the saved predictions. Errors are predictions minus references in degrees. Correlation is unitless.

| Measure | ResNet-18 | Training mean |
|---|---:|---:|
| MAE | 5.0 [4.2, 5.9] | 6.9 [5.8, 8.0] |
| RMSE | 6.6 [5.7, 7.5] | 8.7 [7.4, 10.0] |
| Bias | 0.3 [-1.1, 1.7] | 0.0 [-1.9, 1.8] |
| SD of errors | 6.6 [5.7, 7.5] | 8.7 [7.4, 10.0] |
| Lower agreement limit | -12.7 [-15.1, -10.0] | -17.1 [-20.2, -13.9] |
| Upper agreement limit | 13.3 [11.1, 15.2] | 17.1 [14.2, 20.1] |
| Pearson r | 0.67 [0.54, 0.76] | -0.09 [-0.30, 0.14] |

![Agreement](final/figures/T08_agreement.png)

## Shuffled labels

After shuffling angles across patients, MAE was 6.5 [5.4, 7.7]° versus 7.0 [5.9, 8.1]° for the corresponding training mean. The apparent advantage is uncertain. The paired interval includes zero, and selecting checkpoints on validation error can favour the model even with random labels.

## Training curves

Training curves use augmented batches during updates. Validation curves use the held-out fold after each epoch.

### Fold 0

![Fold 0](final/figures/T08_curve_fold0.png)

### Fold 1

![Fold 1](final/figures/T08_curve_fold1.png)

### Fold 2

![Fold 2](final/figures/T08_curve_fold2.png)

### Fold 3

![Fold 3](final/figures/T08_curve_fold3.png)

### Fold 4

![Fold 4](final/figures/T08_curve_fold4.png)


Regenerate with `uv run python -m lordosis.cv_report` after saving the test results with `uv run pytest -q -o junit_family=legacy --junitxml=runs/t08_tests.xml`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Completion and provenance | PASS | Both conditions finished in 200.5 s combined, seed 42, commit `8662a7e4a4` |
| Frozen groups, training membership and OOF coverage | PASS | 92 unique patients per condition, no test aliases or group overlap |
| Training-only mean and SD, checkpoint epoch, logs and prediction errors | PASS | 10 checkpoints, 207 epochs |
| Recomputed fold and pooled scores including intervals | PASS | 10 folds and both pooled results match |
| Seeded permutation and leakage alarm | PASS | Shuffled minus baseline MAE -0.4 [-1.1, 0.2]°, upper bound at or above zero |
| Overfitting comparison | PASS | Mean validation minus clean training MAE 3.2° |
| Paired OOF comparison | PASS | Model minus baseline MAE -1.8 [-2.6, -1.0]° |
| Automated tests | PASS | 62 passed |
| Figure exports | PASS | 7 PNG and PDF pairs |
