# Fine-tuned DINOv2 ViT-B/14 development results

Across 92 patients, the model missed the reference angle by 5.5° on average, compared with 6.9° for the training mean.
Validation error exceeded training error in 5 of 5 folds, suggesting overfitting.
These estimates may be optimistic because each validation fold also determined when to stop training.

## Fine-tuning and GPU use

We applied light augmentation during training and computed fresh patch features from each 518 × 518 image. We trained the last two transformer blocks and final layer norm at an initial learning rate of 1e-05 and the convolutional head at 0.001.

Peak PyTorch GPU allocation was 2205.0 MiB. Training and validation averaged 36.128 s per epoch with original labels and 34.854 s with shuffled labels, excluding setup.

## Best checkpoints

Mean absolute error (MAE) is in degrees. Training errors use unaugmented images at the selected checkpoint. The last row weights folds equally.

| Fold | Patients held out | Best epoch | Training MAE | Validation MAE | Training-mean MAE |
|---|---:|---:|---:|---:|---:|
| 0 | 19 | 28 | 1.5 | 6.1 | 6.5 |
| 1 | 18 | 15 | 2.8 | 3.7 | 6.8 |
| 2 | 19 | 10 | 2.0 | 5.8 | 7.1 |
| 3 | 18 | 21 | 1.5 | 5.2 | 5.8 |
| 4 | 18 | 4 | 4.1 | 6.4 | 8.2 |
| Mean ± SD | | | 2.4 ± 1.1 | 5.5 ± 1.1 | 6.9 ± 0.9 |

![Fold errors](final/figures/T10_folds.png)

## Out-of-fold predictions

Each patient contributes once. Brackets give 95% intervals from 2000 patient-group bootstrap samples of the saved predictions. Errors are predictions minus references in degrees. Correlation is unitless.

| Measure | Fine-tuned DINOv2 ViT-B/14 | Training mean |
|---|---:|---:|
| MAE | 5.5 [4.7, 6.3] | 6.9 [5.8, 8.0] |
| RMSE | 6.9 [5.9, 7.9] | 8.7 [7.4, 10.0] |
| Bias | 0.0 [-1.4, 1.4] | 0.0 [-1.9, 1.8] |
| SD of errors | 6.9 [5.9, 7.9] | 8.7 [7.4, 10.0] |
| Lower agreement limit | -13.6 [-16.1, -11.0] | -17.1 [-20.2, -13.9] |
| Upper agreement limit | 13.5 [11.2, 15.9] | 17.1 [14.2, 20.1] |
| Pearson r | 0.62 [0.44, 0.74] | -0.09 [-0.30, 0.14] |

![Agreement](final/figures/T10_agreement.png)

## Shuffled labels

After shuffling angles across patients, MAE was 7.8 [6.5, 9.2]° versus 7.0 [5.9, 8.1]° for the corresponding training mean. The paired interval includes zero, so there is no clear difference.

## Training curves

Training curves use augmented batches during updates. Validation curves use the held-out fold after each epoch.

### Fold 0

![Fold 0](final/figures/T10_curve_fold0.png)

### Fold 1

![Fold 1](final/figures/T10_curve_fold1.png)

### Fold 2

![Fold 2](final/figures/T10_curve_fold2.png)

### Fold 3

![Fold 3](final/figures/T10_curve_fold3.png)

### Fold 4

![Fold 4](final/figures/T10_curve_fold4.png)


Regenerate with `uv run python -m lordosis.cv_report --model dino_ft2` after saving the test results with `uv run pytest -q -o junit_family=legacy --junitxml=runs/t10_tests.xml`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Completion and provenance | PASS | Both conditions finished in 15804.2 s combined, seed 42, original `ee526ca71e`, shuffled `39dde7d584`, finish `6bd66892a2`. Only TASKS.md changed. |
| Frozen groups, training membership and OOF coverage | PASS | 92 unique patients per condition, no test aliases or group overlap |
| Training-only mean and SD, checkpoint epoch, logs and prediction errors | PASS | 10 checkpoints, 219 epochs |
| Recomputed fold and pooled scores including intervals | PASS | 10 folds and both pooled results match |
| Seeded permutation and leakage alarm | PASS | Shuffled minus baseline MAE 0.8 [-0.1, 1.7]°, upper bound at or above zero |
| Overfitting comparison | PASS | Mean validation minus clean training MAE 3.1° |
| Paired OOF comparison | PASS | Model minus baseline MAE -1.4 [-2.5, -0.3]° |
| Automated tests | PASS | 65 passed |
| Pretrained weights and resource logs | PASS | Frozen parameters unchanged and fine-tuned layers updated in 10 checkpoints |
| Figure exports | PASS | 7 PNG and PDF pairs |
