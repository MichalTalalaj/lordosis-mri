# Lumbar lordosis from sagittal MRI

Of 173 folders, 115 scans qualified, with 92 for development and 23 for testing. ResNet-18 had the lowest test MAE at 5.2° compared with 7.4° for the training mean.

| Stage | Remaining |
|---|---:|
| Folders | 173 |
| Sagittal image | 169 |
| Mask also present | 161 |
| Non-duplicate | 160 |
| Geometry accepted | 115 |
| Development branch | 92 |
| Test branch | 23 |

| Predictor | MAE (°) [95% CI] |
|---|---|
| train_mean | 7.4 [4.7, 10.7] |
| resnet18 | 5.2 [3.2, 7.6] |
| dino_frozen | 6.1 [4.1, 8.5] |
| dino_ft2 | 6.4 [4.4, 9.0] |

MAE is mean absolute error. The DINOv2 variants used a frozen backbone (dino_frozen) or fine-tuned the last two blocks (dino_ft2).

The paired reduction in mean absolute error against the baseline was **2.2 [0.5, 4.0]°**. Brackets give patient-group bootstrap confidence intervals. The lowest observed error does not establish clinical readiness.

[Methods](METHODS.md) · [Full results](RESULTS.md) · [Slide figures](FIGURES.md) · [Team checklist](TRIPOD_AI_CHECKLIST.md)
