# Figures

## Suggested slide storyline

MRI panels stay in the private folder `figures/mri/` for local team use only.

1. **[Question](figures/T03_distribution.png)** · [PDF](figures/T03_distribution.pdf) — Can one sagittal MRI slice tell us how far the lumbar spine curves?
2. **[Reference](figures/T03_schematic.png)** · [PDF](figures/T03_schematic.pdf) — We measured the difference between the slopes of the upper edges of L1 and S1.
3. **[Cohort](figures/T05_flow.png)** · [PDF](figures/T05_flow.pdf) — We excluded incomplete scans and unreliable measurements before splitting by patient group.
4. **[Models](figures/slides/tuning_history.png)** · [PDF](figures/slides/tuning_history.pdf) — We tuned ResNet-18 and two DINOv2 variants using development folds only.
5. **[Validation](figures/slides/cv_comparison.png)** · [PDF](figures/slides/cv_comparison.pdf) — ResNet-18 had the lowest pooled validation error after tuning.
6. **[Test](figures/slides/test_mae.png)** · [PDF](figures/slides/test_mae.pdf) — ResNet-18 also had the lowest average error on held-out scans.
7. **[Range](figures/slides/test_scatter_grid.png)** · [PDF](figures/slides/test_scatter_grid.pdf) — The lowest reference angle fell below the development range and every predictor overestimated it.
8. **[Comparison](figures/slides/paired_differences.png)** · [PDF](figures/slides/paired_differences.pdf) — The interval for the reduction in error with ResNet-18 versus the Mean baseline excludes zero before adjustment.
9. **[Agreement](figures/slides/bland_altman_grid.png)** · [PDF](figures/slides/bland_altman_grid.pdf) — Even a small average bias can hide large errors on individual scans.
10. **[Interpretability](figures/slides/saliency_overlap.png)** · [PDF](figures/slides/saliency_overlap.pdf) — ResNet-18 gave the most weight to the measurement regions, though this cannot establish how it estimated the angle.
11. **[Limitations](figures/slides/subgroups.png)** · [PDF](figures/slides/subgroups.pdf) — Small subgroups leave too much uncertainty to draw firm conclusions about fairness.

## Supporting figures


- [T03 · schematic](figures/T03_schematic.png) · [PDF](figures/T03_schematic.pdf) — Synthetic bone and disc mask with the two fitted upper edges. Use on the measurement slide. **Slide · Reference measurement**
- [T03 · distribution](figures/T03_distribution.png) · [PDF](figures/T03_distribution.pdf) — Distribution of automatic angles after geometry checks. Use on the dataset slide. **Slide · Reference measurement**
- [T05 · flow](figures/T05_flow.png) · [PDF](figures/T05_flow.pdf) — Volumes retained at each stage. Geometry exclusions use the first recorded flag per volume. **Slide · Cohort**
- [T05 · angles](figures/T05_angles.png) · [PDF](figures/T05_angles.pdf) — Reference angles by split, with identical bins and percentages calculated separately for each set. **Slide · Cohort**
- [T06 · augmentation](figures/mri/T06_augmentation.png) · [PDF](figures/mri/T06_augmentation.pdf) — Light augmentation on training slices before ImageNet normalisation. Private slide material. **Slide · Image preparation**
- [OOF · Mean baseline · agreement](figures/OOF_train_mean_agreement.png) · [PDF](figures/OOF_train_mean_agreement.pdf) — Mean baseline agreement. Dashed lines mark the limits of agreement. **Slide · Cross-validation**
- [OOF · Mean baseline · scatter](figures/OOF_train_mean_scatter.png) · [PDF](figures/OOF_train_mean_scatter.pdf) — Mean baseline · Predictions by reference angle. The diagonal marks perfect agreement. **Slide · Cross-validation**
- [OOF · Mean baseline · residual](figures/OOF_train_mean_residual.png) · [PDF](figures/OOF_train_mean_residual.pdf) — Mean baseline · Signed errors by reference angle. Positive errors indicate overestimation. **Slide · Cross-validation**
- [OOF · Mean baseline · folds](figures/OOF_train_mean_folds.png) · [PDF](figures/OOF_train_mean_folds.pdf) — Mean absolute error across validation folds for each predictor. **Slide · Cross-validation**
- [T08 · folds](figures/T08_folds.png) · [PDF](figures/T08_folds.pdf) — Mean absolute error across validation folds for each predictor. **Slide · Cross-validation**
- [T08 · agreement](figures/T08_agreement.png) · [PDF](figures/T08_agreement.pdf) — ResNet-18 agreement. Dashed lines mark the limits of agreement. **Slide · Cross-validation**
- [T08 · curve · fold 0](figures/T08_curve_fold0.png) · [PDF](figures/T08_curve_fold0.pdf) — ResNet-18 training and validation error by epoch. **Slide · Cross-validation**
- [T08 · curve · fold 1](figures/T08_curve_fold1.png) · [PDF](figures/T08_curve_fold1.pdf) — ResNet-18 training and validation error by epoch. **Slide · Cross-validation**
- [T08 · curve · fold 2](figures/T08_curve_fold2.png) · [PDF](figures/T08_curve_fold2.pdf) — ResNet-18 training and validation error by epoch. **Slide · Cross-validation**
- [T08 · curve · fold 3](figures/T08_curve_fold3.png) · [PDF](figures/T08_curve_fold3.pdf) — ResNet-18 training and validation error by epoch. **Slide · Cross-validation**
- [T08 · curve · fold 4](figures/T08_curve_fold4.png) · [PDF](figures/T08_curve_fold4.pdf) — ResNet-18 training and validation error by epoch. **Slide · Cross-validation**
- [T09 · folds](figures/T09_folds.png) · [PDF](figures/T09_folds.pdf) — Mean absolute error across validation folds for each predictor. **Slide · Cross-validation**
- [T09 · agreement](figures/T09_agreement.png) · [PDF](figures/T09_agreement.pdf) — DINOv2 (frozen) agreement. Dashed lines mark the limits of agreement. **Slide · Cross-validation**
- [T09 · curve · fold 0](figures/T09_curve_fold0.png) · [PDF](figures/T09_curve_fold0.pdf) — DINOv2 (frozen) training and validation error by epoch. **Slide · Cross-validation**
- [T09 · curve · fold 1](figures/T09_curve_fold1.png) · [PDF](figures/T09_curve_fold1.pdf) — DINOv2 (frozen) training and validation error by epoch. **Slide · Cross-validation**
- [T09 · curve · fold 2](figures/T09_curve_fold2.png) · [PDF](figures/T09_curve_fold2.pdf) — DINOv2 (frozen) training and validation error by epoch. **Slide · Cross-validation**
- [T09 · curve · fold 3](figures/T09_curve_fold3.png) · [PDF](figures/T09_curve_fold3.pdf) — DINOv2 (frozen) training and validation error by epoch. **Slide · Cross-validation**
- [T09 · curve · fold 4](figures/T09_curve_fold4.png) · [PDF](figures/T09_curve_fold4.pdf) — DINOv2 (frozen) training and validation error by epoch. **Slide · Cross-validation**
- [T10 · folds](figures/T10_folds.png) · [PDF](figures/T10_folds.pdf) — Mean absolute error across validation folds for each predictor. **Slide · Cross-validation**
- [T10 · agreement](figures/T10_agreement.png) · [PDF](figures/T10_agreement.pdf) — DINOv2 (fine-tuned, 2 blocks) agreement. Dashed lines mark the limits of agreement. **Slide · Cross-validation**
- [T10 · curve · fold 0](figures/T10_curve_fold0.png) · [PDF](figures/T10_curve_fold0.pdf) — DINOv2 (fine-tuned, 2 blocks) training and validation error by epoch. **Slide · Cross-validation**
- [T10 · curve · fold 1](figures/T10_curve_fold1.png) · [PDF](figures/T10_curve_fold1.pdf) — DINOv2 (fine-tuned, 2 blocks) training and validation error by epoch. **Slide · Cross-validation**
- [T10 · curve · fold 2](figures/T10_curve_fold2.png) · [PDF](figures/T10_curve_fold2.pdf) — DINOv2 (fine-tuned, 2 blocks) training and validation error by epoch. **Slide · Cross-validation**
- [T10 · curve · fold 3](figures/T10_curve_fold3.png) · [PDF](figures/T10_curve_fold3.pdf) — DINOv2 (fine-tuned, 2 blocks) training and validation error by epoch. **Slide · Cross-validation**
- [T10 · curve · fold 4](figures/T10_curve_fold4.png) · [PDF](figures/T10_curve_fold4.pdf) — DINOv2 (fine-tuned, 2 blocks) training and validation error by epoch. **Slide · Cross-validation**
- [tuning · history](figures/tuning_history.png) · [PDF](figures/tuning_history.pdf) — Dots show completed trials. Steps show the lowest validation error so far. Pruned trials are omitted. **Slide · Hyperparameter search**
- [T12 · mae](figures/T12_mae.png) · [PDF](figures/T12_mae.pdf) — Test MAE with 95% patient-group bootstrap intervals. Lower is better. **Slide · Held-out performance**
- [T12 · Mean baseline · agreement](figures/T12_train_mean_agreement.png) · [PDF](figures/T12_train_mean_agreement.pdf) — Mean baseline agreement. Dashed lines mark the limits of agreement. **Slide · Held-out performance**
- [T12 · Mean baseline · scatter](figures/T12_train_mean_scatter.png) · [PDF](figures/T12_train_mean_scatter.pdf) — Mean baseline · Predictions by reference angle. The diagonal marks perfect agreement. **Slide · Held-out performance**
- [T12 · Mean baseline · residual](figures/T12_train_mean_residual.png) · [PDF](figures/T12_train_mean_residual.pdf) — Mean baseline · Signed errors by reference angle. Positive errors indicate overestimation. **Slide · Held-out performance**
- [T12 · ResNet-18 · agreement](figures/T12_resnet18_agreement.png) · [PDF](figures/T12_resnet18_agreement.pdf) — ResNet-18 agreement. Dashed lines mark the limits of agreement. **Slide · Held-out performance**
- [T12 · ResNet-18 · scatter](figures/T12_resnet18_scatter.png) · [PDF](figures/T12_resnet18_scatter.pdf) — ResNet-18 · Predictions by reference angle. The diagonal marks perfect agreement. **Slide · Held-out performance**
- [T12 · ResNet-18 · residual](figures/T12_resnet18_residual.png) · [PDF](figures/T12_resnet18_residual.pdf) — ResNet-18 · Signed errors by reference angle. Positive errors indicate overestimation. **Slide · Held-out performance**
- [T12 · DINOv2 (frozen) · agreement](figures/T12_dino_frozen_agreement.png) · [PDF](figures/T12_dino_frozen_agreement.pdf) — DINOv2 (frozen) agreement. Dashed lines mark the limits of agreement. **Slide · Held-out performance**
- [T12 · DINOv2 (frozen) · scatter](figures/T12_dino_frozen_scatter.png) · [PDF](figures/T12_dino_frozen_scatter.pdf) — DINOv2 (frozen) · Predictions by reference angle. The diagonal marks perfect agreement. **Slide · Held-out performance**
- [T12 · DINOv2 (frozen) · residual](figures/T12_dino_frozen_residual.png) · [PDF](figures/T12_dino_frozen_residual.pdf) — DINOv2 (frozen) · Signed errors by reference angle. Positive errors indicate overestimation. **Slide · Held-out performance**
- [T12 · DINOv2 (fine-tuned, 2 blocks) · agreement](figures/T12_dino_ft2_agreement.png) · [PDF](figures/T12_dino_ft2_agreement.pdf) — DINOv2 (fine-tuned, 2 blocks) agreement. Dashed lines mark the limits of agreement. **Slide · Held-out performance**
- [T12 · DINOv2 (fine-tuned, 2 blocks) · scatter](figures/T12_dino_ft2_scatter.png) · [PDF](figures/T12_dino_ft2_scatter.pdf) — DINOv2 (fine-tuned, 2 blocks) · Predictions by reference angle. The diagonal marks perfect agreement. **Slide · Held-out performance**
- [T12 · DINOv2 (fine-tuned, 2 blocks) · residual](figures/T12_dino_ft2_residual.png) · [PDF](figures/T12_dino_ft2_residual.pdf) — DINOv2 (fine-tuned, 2 blocks) · Signed errors by reference angle. Positive errors indicate overestimation. **Slide · Held-out performance**
- [T13 · ResNet-18 · lowest](figures/mri/T13_resnet18_lowest.png) · [PDF](figures/mri/T13_resnet18_lowest.pdf) — ResNet-18, lowest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · ResNet-18 · median](figures/mri/T13_resnet18_median.png) · [PDF](figures/mri/T13_resnet18_median.pdf) — ResNet-18, median absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · ResNet-18 · highest](figures/mri/T13_resnet18_highest.png) · [PDF](figures/mri/T13_resnet18_highest.pdf) — ResNet-18, highest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (frozen) · lowest](figures/mri/T13_dino_frozen_lowest.png) · [PDF](figures/mri/T13_dino_frozen_lowest.pdf) — DINOv2 (frozen), lowest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (frozen) · median](figures/mri/T13_dino_frozen_median.png) · [PDF](figures/mri/T13_dino_frozen_median.pdf) — DINOv2 (frozen), median absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (frozen) · highest](figures/mri/T13_dino_frozen_highest.png) · [PDF](figures/mri/T13_dino_frozen_highest.pdf) — DINOv2 (frozen), highest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (fine-tuned, 2 blocks) · lowest](figures/mri/T13_dino_ft2_lowest.png) · [PDF](figures/mri/T13_dino_ft2_lowest.pdf) — DINOv2 (fine-tuned, 2 blocks), lowest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (fine-tuned, 2 blocks) · median](figures/mri/T13_dino_ft2_median.png) · [PDF](figures/mri/T13_dino_ft2_median.pdf) — DINOv2 (fine-tuned, 2 blocks), median absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
- [T13 · DINOv2 (fine-tuned, 2 blocks) · highest](figures/mri/T13_dino_ft2_highest.png) · [PDF](figures/mri/T13_dino_ft2_highest.pdf) — DINOv2 (fine-tuned, 2 blocks), highest absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide. **Slide · Interpretability**
