# Development benchmark

Predicting the average angle from the other folds missed the reference angle by 6.9° on average. This gives the image models a benchmark to beat. The test set remains locked.

We used 92 development volumes from 92 patient groups. Each volume contributed once. Errors are predictions minus reference angles, so positive values mean overestimation.

Intervals use the percentiles of 2000 resamples of whole patient groups with replacement (seed 42). They describe uncertainty for the saved predictions with folds held fixed.

| Measure | Estimate | 95% confidence interval |
|---|---:|---:|
| Mean absolute error | 6.9° | 5.8° to 8.0° |
| Root mean squared error | 8.7° | 7.4° to 10.0° |
| Mean bias | 0.0° | -1.9° to 1.8° |
| Sample SD of differences | 8.7° | 7.4° to 10.0° |
| Lower limit of agreement | -17.1° | -20.2° to -13.9° |
| Upper limit of agreement | 17.1° | 14.2° to 20.1° |
| Pearson correlation | -0.09 | -0.30 to 0.14 |

The baseline gives everyone in a fold the same prediction. Its pooled correlation reflects differences between folds and says little about individual prediction.

Fold mean absolute errors in fold order were 6.5°, 6.8°, 7.1°, 5.8°, 8.2°.

See the [figure catalogue](final/FIGURES.md) for the agreement, scatter, residual and fold plots.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Full test suite | PASS | 60 tests |
| Hand calculations for signed errors, agreement and correlation | PASS | 7 measures |
| Known binomial percentiles and repeatability | PASS | 2000 draws |
| Whole groups and paired error differences | PASS | Unequal group sizes |
| Temporary test log rejects repeat use without force and reason | PASS | Synthetic records only |
| CSV alignment, paired comparison and figure exports | PASS | Synthetic predictions |
| Frozen group and fold checks, independent training mean for every prediction | PASS | 92/92 across 5 folds |
| Saved MAE matches prediction errors | PASS | 6.9° |
| Valid bootstrap estimates for every measure | PASS | 2000 per measure |
| PNG and PDF files in the figure catalogue | PASS | 8/8 files |
