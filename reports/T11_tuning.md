# Tuning on the development set

resnet18 had the smallest average angle error after tuning (4.0°). We chose settings using these same validation folds, so the scores may be optimistic. The locked test set will provide the independent estimate in T12.

## Validation errors

Mean absolute error (MAE) is in degrees. Default, winning trial and fresh refit give equal weight to each of the 5 validation folds. The last columns pool all 92 out-of-fold predictions and show patient-group bootstrap 95% confidence intervals. The baseline predicts the mean angle of each fold’s training patients.

Predictor|Complete|Pruned|Default|Winner|Refit|Pooled default|Pooled refit
---|---|---|---|---|---|---|---
Training mean|—|—|6.9|—|6.9|6.9 (5.8–8.0)|6.9 (5.8–8.0)
resnet18|17|8|5.0|4.0|4.0|5.0 (4.2–5.9)|4.0 (3.2–4.8)
dino_frozen|51|49|5.8|5.0|5.0|5.8 (4.9–6.8)|5.0 (4.1–6.0)
dino_ft2|5|1|5.5|5.6|5.5|5.5 (4.7–6.3)|5.5 (4.7–6.5)

The fine-tuned DINO refit differed slightly from its winning trial. Selection used the trial score. The refit supplies the saved predictions and checkpoints.

## Search settings

Optuna used TPE with seed 42 and median pruning. Each study stopped at its trial budget or 4.0 hours. The table shows choices or ranges followed by the selected setting. Beta applies only to Smooth L1. Augmentation stayed light except for frozen DINO, which reused unaugmented patch features.

Parameter|resnet18|dino_frozen|dino_ft2
---|---|---|---
backbone_lr|2e-05–0.0002 (log) → **0.00019948**|—|2e-06–2e-05 (log) → **2.5044e-06**
batch_size|8, 16 → **8**|8, 16 → **8**|8, 16 → **8**
beta|0.5, 1.0 → **1**|0.5, 1.0 → **—**|0.5, 1.0 → **—**
dropout|0.0, 0.25, 0.5 → **0.5**|0.0, 0.25, 0.5 → **0.25**|0.0, 0.25, 0.5 → **0.5**
head_lr|0.0001–0.003 (log) → **0.00026276**|0.0001–0.003 (log) → **0.00072779**|0.0001–0.003 (log) → **0.00019722**
layer|—|last, fourth, eighth, mean4 → **eighth**|—
loss|smooth_l1, mse → **smooth_l1**|smooth_l1, mse → **mse**|smooth_l1, mse → **mse**
weight_decay|1e-06–0.01 (log) → **0.00012599**|1e-06–0.01 (log) → **2.3206e-06**|1e-06–0.01 (log) → **0.00011401**
width|—|128, 256 → **256**|128, 256 → **128**

## Frozen DINO features

The best trial used the **eighth** option. Layer positions count back from the output. Mean4 averages the last four layers. The options received unequal numbers of trials and other settings varied, so these minima do not isolate the effect of layer choice.

Features|Completed trials|Best mean fold MAE (°)
---|---|---
last|1|5.8
fourth|1|5.1
eighth|48|5.0
mean4|1|5.5

![Optimisation history](final/figures/tuning_history.png)

## Loader timing

One warmed epoch per setting. ResNet used pinned memory and a single CPU thread after profiling. GPU computation took longer than data loading for fine-tuned DINO, so its original loader stayed in use. GPU utilisation is a short sample from nvidia-smi.

Model|Setting|Epoch (s)|Data wait (s)|Compute (s)|GPU (%)|Samples
---|---|---|---|---|---|---
resnet18|before|0.80|0.61|0.16|3.75|4
resnet18|after|0.69|0.50|0.15|20.00|3
dino_ft2|before|1.73|0.64|0.89|63.00|9

Regenerate with `uv run python -m lordosis.tune_report`.

## Verification

PASS — 92 development aliases across 92 groups matched the frozen split in every study. No group crossed folds or splits. All refit training lists excluded validation and test aliases.

Each row checks SQLite trial states, saved fold errors and objectives, the winning trial against the final YAML and refit configuration, default and refit prediction coverage, saved MAEs and nonempty checkpoints.

Model|Result|Trials|Fold results|Winning trial|Predictions per run|Checkpoints
---|---|---|---|---|---|---
resnet18|PASS|25|93|23|92|5
dino_frozen|PASS|100|304|76|92|5
dino_ft2|PASS|6|27|2|92|5
