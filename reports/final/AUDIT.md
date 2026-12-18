# Independent audit

All 10 checks passed. No held-out alias appeared in training or tuning records, and independent calculations from saved predictions matched the reported results. Rebuilding the results package produced identical files.

## Scope and evidence

This audit used saved records, the frozen split and synthetic tests. It did not open raw scans, repeat test inference or change the evaluation. The [team checklist](TRIPOD_AI_CHECKLIST.md) still identifies study details that require confirmation.

The [evaluation report](../T12_test_results.md) predates the [explanation pass](../T13_interpretability.md). The evaluation log contains configuration hashes only. Matching configurations and earlier file times support reuse of the evaluated weights. The checkpoint hashes establish that the files stayed unchanged from the start of the explanation pass through this audit. They cannot independently establish the exact bytes present at evaluation.

Regenerate with `uv run python runs/t15_audit.py` using the saved pytest XML and local run archives. The script and evidence are local and gitignored. The audit saves its evidence to `runs/T15_checks.json`. The package builder uses `cache/report_figures` for archived figures.

## Verification

| Item | Check | Result | Evidence |
|---:|---|---|---|
| 1 | Group and log isolation | PASS | Frozen split matched the cohort. 115 groups, 92 development across 5 folds and 23 held out. 0 conflicting groups. 0 test aliases in 28 logs and 1,174 CV and tuning files including SQLite and smoke runs. Checked 24 rosters and 54 train/validation pairs. |
| 2 | Test lock, timing and file integrity | PASS | 4 unforced uses, one per predictor. Times in UTC on 2026-12-18 from completion markers and logs. Tuning finished 01:44:06, evaluation logged 01:51:30–01:51:31, completed 01:51:39, explanations 08:30:01–08:30:34. All 15 checkpoints predate evaluation. 25 SHA-256 digests matched at explanation start, finish and audit, including all evaluation files and the test log. The test report matches commit c2a7585. |
| 3 | Signed geometry and tests | PASS | Header spacing converts both axes to millimetres before fitting. Tilt is positive with the front lower. S1 minus L1 reproduced 152 saved angles and agreed with the geometry reports and Methods. 9 geometry tests and 74/74 suite tests passed. |
| 4 | Image and target scaling | PASS | Per-slice clipping and fixed ImageNet constants use no cohort estimates. 54/54 checkpoint and metrics pairs matched training-only means and population SDs, including shuffled labels, refits and smoke runs. Search trials use the same fold training function. |
| 5 | Augmentation and visibility | PASS | Training only, frozen features exempt. Translation ±3%, uniform zoom ±5%, intensity variation ±10%. The spatial matrix excludes rotation, reflection and shear. 1,840/1,840 draws kept L1 and the fitted S1 points visible. Minimum clearance 12.19 mm. |
| 6 | Shuffled-label controls | PASS | Recomputed paired MAE differences against the training mean with 95% group bootstrap intervals. resnet18 -0.4 [-1.1, 0.2]°, dino_frozen 0.8 [-0.3, 1.8]°, dino_ft2 0.8 [-0.1, 1.7]°. All intervals included zero, consistent with the CV reports. |
| 7 | Final results against saved predictions and scores | PASS | Recalculated 27 defined estimates, the undefined baseline correlation, 4 MAE intervals, 6 paired differences with intervals and 5 mean map scores with area differences. 2,000 group draws. MAE with 95% intervals — train_mean 7.4 [4.7, 10.7]°, resnet18 5.2 [3.2, 7.6]°, dino_frozen 6.1 [4.1, 8.5]°, dino_ft2 6.4 [4.4, 9.0]°. |
| 8 | Clean package build | PASS | Ran python -m lordosis.report with no output folder, using saved inputs and the local figure archive in an isolated working directory. Exit 0. 143/143 package files matched byte for byte, excluding this later audit. |
| 9 | Tracked files and privacy | PASS | git ls-files returned 198 paths. Screened file types, private paths, text for 173 folder names and UID patterns, and 86 figure files against the public catalogue and archive. 0 flags. Only the synthetic schematic contained an embedded PDF image. |
| 10 | TRIPOD+AI coverage and team list | PASS | 52 items checked against the required sequence through 27c. All 18 team rows listed at the top in order. Item IDs and statuses agree in both table exports. |
