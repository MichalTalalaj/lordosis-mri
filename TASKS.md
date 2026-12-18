# TASKS.md
 
One task per session (see AGENTS.md). Status: `todo` / `done` / `blocked`.
Order: T00 → T01 → T02 → T03 → (T04) → T05 → T06 → T07 → T08 → T09 → T10 → T11 → T12 → T13 → T14 → T15.
Each report in `reports/` must end with `## Verification` (AGENTS.md, safety rails).
TRIPOD+AI item numbers are given as [TRIPOD x] so T14 knows where each output belongs.
**Already-implemented tasks:** if code and outputs for a task already exist in the repo (T00–T03 were run once before; see `git log` and `reports/`), don't rewrite from scratch. Verify the existing work against the spec below, fix gaps or rule changes, rerun its checks, and fill in its Notes.
**Long runs (T08–T13), team decisions 17 Dec 2026:**
- **Resumable after Ctrl+C:** `cv` skips folds whose final metrics file already exists (`--restart` to redo them); Optuna studies resume from their SQLite storage; every run writes a `DONE` marker last, so partial outputs are never mistaken for finished ones.
- **Visible progress:** every long run prints one line per epoch (fold k/5, epoch, train MAE, val MAE, elapsed, ETA) and one line per Optuna trial (trial n/N, MAE, best so far, ETA for the study), both to the console and to its log file in `runs/logs/`.
- **Realistic ETA:** every RUN_REQUIRED status gives `eta_minutes` measured from the smoke test.
 
---
 
## T00 — Scaffold and environment
Status: done
**Context:** the repo already has `AGENTS.md`, `TASKS.md`, `DATASET_REPORT.md` and a starter `.gitignore`. Extend the `.gitignore`, don't replace it.
**Do:**
- `pyproject.toml` (package `lordosis`, src layout). Deps: torch, torchvision, numpy, scipy, scikit-image, scikit-learn, nibabel, pydicom, pandas, matplotlib, pyyaml, transformers, optuna, tqdm; dev: pytest, ruff. PyTorch CUDA 12.8+ index (Windows).
- `.gitignore`: `cache/`, `runs/`, `configs/paths.yaml`, `reports/final/figures/mri/`, `.venv/`, `*.nii.gz`, `*.dcm`, the raw dataset folder.
- `config.py` (data root from env var, then `configs/paths.yaml`) and `configs/paths.example.yaml`.
- `env_check.py`: Python/torch versions, CUDA, GPU name, data root found, number of subject folders.
- README: setup on Windows with uv (PowerShell commands), how to set `LORDOSIS_DATA_ROOT`, how to run tests.
**Checks:** `uv run python -m lordosis.env_check` shows the GPU and the data root; `uv run pytest` passes; `git status` lists no data files.
**Notes:**
- Verified the existing Windows uv scaffold, CUDA wheel sources, ignore rules, README and environment/YAML configuration. Added a reproducible [environment report](reports/T00_environment.md) backed by ignored `cache/env_check.json`.
- Default user cache and temporary directories denied access. Used session settings `UV_CACHE_DIR=.uv-cache` and `TMPDIR` set to the absolute path of the repository’s `cache/` directory.
- Ran `uv run python -m lordosis.env_check`, `uv run pytest`, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run python -m lordosis.env_report` and `git status --short -uall`.
- NVIDIA GeForce RTX 5070, CUDA 12.8, available: True. 173 subject folders. Tests: 41 passed.
 
---
 
## T01 — Manifest, subject groups and metadata (data filtering, step 1)
Status: done
**Outputs:** `cache/manifest.csv` (gitignored); `reports/T01_manifest.md`.
**Columns:** alias, subject_folder, image_path, mask_path, shape, spacing_ap_mm, spacing_si_mm, spacing_lr_mm, n_slices, image_hash, duplicate_of, subject_group, age, sex, manufacturer, model, field_strength_T, study_year, weighting (T2 / unknown), usable, exclude_reason.
**Rules:**
- Sagittal only. `usable` = image and mask both present, not a duplicate.
- Duplicates = identical image array + affine hash. Keep the lower alias (P047 → duplicate_of P036).
- `subject_group`: union-find over shared PatientID, shared StudyInstanceUID and identical hash. Don't merge on a PatientID that is an anonymisation placeholder. Check whether the 9-folder shared ID matches the "anonymized" manufacturer folders, and print the evidence.
- Metadata comes from the sagittal DICOM headers. Implausible values (e.g. field strength 10000 T, conflicting age/sex) become missing, and the report lists how many.
**Report [TRIPOD 5a, 5b, 6b, 11, 20a]:** counts at each filtering step (folders → sagittal present → mask present → non-duplicate), every exclusion with its reason, study year range, missingness per metadata field, group sizes and why each merge happened.
**Checks:** P036/P047 in one group; the alias mapping is stable on rerun; the counts add up at every step.
**Notes:**
- Rebuilt the existing private manifest and [alias-only report](reports/T01_manifest.md). Added malformed field strength handling, stronger duplicate checks and a conflicting-header test. Removed lint from verification.
- Reverified the existing working tree with the commands below. PowerShell could not initialize due to registry permissions, so the rerun used cmd.exe. Compared the regenerated report with the saved copy using `fc /b reports\T01_manifest.md cache\t01_report_compare.md`. The files were identical. Pydicom warned about overlong study identifiers, which were compared in full.
- Used the T00 cache settings and `PYTHONUTF8=1`. Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run python -m lordosis.manifest`, `uv run pytest`, `uv run python -m lordosis.manifest_report --verify` and `git status --short -uall`. Regenerate from saved outputs with `uv run python -m lordosis.manifest_report`.
- 173 folders → 169 images → 161 pairs → 160 usable. All 173 aliases stable, 172 groups, P047 duplicates P036. The 9 shared placeholder records exactly match anonymized manufacturers and remain separate. Their weighting is unknown. No implausible field strength appeared in sagittal headers. All 42 tests passed.
 
---
 
## T02 — Geometry utilities and tests
Status: done
**Do (`geometry.py`):** pixel → mm conversion; total-least-squares (PCA) line fit in mm; endplate tilt and the signed LL formula from AGENTS.md; boundary pixels of component A touching component B (dilation by k px), with a fallback to A's superior boundary; trimming to the central 80% of the endplate.
**Tests (synthetic masks):**
- Known tilts recovered within 1° (e.g. L1 −5°, S1 +40° → LL 45°).
- Same recovery under anisotropic spacing (0.5 × 0.9 mm).
- A kyphotic configuration gives a negative LL.
- Jagged/noisy boundaries stay within 2°.
- Rotating the whole synthetic image by ±15° leaves LL unchanged within 1°.
**Checks:** all tests pass; the report shows a table of synthetic cases (true vs recovered).
**Notes:**
- Verified the existing mm conversion, PCA line fit, signed tilts and LL, contact radius, superior fallback and central trimming. No geometry or test changes were needed. The [synthetic report](reports/T02_geometry.md) retained the same measurements and updated the full suite count from 16 to 42 passed.
- All 6 synthetic cases passed. Reference and unequal spacing both recovered 45.0°, kyphosis gave −30.0°, and jagged edges gave 44.9°. Maximum LL error was 0.2° and maximum change after rotation was 0.1°.
- Used cmd.exe with the T01 cache and UTF-8 settings after PowerShell registry and default uv cache access errors. Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest` and `uv run python -m lordosis.geometry_report --verify`.
- Ran `copy /y reports\T02_geometry.md runs\t02_compare.md`, regenerated from saved JSON with `uv run python -m lordosis.geometry_report` and confirmed identical bytes with `fc /b reports\T02_geometry.md runs\t02_compare.md`. Checked `git status --short -uall`.
 
---
 
## T03 — Ground truth from mask geometry (data filtering, step 2)
Status: done
**Goal:** one reference LL per usable volume, computed automatically from the masks, with automatic exclusion of volumes where the geometry is unreliable. **No manual annotation.**
**Outputs:** `cache/labels_auto.csv`; `cache/qc/<alias>.png` + `cache/qc/index.html` (contact sheet, flagged first); `reports/T03_ground_truth.md`.
**Algorithm:**
1. **Slice:** among the central ±3 slices, the one with the largest class-3 (canal) area; on a tie, nearest the centre; if no canal, the largest foreground. Also compute LL on slice ±1. **Fallback** (team decision 17 Dec 2026): if the chain breaks on the selected slice, try the other slices within the central ±3 and use one where the chain is complete (largest canal area first, then nearest the centre). All flags, including slice_unstable, still apply. Report how many volumes were recovered this way and list them.
2. **Components** of class 1 (bone) and class 2 (disc) on that slice: 8-connected, drop those under 20 mm², ordered by superior–inferior centroid.
3. **Anchor on the discs, not the lowest bone component.** The L5/S1 disc is the lowest disc with bone directly above and below, where the bone below is sacrum-like (area ≥ 0.8 × median bone area). S1 = the bone below it. Walk upward bone/disc/bone: L5 … L1 (L1 = 5th bone above S1), requiring a disc between each pair. If the chain breaks, exclude the volume. Don't guess.
4. **Endplates:** S1 superior endplate = S1 boundary touching the L5/S1 disc. L1 superior endplate = L1 boundary touching the T12/L1 disc (fallback: L1's superior boundary). Use the T02 functions.
5. **Automatic exclusion flags:** chain_broken, s1_not_sacrum_like, high_residual (endplate fit RMS > 1.5 mm), slice_unstable (|LL − LL on slice ±1| > 5°), out_of_range (LL < 0° or > 90°), truncated_at_border (any boundary pixel used for the L1 or S1 superior-endplate fit lies within 2 px of an image edge, i.e. the endplate itself is cut off by the field of view; team decision 17 Dec 2026 after P173. The rest of the bone may touch the border: the sacrum normally extends to the bottom edge, and that is not a reason to exclude), merged_bone (any bone between L1 and L5 has a superior–inferior height > 1.5 × the median height of the other L1–L5 bones, or has a disc-class fragment lying inside its vertical extent: suggests two vertebrae merged in the mask and a wrong level count; team decision 17 Dec 2026 after P003; list every volume this flag catches in the report). Any flag → `included = false` with a reason. Thresholds live in a config and are printed in the report.
**QC image:** slice with mask contours, components labelled T12 / L1…L5 / S1, extended endplate lines, LL value, flags. Contact sheet: thumbnails in a grid, flagged ones first, sortable by LL.
**Report [TRIPOD 7, 8a, 11, 20a]:** a plain-language description of how the angle is measured (with one schematic figure using a synthetic mask, no patient data, saved via `plotting.py`); counts excluded per flag; LL distribution (histogram) of included volumes; how many volumes changed level compared with the old "lowest bone = S1" rule; stated limitation: reference = mask-derived geometry, not a radiologist's measurement.
**Checks:** every usable volume has a row and a PNG; included LL values are all finite; the T02 tests still pass; neighbouring-slice agreement is summarised (median |Δ|).
**Notes:**
- Continued the existing T03 implementation. Added ranked fallback for incomplete chains, both merged-bone criteria, synthetic tests and mask audits. Regenerated the private CSV and QC gallery, [report](reports/T03_ground_truth.md), schematic and histogram. Removed PDF creation timestamps for reproducible figures.
- Measured 152 of 160 usable scans, retained 115 with median LL 46.0°, excluded 45. The fallback found a chain for P096 but both neighbours failed, fit error was high and LL was out of range. The merged-bone flag caught P003, P053, P072, P092, P093. This removed P003, P072 from the previous 117 retained scans. Compared with `cache/t03_before_fallback.csv`, all 159 unchanged slices had identical measurements.
- All 47 tests passed including 9 geometry tests. Slice selection agreed for all 160 scans and the mask audit reproduced all 304 fit margins. SHA-256 hashes of the report, catalogue and figures matched after regeneration.
- Used cmd.exe after PowerShell registry access failed, with `UV_CACHE_DIR=.uv-cache`, `TMPDIR=%CD%\cache`, `MPLCONFIGDIR=%CD%\cache\mpl` and `PYTHONUTF8=1`. Ran `uv run pytest tests/test_labels.py -q --tb=short`, `uv run python -m lordosis.labels`, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest`, `uv run python -m lordosis.labels_report --verify`, `uv run python -m lordosis.labels_report`, `fc /b runs\t03_before.txt runs\t03_after.txt`, `git diff --check` and `git status --short -uall`.
 
---
 
## T04 — HUMAN (optional): angle sanity check
Status: done
**Codex prepares only:** `cache/qc/review.csv` (alias, LL, flags, included, verdict, note) and a short instruction in `reports/T04_review_howto.md`: open `cache/qc/index.html`, look at whether the lines sit on the L1 and S1 top endplates, and write `exclude` + a reason if not.
**Rules:** the verdict can **only exclude** a volume, never change an angle. A blank verdict = keep. The pipeline must work whether or not this is done. T05 reads the file if it exists and reports how many were checked and excluded [TRIPOD 8b, 8c].
**Notes:**
 
---
 
## T05 — Final dataset, train/test split and CV folds
Status: done
**Outputs:** `cache/dataset_final.csv`; `splits/splits.csv` (alias, subject_group, split, fold); `reports/T05_splits.md`; `reports/final/tables/` characteristics tables.
**Rules:**
- Final set = T03 `included` minus T04 `exclude` verdicts.
- **Test hold-out: 20% of subject groups**, stratified by LL quintile, seed 42. **The remaining 80% = development set**, split into **5 cross-validation folds** by subject group (StratifiedGroupKFold on LL bins, seed 42).
- `splits.csv` is frozen after this task. Tests assert: no group in two splits/folds; every included alias appears exactly once; test aliases never have a fold.
**Report [TRIPOD 10, 12a, 20a, 20b, 20c, 21]:**
- Participant flow diagram (figure): folders → sagittal → mask → non-duplicate → valid geometry → after human check → development (per fold) / test, with n and exclusion reasons at every arrow.
- Characteristics table, overall / development / test: n, age (median, IQR, missing), sex, scanner/manufacturer, field strength, study years, LL (mean, SD, range). Plus a comparison of LL distributions, development vs test (overlaid histogram).
- Sample-size statement: no formal calculation; all available data used; `**[TEAM TO FILL: any justification required by the course]**`.
**Notes:**
- Built the final cohort, frozen assignments, leakage checks, flow and angle figures, and characteristics tables. Reproduce with `uv run python -m lordosis.splits`. Existing assignments are checked and never overwritten.
- No optional review file. All 115 eligible groups retained, 92 development (19, 18, 19, 18, 18) and 23 test. Test median age was 43 versus 58 in development and the only 3 T scan fell in test. Stratification used LL quintiles only.
- Ran `uv run ruff format .`, `uv run ruff check --fix .` and `uv run pytest -q --tb=line` with TMPDIR set to the project cache because the default pytest temporary directory was inaccessible. All 50 tests passed.
 
---
 
## T06 — Preprocessing and Dataset (light augmentation)
Status: done
**Do:**
- Take `slice_idx` from the final dataset. Resample in-plane to isotropic 0.8 mm (bilinear). Pad/crop around the image centre to a fixed FOV of 280 × 280 mm (configurable). No mask-based cropping (masks aren't available to a model in practice).
- Per-slice percentile clip (p0.5–p99.5) → [0, 1]. Cache as float16 `.npy` in `cache/slices/`.
- `Dataset`: resize to the model input (ResNet 448, DINOv2 518), grayscale → 3 identical channels, ImageNet mean/std normalisation; returns (image, LL, alias).
- **Augmentation: light, and training folds only.** Config `augment: none | light`, default `light`: brightness/contrast ±10%, gamma 0.9–1.1, translation ±3%, isotropic scale 0.95–1.05. **No rotation, flips, shear, elastic deformation, anisotropic scaling or random cropping.**
- Save a grid of 16 augmented training samples to `reports/final/figures/mri/T06_augmentation.png`.
**Checks:**
- Visibility: for every development volume, 20 random light augmentations are applied to the image and its mask together, and **all L1 pixels and all S1 superior-endplate pixels (the points used for the S1 fit in T03) must stay inside the frame** (team decision 17 Dec 2026: the rest of the sacrum may be cut off, as in T03; keep the 280 mm FOV). Report the % passing; it must be 100%, otherwise reduce translation/scale and say so.
- Shapes/dtypes correct; no augmentation on validation/test; a synthetic two-endplate image keeps its angle (±1°) through resampling + augmentation.
**Report [TRIPOD 7, 9a, 9b, 12b]:** predictor definition (one mid-sagittal T2 slice, how it is chosen, resampling, FOV, intensity scaling, 3-channel replication), the augmentation settings, and the reason they're light.
**Notes:**
- Completed [preprocessing and visibility verification](reports/T06_preprocessing.md), float16 development cache, fold-aware LordosisDataset and private PNG/PDF grid. The team resolved the earlier whole-sacrum preflight below by specifying the fitted S1 points. T03 now exposes its existing fit pixels for QC. All 92 reference angles reproduced without changes to the fit.
- All 1,840 paired draws passed on 92 development slices. Kept 280 mm and the full light settings. Minimum observed clearance was 12.19 mm and maximum synthetic angle error was 0.029°. Test behaviour used synthetic fixtures only.
- Used cmd.exe and the T03 cache settings below. Ran `uv run ruff check --fix --unsafe-fixes --select C408 src/lordosis/preprocess_audit.py tests/test_preprocess.py`, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --junitxml=runs/t06_tests.xml` (55 passed), then `uv run python -m lordosis.preprocess_audit --verify`. Rebuild report and grid with `uv run python -m lordosis.preprocess_audit`.
- Earlier whole-sacrum preflight showed clipping in P011, P054 and P132. Lower sacral clipping is allowed under the updated check.
- Used cmd.exe with T03 cache settings. Ran `uv run ruff check --fix --unsafe-fixes src/lordosis/preprocess_audit.py`, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q --junitxml=runs/t06_tests.xml` (50 passed), and `uv run python -m lordosis.preprocess_audit --verify`. Regenerate from saved outputs with `uv run python -m lordosis.preprocess_audit`.
 
---
 
## T07 — Metrics, plotting style and evaluation tools
Status: done
**Do:**
- `metrics.py`: MAE, RMSE, bias, SD of diff, LoA, Pearson r; bootstrap 95% CIs resampled by subject group (2000 resamples, seed 42); paired bootstrap for the MAE difference between two models.
- `plotting.py`: the single style from AGENTS.md, a fixed model→colour map, and helpers: Bland–Altman, predicted vs reference scatter with identity line, residual vs reference LL, CV fold boxplot, training curves, flow diagram, characteristics histogram.
- `evaluate.py`: predictions.csv → metrics.json + standard plots.
- Train-mean baseline: out-of-fold predictions on the development set.
**Checks:** metrics tests against hand-computed toy numbers; a bootstrap CI test on a known distribution; the test-lock logic is unit-tested (refuses a second use without `--force`).
**Notes:**
- Added regression metrics, patient-group percentile intervals, paired MAE differences (first minus second), development evaluation, shared plot helpers and a Windows-locked test-use logger. Tested access controls with a temporary log only. Final inference remains T12.
- Run `uv run python -m lordosis.evaluate` for the baseline in `runs/T07/`. For a model, pass `--predictions runs/resnet18/predictions.csv --model resnet18` (example). Supply alias, fold and pred in degrees for every development volume. References and groups come from the frozen development cohort. Model keys also include dino_frozen and dino_ft2.
- Used cmd.exe with the T03 cache settings after PowerShell registry access failed. Ran `uv run ruff check --fix --unsafe-fixes --select C408 tests/test_metrics.py`, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --junitxml=runs/t07_tests.xml` (60 passed). Rebuild `reports/T07_metrics.md` from saved results with `uv run python -m lordosis.metrics_report`.
- All 92 out-of-fold predictions matched independently calculated training means across 5 folds. MAE 6.9° (95% CI 5.8° to 8.0°, 2000 group draws, seed 42). Within-fold correlation is undefined for a constant predictor. Pooled r of -0.09 reflects fold differences.
 
---
 
## T08 — Cross-validation engine + ResNet-18
Status: done
**Do:**
- `cv.py`: trains one model config on the 5 folds (train on 4, validate on 1). Saves out-of-fold (OOF) predictions for the whole development set, per-fold metrics, per-epoch logs and the best checkpoint per fold. Runs the leak-guard assertions first. Never loads test aliases.
- ResNet-18 (torchvision ImageNet weights), `fc` → `Linear(512, 1)`. Targets standardised with the training-fold mean/SD. Defaults: SmoothL1, AdamW (backbone 1e-4, head 1e-3, wd 1e-4), cosine schedule, at most 60 epochs, early stopping on fold-val MAE (patience 12), batch 16, AMP, input 448, light augmentation.
**Sanity checks (must be in the report):**
1. **Shuffled-label check:** the same CV with LL values shuffled across patients must do no better than the mean baseline. If it clearly beats it, something is leaking: stop.
2. **Overfitting check:** train vs validation MAE per fold.
3. OOF MAE vs the mean baseline.
**Report:** `reports/T08_resnet_cv.md` with the CV table (per fold + mean ± SD), the fold boxplot, training curves, OOF Bland–Altman.
**Notes:**
- Implemented ResNet training and resumable CV. One invocation runs original and patient-permuted labels under `runs/resnet18/{original,shuffled}/`. Each uses its own training-fold means and population SDs. The leakage alarm triggers if the paired group bootstrap interval for shuffled MAE minus its training-mean MAE lies entirely below zero.
- Used cmd.exe with T03 cache settings because PowerShell registry access failed. Ran `uv run python -m lordosis.cv --config configs/resnet18.yaml --smoke --restart` twice, reducing the initial AMP scale after a skipped update. Both conditions then completed 2 updates on 16 training and 5 validation images each. Verified restored MAEs, disjoint aliases and scaling from saved CSV/JSON. Repeated without `--restart` to verify skipping completed folds.
- Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --junitxml=runs/t08_tests.xml` (62 passed) and `git status --short -uall`. Full command `uv run python -m lordosis.cv --config configs/resnet18.yaml`.
- The full run took 200.5 s. All 207 epoch entries in `runs/logs/T08_cv_20261217_204431.log` matched the fold CSVs. Verified 10 checkpoints and reproduced fold and pooled scores for 92 development patients. MAE was 5.0° versus 6.9° for the training mean. Validation exceeded clean training MAE by 3.2° on average. Shuffled MAE was slightly lower than its baseline but the paired difference interval included zero (−1.1° to 0.2°).
- Repeated the test and Ruff commands above, then ran `uv run python -m lordosis.cv_report` (report and 7 PNG/PDF pairs), `git diff --check` and `git status --short -uall`.
 
---
 
## T09 — DINOv2 ViT-B/14, frozen
Status: done
**Do:** Hugging Face `facebook/dinov2-base`, frozen. Feed 518 × 518 tensors directly (**don't use the default image processor**, which crops to 224). Patch tokens `last_hidden_state[:, 1:]` → 37 × 37 × 768 (CLS token discarded). Head: Conv3×3 768→256 + BN + ReLU → Conv3×3 256→128 stride 2 + BN + ReLU → global average pool → dropout → Linear → 1.
Because the backbone is frozen, **cache the patch features once per image (no augmentation)** to make CV and tuning fast. State in the report that this model is trained without augmentation, and why.
**Same CV protocol, sanity checks and report structure as T08** → `reports/T09_dino_frozen_cv.md`, plus VRAM use and time per epoch.
**Notes:**
- Implemented the frozen backbone, slice- and revision-specific float32 cache and convolutional head in the shared CV engine. Used the PyTorch default dropout probability of 0.5. Only head parameters enter AdamW and checkpoints. No augmentation because each image has one fixed grid.
- Used cmd.exe with T03 settings plus `HF_HOME=%CD%\cache\hf`, `HF_HUB_DISABLE_XET=1` and `HF_HUB_DOWNLOAD_TIMEOUT=90` after Xet failed. Ran `uv run python -m lordosis.cv --config configs/dino_frozen.yaml --smoke --restart` twice. First pass created 21 grids (392.3 MiB peak allocated during extraction, summary copied to `runs/t09_first.json`). Second pass reused all 21. Checked saved memberships, training scales and restored validation MAEs for both conditions, each with 16 training and 5 validation images and 2 optimizer updates.
- Ran `uv run ruff check tests/test_dino.py --unsafe-fixes --fix` for two dictionary literals, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --junitxml=runs/t09_tests.xml` (64 passed), `git diff --check` and `git status --short -uall`.
- Pipeline ran `uv run python -m lordosis.cv --config configs/dino_frozen.yaml` in 47.1 s. Compared all 233 epoch records in `runs/logs/T09_cv_20261217_205455.log` with the CSVs. All matched despite PowerShell printing NativeCommandError alongside weight-loading progress. Verified 10 checkpoints and 92 grids (71 created, 21 reused). Peak allocation was 392.3 MiB during extraction and 206.5 MiB during head training. Original-label epochs averaged 0.185 s including a 13.76 s first epoch.
- Extended the CV report generator and ran `uv run python -m lordosis.cv_report --model dino_frozen` twice, adding context for rounding and timing. Repeated the pytest, Ruff format/check and git checks above. Generated 7 PNG/PDF pairs. OOF MAE was 5.8° versus 6.9° across 92 patients. The paired interval barely excluded zero before rounding. The mean validation gap was 3.3°. Shuffled MAE was 7.7° versus 7.0°, with no leakage alarm.
 
---
 
## T10 — DINOv2 ViT-B/14, last 2 blocks fine-tuned
Status: done
**Do:** same model as T09, but the last 2 transformer blocks (+ final layer norm) are trainable (lr 1e-5), head lr 1e-3, light augmentation, on-the-fly (no feature cache). Gradient checkpointing if VRAM requires it.
**Same CV protocol, sanity checks and report structure as T08** → `reports/T10_dino_ft2_cv.md`.
**Notes:**
- Added on-the-fly fine-tuning, optimizer coverage tests and checkpoint verification in the shared CV report. Kept T09's pinned revision and dropout. Batch 16 fit without gradient checkpointing.
- Used cmd.exe with the T03 settings and `HF_HOME=%CD%\cache\hf`. Ran `uv run python -m lordosis.cv --config configs/dino_ft2.yaml --smoke --restart`. Both conditions used 16 training and 5 validation images and completed 2 updates each. Peak GPU allocation was 2205.0 MiB. Checked saved memberships, training scales and restored MAEs. All 38 trainable backbone tensors changed in each checkpoint and every frozen tensor matched the pretrained weights.
- Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --junitxml=runs/t10_tests.xml` (65 passed), `git diff --check` and `git status --short -uall`. Repeated after the full run.
- Pipeline ran `uv run python -m lordosis.cv --config configs/dino_ft2.yaml` in 15804.2 s including Hugging Face rate-limit waits. All 219 epoch entries in `runs/logs/T10_cv_20261217_210147.log` matched the fold CSVs.
- The initial provenance check caught different commits during training. Verified with `git log --name-only --oneline ee526ca..6bd6689` that only T11 planning notes changed. Updated the report generator to verify ancestry and allow only TASKS.md changes between differing revisions. With the same settings plus `HF_HUB_OFFLINE=1`, reran `uv run python -m lordosis.cv_report --model dino_ft2`. Verified 10 checkpoints and exported 7 PNG/PDF pairs.
- Across 92 development patients MAE was 5.5° versus 6.9° for the training mean. Validation exceeded clean training MAE by 3.1° on average. Shuffled MAE was 7.8° versus 7.0° with no leakage alarm.
 
---
 
## T11 — Hyperparameter tuning with Optuna (development set only)
Status: done
**Do:**
- `tune.py`: an Optuna study per model. **Objective = mean 5-fold CV validation MAE on the development set.** TPE sampler (seed 42) + median pruner, SQLite storage in `runs/optuna/` so it can resume.
- Budgets (configurable): ResNet 25 trials, DINO-frozen 100 trials (cached features), DINO-ft2 6 trials, each also capped by `--timeout-hours` (default 4 per model); stops at whichever comes first. More trials can be added later by resuming the same study.
- Before tuning, profile one epoch of ResNet and DINO-ft2: time waiting for data vs GPU compute, and GPU utilisation (nvidia-smi). If data loading dominates, speed it up without changing results: DataLoader num_workers 2–4 with persistent workers (keep the `__main__` guard), pin_memory, and/or cache slices already resized to each model's input size. Augmentation settings must stay identical. Report seconds per epoch before and after.
- Never contact Hugging Face during runs: set `HF_HUB_OFFLINE=1` inside the code before importing transformers and load DINOv2 with `local_files_only=True` (weights are already cached). The online check for optional kernels hits HTTP 429 rate limits and costs ~4 min per model load. Load the backbone weights once per process and reuse them across folds/trials where possible.
- DINO-frozen also searches which backbone features to use: last layer, 4th-from-last, 8th-from-last, or the mean of the last 4 layers (team decision 17 Dec 2026). Cache each option once (patch tokens only, CLS dropped) and report the best layer and the CV MAE for each option in `reports/T11_tuning.md`.
- Small search spaces only: learning rate(s), weight decay, dropout, head width (DINO), loss (SmoothL1 beta / MSE), batch size. Augmentation is **not** tuned (fixed light).
- Write the best config for each model to `configs/final/<model>.yaml` and rerun CV with it to produce final OOF predictions.
**Report [TRIPOD 12c, 21]:** `reports/T11_tuning.md` with the search space table, number of trials, best values, an optimisation history plot, and default vs tuned CV MAE. Note: CV scores used for tuning are optimistic, and the honest estimate is the test set (T12).
**Checks:** the test set is never loaded (assert); `configs/final/` exists for all 3 models.
**Notes:**
- Implemented resumable SQLite studies, fold-level pruning, offline weight reuse, frozen feature selection and a separate winning CV refit under `runs/optuna/<model>/oof`. Kept the T09 no-augmentation exception for cached grids. Smoke outputs stay under `runs/optuna_smoke`.
- Ran `uv run python -m lordosis.tune --model resnet18 --smoke`, `uv run python -m lordosis.tune --model dino_frozen --smoke` and `uv run python -m lordosis.tune --model dino_ft2 --smoke`. Used cmd.exe with T03 settings except `UV_CACHE_DIR=cache\uv`, plus `UV_OFFLINE=1` and `HF_HOME=%CD%\cache\hf`. Ran `uv run python runs/t11_verify.py` (local audit), `uv run pytest --tb=short -q`, `uv run ruff format .`, `uv run ruff check --fix .` and `git diff --check`.
- Verified 6 completed trials, 3 refits, 16 train and 5 validation aliases per smoke fold, 84 valid cached grids and SQLite reuse. Compared warmed epochs on the full first development fold. Isolated ResNet timing fell from 0.79 to 0.68 s with identical errors. DINO-ft2 took 1.72 s and compute dominated, so kept its loader. DINO-ft2 smoke refit MAE differed from the winning trial by less than 0.001°. Full studies, final configs and report pending. First request is `uv run python -m lordosis.tune --model resnet18`.
- Pipeline finished `uv run python -m lordosis.tune --model resnet18`. Ran `uv run python runs/t11_full_check.py resnet18` (local audit), `uv run ruff format .`, `uv run ruff check --fix .` and `git diff --check`. Verified 17 complete and 8 pruned trials. Trial 23 and refit both scored 4.0° mean fold MAE across 92 development aliases. Frozen DINO next, then DINO-ft2 and the combined report.
- Pipeline finished `uv run python -m lordosis.tune --model dino_frozen`. Ran `uv run python runs/t11_full_check.py dino_frozen`, `uv run ruff format .`, `uv run ruff check --fix .` and `git diff --check`. Verified 51 complete and 49 pruned trials across 304 fold results. Trial 76 used the eighth-from-last layer and matched the refit at 5.0° mean fold MAE across 92 development groups. Next run is `uv run python -m lordosis.tune --model dino_ft2`, followed by the combined report.
- Pipeline finished `uv run python -m lordosis.tune --model dino_ft2`. Ran `uv run python runs/t11_full_check.py dino_ft2`. Trial 2 scored 5.6° and the refit scored 5.5°, matching the rounded default. Verified 5 completed trials and 1 pruned. The log ends during the last fold, but both completion markers, all checkpoints and all predictions are present.
- Added `uv run python -m lordosis.tune_report` to audit all studies and regenerate the report and optimisation history. Verified 131 trials, 424 fold results, 3 winning YAMLs and 92 predictions per refit. Ran `uv run pytest --tb=short -q` (67 passed), `uv run ruff format .`, `uv run ruff check --fix .` and `git diff --check`.
 
---
 
## T12 — Final test evaluation (single use of the test set)
Status: done
**Do:**
- For each model, the final predictor = **the average of its 5 tuned fold models (ensemble)**. No retraining on test, nothing changes after looking at test.
- `uv run python -m lordosis.evaluate --final` for: mean baseline, ResNet-18, DINO-frozen, DINO-ft2. This writes the test-lock log.
- Outputs: test predictions.csv per model, metrics with 95% bootstrap CIs, paired MAE differences between models (with CIs), and subgroup metrics by sex and age band (< 40, 40–60, > 60, adjusted if a band has < 5 patients; report n per band; CIs will be wide). Plus a metrics table for the main scanner vs others if n allows; otherwise say so.
**Figures:** per model, Bland–Altman, predicted vs reference scatter, residual vs reference LL; one combined MAE-with-CI bar/dot plot of all models.
**Report [TRIPOD 12e, 12g, 23a, 23b, 14]:** `reports/T12_test_results.md`.
**Checks:** `runs/TEST_USED.jsonl` has exactly one entry per model; the test aliases evaluated match `splits.csv` exactly.
**Notes:**
- Prepared locked inference and group bootstrap summaries. Used cmd.exe with the T11 smoke settings and `HF_HUB_OFFLINE=1`. Ran `uv run python -m lordosis.evaluate --smoke` on the first 8 validation images of fold 0. All 3 predictors reproduced saved predictions exactly. Preflight checked training membership and scaling for all 15 refit checkpoints.
- Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q --tb=short -o junit_family=legacy --junitxml=runs/T12_tests.xml` and `git diff --check`. All 69 tests passed.
- Before test access, set the scanner comparison minimum to 5 groups per side, excluding missing scanner names. Merge sparse age bands with the adjacent band, preserving the larger outer band where possible. Count missing values separately.
- Pipeline ran `uv run python -m lordosis.evaluate --final` once. PowerShell labelled weight-loading progress NativeCommandError, but the DONE marker was present and all saved results reproduced. Verified one unforced entry per predictor and exact coverage of 23 test groups.
- Repeated the checks above with the same environment and ran `uv run python -m lordosis.final_report` to regenerate the report and 13 PNG/PDF figure pairs from saved outputs. The report uses the pytest XML above. No repeat inference.
- Test MAE was 5.2° for ResNet-18, 6.1° for frozen DINO, 6.4° for fine-tuned DINO and 7.4° for the training mean. All 21 known scanners were Ingenia with 2 missing, so no scanner comparison was possible.
 
---
 
## T13 — Interpretability
Status: done
**Do:**
- Authorised explanation-only test access (see AGENTS.md safety rail 4 exception): choose the lowest/median/highest-error cases from the saved T12 test predictions, load the frozen T12 checkpoints read-only, log every access to `runs/TEST_EXPLAIN.jsonl`, and do not recompute or alter any T12 metric.
- ResNet-18: Grad-CAM on `layer4`. DINOv2 (both): last-layer CLS→patch attention averaged over heads (`attn_implementation="eager"`) and Grad-CAM on the head's first conv.
- Use **test images with fold ensembles**: 4 lowest-error, 4 median-error and 4 highest-error cases per model, the same cases across models where possible. Panels go to `reports/final/figures/mri/`.
- **Objective score (uses masks only for evaluation):** fraction of saliency mass inside the L1 and S1 bone regions (dilated 5 mm) vs their share of the image area. Report it per model (mean, CI) on all test images.
**Report [TRIPOD 12e, 25]:** `reports/T13_interpretability.md`: what each method shows, the score table, and an honest plain-language reading (attention maps are suggestive, not proof).
**Notes:**
- Added explanation-only inference and a [regenerable report](reports/T13_interpretability.md). Used cmd.exe with local cache, temporary and offline settings as in T12. Ran `uv run python -m lordosis.explain --smoke` on 3 development images and fold 0, then `uv run python -m lordosis.explain --explain` once with output in `runs/logs/T13_explain.log`.
- T12 stored configuration hashes only. Checked configuration hashes, refit membership, scaling and checkpoint modification times. Logged the pass start and end to TEST_EXPLAIN.jsonl. SHA-256 matched across 25 files including all 15 checkpoints and T12 outputs. No repeat test evaluation.
- Scored 115 maps on 23 groups. Grad-CAM mass averaged 24.1% for ResNet, 2.9% for frozen DINO and 8.3% for fine-tuned DINO against 3.8% area. Frozen DINO's last attention layer is downstream of its selected features. Selected each model's own error ranks, using the lower central window and keeping shared cases. Exported 9 private PNG/PDF pairs.
- Ran `uv run ruff check --fix --unsafe-fixes src/lordosis/explain.py tests/test_explain.py src/lordosis/explain_report.py` for dictionary literals, `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q --tb=short -o junit_family=legacy --junitxml=runs/T13_tests.xml` (73 passed), `uv run python -m lordosis.explain_report`, `fc /b reports\T13_interpretability.md runs\T13_compare.md`, `git diff --check` and `git status --short -uall`. Use the report command alone to regenerate from saved maps.
 
---
 
## T14 — TRIPOD+AI results package for the team
Status: done
**Goal:** everything the team needs to write the report and build slides, in one clean folder, **all generated by `uv run python -m lordosis.report`**.
**Outputs in `reports/final/`:**
- `TRIPOD_AI_CHECKLIST.md`: a table with every TRIPOD+AI item (1–27c): item, what we report (1–3 sentences, filled from our outputs), where it is (file/figure/table), and a status of **DONE**, **TEAM TO FILL** (e.g. title, abstract, ethics 17, funding 18a, conflicts 18b, protocol/registration 18c–d, patient involvement 19, clinical background 3a–c, data source and setting 5a, 6a, if unknown) or **N/A + reason** (e.g. 13 class imbalance, 6c treatments, 12f/24 model updating).
- `METHODS.md`: data source/eligibility, filtering, ground-truth geometry, predictor/preprocessing, models, CV + tuning, test evaluation, metrics, interpretability: concise, in report language, with references to figures and tables.
- `RESULTS.md`: flow, characteristics, CV results, test results with CIs, model comparison, subgroups, interpretability, and limitations (single centre and mostly one scanner, supine MRI, single slice, mask-derived reference, small n, wide CIs).
- `tables/`: every table as CSV + markdown. `figures/`: every non-MRI figure (PNG + PDF). `figures/mri/`: examples for slides (gitignored).
- `FIGURES.md`: every figure with a one-line caption and a suggested slide where it fits.
- `KEY_NUMBERS.md`: one page of headline numbers (n at each stage, test MAE ± CI per model, best model) for the presenters.
**Checks:** every number in the markdown files is read from saved outputs (spot-check script comparing 10 random numbers against metrics.json); every TRIPOD item appears exactly once.
**Notes:**
Generated reports/final/ from saved task reports, evaluation metrics, configuration and prior figure exports. Keep cache/report_figures for empty-folder rebuilds including private MRI panels. See reports/T14_package.md for generated counts and test MAE. The checklist flags unconfirmed centre and positioning details. Slice selection depended on reference masks. No new evaluation or test image access.

With UV_CACHE_DIR=cache/uv and MPLCONFIGDIR set to the repo's cache/mpl, ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run pytest -q -o junit_family=legacy --basetemp=runs/t14_pytest --junitxml=runs/T14_tests.xml` and `uv run python -m lordosis.report`. The report command includes seeded numeric spot checks and checklist validation.
 
---
 
## T15 — Independent audit (fresh session, read-only)
Status: done
**Run this in a NEW Codex session** that only reads the repo and the reports. Don't fix anything without asking.
**Checklist → `reports/final/AUDIT.md` with PASS/FAIL + evidence for each:**
1. No subject group in more than one fold or split; no test alias in any training/tuning log.
2. `TEST_USED.jsonl` shows a single use per final model, after tuning finished (timestamps).  `TEST_EXPLAIN.jsonl` entries come after T12, use the same checkpoint hashes, and no T12 number changed.
3. LL sign convention and mm units are consistent across geometry, labels and reports; the T02 tests pass.
4. Normalisation/target scaling are fitted on training folds only.
5. Augmentation settings match AGENTS.md (no rotation/flip/shear); the visibility check passed.
6. The shuffled-label checks are reported and passed for all models.
7. Numbers in `reports/final/` match the underlying CSV/JSON (recompute a sample).
8. `lordosis.report` regenerates `reports/final/` from scratch without errors.
9. No raw data, MRI figures or identifiers are committed (`git ls-files` scan).
10. The TRIPOD checklist has no item missing; every TEAM TO FILL is listed at the top.
**Notes:**
- Generated the [independent audit](reports/final/AUDIT.md) from saved records and a clean, isolated package rebuild. All 10 checks and 74 tests passed. No earlier code, results, splits or logs changed. No repeat test inference.
- Found no group conflicts or held-out aliases in training or tuning records. All 54 saved fold scales matched. All 143 rebuilt files matched byte for byte. All 52 checklist items appeared once and all 18 team items were listed at the top.
- T12 recorded configuration hashes only. All 15 checkpoint files predate evaluation and all 25 digests matched at explanation start, finish and audit. This verifies stability across T13. The exact checkpoint bytes at T12 cannot be independently confirmed from that log.
- Used cmd.exe after PowerShell registry access failed. Set `UV_CACHE_DIR=cache/uv`, `TMPDIR=%CD%/cache`, `MPLCONFIGDIR=%CD%/cache/mpl`, `HF_HOME=%CD%/cache/hf` and `UV_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `PYTHONUTF8=1`. Ran `uv run ruff format --check .`, `uv run ruff check .`, `uv run ruff format .`, `uv run ruff check --fix .` and `uv run pytest -q -o junit_family=legacy --basetemp=runs/t15_pytest --junitxml=runs/T15_tests.xml`.
- Local audit helper and evidence stay under ignored `runs/` to keep the repository changes limited to this entry and the audit. Ran `uv run ruff check --fix runs/t15_audit.py`, `uv run ruff format runs/t15_audit.py`, `uv run ruff check runs/t15_audit.py` and `uv run python runs/t15_audit.py`. The last command regenerates the audit and `runs/T15_checks.json`, including `git ls-files -z` and `python -m lordosis.report` in a temporary workspace. Checked `git diff --check` and `git status --short -uall`.

---

## T16 — Presentation figures (slide-ready)
Status: done
**Goal:** make the results easy to present. **No new analysis:** read only the saved CSV/JSON outputs from T05–T13. Never load the test images, the test set or any model. The numbers must be identical to the existing tables.
**Do:**
- **Readable names everywhere** (figures, tables, KEY_NUMBERS, RESULTS, METHODS, FIGURES): `Mean baseline`, `ResNet-18`, `DINOv2 (frozen)`, `DINOv2 (fine-tuned, 2 blocks)` instead of `train_mean`, `resnet18`, `dino_frozen`, `dino_ft2`. Same fixed colour per model in every figure.
- **Slide format:** 16:9 (e.g. 13.33 × 7.5 in at 150 dpi), fonts ≥ 14 pt for labels and ≥ 18 pt for titles, no tiny multi-panel text. Save each new figure as PNG + PDF in `reports/final/figures/slides/`.
- **New figures:**
  1. `cv_comparison`: pooled out-of-fold MAE with 95% CI for every predictor, before tuning vs after tuning (dot plot), with the baseline as a reference line.
  2. `test_mae`: test MAE with 95% CI per predictor, value written next to each dot, n = 23 in the subtitle.
  3. `test_scatter_grid`: predicted vs reference LL for all 4 predictors on shared axes (2 × 2), identity line, MAE in each panel title, the lowest-angle test case marked and labelled as "outside development range".
  4. `paired_differences`: forest plot of the paired MAE differences with 95% CI and a zero line; note "unadjusted for multiple comparisons".
  5. `saliency_overlap`: share of saliency inside L1 + S1 per model and map type, with CI, and a dashed line at the share expected by chance (their area share).
  6. `subgroups`: test MAE with CI by sex and age band for each predictor, n per subgroup in the labels, title "exploratory".
  7. `tuning_history`: redo with one panel per model, large fonts, best-so-far line.
  8. `bland_altman_grid`: the 4 test Bland–Altman plots on shared axes (2 × 2).
- **`reports/final/FIGURES.md`:** add a section at the top, **"Suggested slide storyline"**: an ordered list of about 10 slides (problem → reference measurement → cohort → models → CV → test → comparison → interpretability → limitations), each with the figure to use and one sentence a presenter can say. MRI figures keep their private-folder note.
- Regenerate everything with `uv run python -m lordosis.report`.
**Checks:** every number shown in a new figure equals the value in the corresponding CSV (automated comparison); no test image or model is loaded (assert or import check); `TEST_USED.jsonl` unchanged; T15 audit checks 7–9 still pass; all figures render with no overlapping or clipped text (check text bounding boxes).
**Notes:**
- Generated 8 widescreen PNG/PDF pairs and 11 presenter prompts in reports/final/FIGURES.md. Refreshed public predictor plots and table labels from saved outputs. Kept historical filenames for links, private MRI exports with their original titles, and the historical T14 and T15 reports intact.
- Verification in reports/T16_slides.md and runs/T16_checks.json covers 734 data values and coordinates, 342 slide text bounds across both formats, 159 byte-identical package files and 217 tracked and pending paths. Repeated audit items 7–9 with updated labels and inventory. Test log SHA-256 matched T13. No models or test images loaded.
- Used cmd.exe after PowerShell registry initialization failed. Set UV_CACHE_DIR=%CD%/cache/uv, UV_OFFLINE=1 and PYTHONUTF8=1. Ran `uv run ruff format .`, `uv run ruff check --fix .`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest -q tests/test_report.py tests/test_metrics.py --basetemp=runs/t16_pytest --junitxml=runs/T16_tests.xml` (8 passed), `uv run python -m lordosis.report`, `git diff --check` and `git status --short -uall`. Tests were scoped to reporting and metrics to avoid loading models.

---

## T17 — Repository front page
Status: done
**Goal:** rewrite README.md as the presentation front page, with existing results and reproducible commands. Documentation only; no new analysis or model/test-data loading.
**Outputs:** README.md and [verification report](reports/T17_readme.md).
**Checks:** saved numeric values match; relative links and figures resolve; quick setup/test/report commands run; long-job arguments checked with help; protected outputs unchanged.
**Done when:** requested structure is complete and all documentation checks pass.
**Notes:**
- Generated the headline, readable predictor table, presentation figures and findings from saved final tables. Added limitations, archive prerequisites, standalone stage commands with sourced runtimes, the Codex pipeline flags, the test lock, local-file policy and team placeholders. Unknown stage times stay unrecorded.
- Ran `uv sync --locked`, `uv run python -m lordosis.env_check`, guarded `uv run pytest tests -q -k "not test_frozen_split" --basetemp=runs/readme_pytest -o cache_dir=runs/readme_pytest_cache --junitxml=runs/readme_tests.xml`, `uv run python -m lordosis.report` and its direct `verify` function. 75 tests passed; the real-cohort check was excluded. Computation CLI arguments and historical report help passed; data-reading stages and report commands without help were inspected. PowerShell syntax was checked without executing the committing pipeline.
- `uv run python runs/readme_build.py` regenerates the front page; `uv run python runs/readme_verify.py` checked 61 scientific numeric occurrences, 18 relative links, 3 images and 22 module commands. Scripts and evidence remain in ignored runs/. Exact scope and limitations are in the verification report.
- Ran `uv run ruff format .`, `uv run ruff check --fix .`, `git diff --check` and `git status --short`. Existing source, configs, split, result package and test logs were preserved. No new dependencies, staging, commit or push.
