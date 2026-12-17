# TASKS.md

One task per session (see AGENTS.md). Status: `todo` / `done` / `blocked`.
Order: T00 → T01 → T02 → T03 → (T04) → T05 → T06 → T07 → T08 → T09 → T10 → T11 → T12 → T13 → T14 → T15.
Each report in `reports/` must end with `## Verification` (AGENTS.md, safety rails).
TRIPOD+AI item numbers are given as [TRIPOD x] so T14 knows where each output belongs.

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
- All T00 checks passed. The sandbox made .git read-only, so staging failed when Git tried to create .git/index.lock. The required commit and clean working tree are pending.
- Added the uv package and lockfile, private dataset configuration, environment check, synthetic configuration tests and Windows setup guide. Extended the starter ignores for Python tools and local builds.
- Ran `uv sync`, `uv run ruff format src tests`, `uv run ruff check src tests`, `uv run python -m lordosis.env_check`, `uv run pytest`, `git status --short -uall` and `git check-ignore data/ cache/ runs/ configs/paths.yaml reports/final/figures/mri/ .venv/ example.nii.gz example.dcm`.
- Python 3.11.17, torch 2.11.0+cu128, CUDA 12.8 available on NVIDIA GeForce RTX 5070. The private YAML pointed to 173 subject folders. All 4 tests passed, Ruff passed and Git showed no data files.
- The sandbox denied access to the default uv cache and PowerShell startup failed. Used cmd.exe with UV_CACHE_DIR=.uv-cache, UV_PYTHON pointing to the installed uv interpreter, UV_SYSTEM_CERTS=false and temporary files under runs for verification.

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
- Built the sagittal manifest, alias-only report and synthetic tests. Ran `uv run python -m lordosis.manifest` twice after accepting year-only dates. `copy /y cache\manifest.csv cache\manifest_compare.csv` between runs and `fc /b cache\manifest.csv cache\manifest_compare.csv` after the rerun confirmed identical files. Used the T00 cmd.exe environment with PYTHONUTF8=1.
- Filtering passed (173 → 169 → 161 → 160). P047 duplicates P036. The shared placeholder matched all 9 anonymized manufacturers. Pydicom warned about long UIDs, which were compared in full.
- Resolved the previous 10 Ruff findings and calculated report counts directly from the CSV. Ran `uv run ruff format src/lordosis/manifest.py src/lordosis/manifest_report.py tests/test_manifest.py`, `uv run ruff check src tests`, `uv run pytest`, `uv run python -m lordosis.manifest` and `fc /b cache\manifest.csv cache\manifest_compare.csv`. The CSV was byte-identical. There were 172 groups across all folders and 9 usable scans with unknown weighting.
- Ran `uv run python -m lordosis.manifest_report --verify` to save Ruff, pytest (7 passed) and Git ignore results (4 private paths ignored). Regenerate from saved CSV and JSON with `uv run python -m lordosis.manifest_report`. Checked `git status --short -uall` and `git diff --check`. No private files listed.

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
- Continued the existing geometry utilities, synthetic masks and report generator. Contact uses eight-neighbour dilation. The superior fallback takes the first occupied SI pixel per AP position. Trimming keeps the central 80% of length along the initial PCA line in mm before refitting.
- Ran `uv run ruff check --fix --unsafe-fixes src/lordosis/geometry_report.py tests/test_geometry.py` for dictionary literals and string grouping, then `uv run ruff format .` and `uv run ruff check --fix .`. Used cmd.exe with UV_CACHE_DIR=.uv-cache, PYTHONUTF8=1 and TEMP/TMP under runs because PowerShell startup failed.
- `uv run python -m lordosis.geometry_report --verify` ran pytest (16 passed), saved measurements in `runs/t02_geometry.json` and generated `reports/T02_geometry.md`. Ran `uv run python -m lordosis.geometry_report` to regenerate from JSON. Across 6 synthetic cases the largest LL error was 0.2° and the largest rotation-induced change was 0.1°. Differences use unrounded angles.
- Ran `git check-ignore runs/t02_geometry.json runs/t02_geometry.xml runs/codex_status.json`, `git status --short -uall` and `git diff --check`. All three private outputs are ignored.

---

## T03 — Ground truth from mask geometry (data filtering, step 2)
Status: todo
**Goal:** one reference LL per usable volume, computed automatically from the masks, with automatic exclusion of volumes where the geometry is unreliable. **No manual annotation.**
**Outputs:** `cache/labels_auto.csv`; `cache/qc/<alias>.png` + `cache/qc/index.html` (contact sheet, flagged first); `reports/T03_ground_truth.md`.
**Algorithm:**
1. **Slice:** among the central ±3 slices, the one with the largest class-3 (canal) area; on a tie, nearest the centre; if no canal, the largest foreground. Also compute LL on slice ±1.
2. **Components** of class 1 (bone) and class 2 (disc) on that slice: 8-connected, drop those under 20 mm², ordered by superior–inferior centroid.
3. **Anchor on the discs, not the lowest bone component.** The L5/S1 disc is the lowest disc with bone directly above and below, where the bone below is sacrum-like (area ≥ 0.8 × median bone area). S1 = the bone below it. Walk upward bone/disc/bone: L5 … L1 (L1 = 5th bone above S1), requiring a disc between each pair. If the chain breaks, exclude the volume. Don't guess.
4. **Endplates:** S1 superior endplate = S1 boundary touching the L5/S1 disc. L1 superior endplate = L1 boundary touching the T12/L1 disc (fallback: L1's superior boundary). Use the T02 functions.
5. **Automatic exclusion flags:** chain_broken, s1_not_sacrum_like, high_residual (endplate fit RMS > 1.5 mm), slice_unstable (|LL − LL on slice ±1| > 5°), out_of_range (LL < 0° or > 90°). Any flag → `included = false` with a reason. Thresholds live in a config and are printed in the report.
**QC image:** slice with mask contours, components labelled T12 / L1…L5 / S1, extended endplate lines, LL value, flags. Contact sheet: thumbnails in a grid, flagged ones first, sortable by LL.
**Report [TRIPOD 7, 8a, 11, 20a]:** a plain-language description of how the angle is measured (with one schematic figure using a synthetic mask, no patient data, saved via `plotting.py`); counts excluded per flag; LL distribution (histogram) of included volumes; how many volumes changed level compared with the old "lowest bone = S1" rule; stated limitation: reference = mask-derived geometry, not a radiologist's measurement.
**Checks:** every usable volume has a row and a PNG; included LL values are all finite; the T02 tests still pass; neighbouring-slice agreement is summarised (median |Δ|).
**Notes:**

---

## T04 — HUMAN (optional): angle sanity check
Status: todo
**Codex prepares only:** `cache/qc/review.csv` (alias, LL, flags, included, verdict, note) and a short instruction in `reports/T04_review_howto.md`: open `cache/qc/index.html`, look at whether the lines sit on the L1 and S1 top endplates, and write `exclude` + a reason if not.
**Rules:** the verdict can **only exclude** a volume, never change an angle. A blank verdict = keep. The pipeline must work whether or not this is done. T05 reads the file if it exists and reports how many were checked and excluded [TRIPOD 8b, 8c].
**Notes:**

---

## T05 — Final dataset, train/test split and CV folds
Status: todo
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

---

## T06 — Preprocessing and Dataset (light augmentation)
Status: todo
**Do:**
- Take `slice_idx` from the final dataset. Resample in-plane to isotropic 0.8 mm (bilinear). Pad/crop around the image centre to a fixed FOV of 280 × 280 mm (configurable). No mask-based cropping (masks aren't available to a model in practice).
- Per-slice percentile clip (p0.5–p99.5) → [0, 1]. Cache as float16 `.npy` in `cache/slices/`.
- `Dataset`: resize to the model input (ResNet 448, DINOv2 518), grayscale → 3 identical channels, ImageNet mean/std normalisation; returns (image, LL, alias).
- **Augmentation: light, and training folds only.** Config `augment: none | light`, default `light`: brightness/contrast ±10%, gamma 0.9–1.1, translation ±3%, isotropic scale 0.95–1.05. **No rotation, flips, shear, elastic deformation, anisotropic scaling or random cropping.**
- Save a grid of 16 augmented training samples to `reports/final/figures/mri/T06_augmentation.png`.
**Checks:**
- Visibility: for every development volume, 20 random light augmentations are applied to the image and its mask together, and **all L1 and S1 pixels must stay inside the frame**. Report the % passing; it must be 100%, otherwise reduce translation/scale and say so.
- Shapes/dtypes correct; no augmentation on validation/test; a synthetic two-endplate image keeps its angle (±1°) through resampling + augmentation.
**Report [TRIPOD 7, 9a, 9b, 12b]:** predictor definition (one mid-sagittal T2 slice, how it is chosen, resampling, FOV, intensity scaling, 3-channel replication), the augmentation settings, and the reason they're light.
**Notes:**

---

## T07 — Metrics, plotting style and evaluation tools
Status: todo
**Do:**
- `metrics.py`: MAE, RMSE, bias, SD of diff, LoA, Pearson r; bootstrap 95% CIs resampled by subject group (2000 resamples, seed 42); paired bootstrap for the MAE difference between two models.
- `plotting.py`: the single style from AGENTS.md, a fixed model→colour map, and helpers: Bland–Altman, predicted vs reference scatter with identity line, residual vs reference LL, CV fold boxplot, training curves, flow diagram, characteristics histogram.
- `evaluate.py`: predictions.csv → metrics.json + standard plots.
- Train-mean baseline: out-of-fold predictions on the development set.
**Checks:** metrics tests against hand-computed toy numbers; a bootstrap CI test on a known distribution; the test-lock logic is unit-tested (refuses a second use without `--force`).
**Notes:**

---

## T08 — Cross-validation engine + ResNet-18
Status: todo
**Do:**
- `cv.py`: trains one model config on the 5 folds (train on 4, validate on 1). Saves out-of-fold (OOF) predictions for the whole development set, per-fold metrics, per-epoch logs and the best checkpoint per fold. Runs the leak-guard assertions first. Never loads test aliases.
- ResNet-18 (torchvision ImageNet weights), `fc` → `Linear(512, 1)`. Targets standardised with the training-fold mean/SD. Defaults: SmoothL1, AdamW (backbone 1e-4, head 1e-3, wd 1e-4), cosine schedule, at most 80 epochs, early stopping on fold-val MAE (patience 15), batch 16, AMP, input 448, light augmentation.
**Sanity checks (must be in the report):**
1. **Shuffled-label check:** the same CV with LL values shuffled across patients must do no better than the mean baseline. If it clearly beats it, something is leaking: stop.
2. **Overfitting check:** train vs validation MAE per fold.
3. OOF MAE vs the mean baseline.
**Report:** `reports/T08_resnet_cv.md` with the CV table (per fold + mean ± SD), the fold boxplot, training curves, OOF Bland–Altman.
**Notes:**

---

## T09 — DINOv2 ViT-B/14, frozen
Status: todo
**Do:** Hugging Face `facebook/dinov2-base`, frozen. Feed 518 × 518 tensors directly (**don't use the default image processor**, which crops to 224). Patch tokens `last_hidden_state[:, 1:]` → 37 × 37 × 768 (CLS token discarded). Head: Conv3×3 768→256 + BN + ReLU → Conv3×3 256→128 stride 2 + BN + ReLU → global average pool → dropout → Linear → 1.
Because the backbone is frozen, **cache the patch features once per image (no augmentation)** to make CV and tuning fast. State in the report that this model is trained without augmentation, and why.
**Same CV protocol, sanity checks and report structure as T08** → `reports/T09_dino_frozen_cv.md`, plus VRAM use and time per epoch.
**Notes:**

---

## T10 — DINOv2 ViT-B/14, last 2 blocks fine-tuned
Status: todo
**Do:** same model as T09, but the last 2 transformer blocks (+ final layer norm) are trainable (lr 1e-5), head lr 1e-3, light augmentation, on-the-fly (no feature cache). Gradient checkpointing if VRAM requires it.
**Same CV protocol, sanity checks and report structure as T08** → `reports/T10_dino_ft2_cv.md`.
**Notes:**

---

## T11 — Hyperparameter tuning with Optuna (development set only)
Status: todo
**Do:**
- `tune.py`: an Optuna study per model. **Objective = mean 5-fold CV validation MAE on the development set.** TPE sampler (seed 42) + median pruner, SQLite storage in `runs/optuna/` so it can resume.
- Budgets (configurable): ResNet 25 trials, DINO-frozen 40 trials (cached features), DINO-ft2 10 trials.
- Small search spaces only: learning rate(s), weight decay, dropout, head width (DINO), loss (SmoothL1 beta / MSE), batch size. Augmentation is **not** tuned (fixed light).
- Write the best config for each model to `configs/final/<model>.yaml` and rerun CV with it to produce final OOF predictions.
**Report [TRIPOD 12c, 21]:** `reports/T11_tuning.md` with the search space table, number of trials, best values, an optimisation history plot, and default vs tuned CV MAE. Note: CV scores used for tuning are optimistic, and the honest estimate is the test set (T12).
**Checks:** the test set is never loaded (assert); `configs/final/` exists for all 3 models.
**Notes:**

---

## T12 — Final test evaluation (single use of the test set)
Status: todo
**Do:**
- For each model, the final predictor = **the average of its 5 tuned fold models (ensemble)**. No retraining on test, nothing changes after looking at test.
- `uv run python -m lordosis.evaluate --final` for: mean baseline, ResNet-18, DINO-frozen, DINO-ft2. This writes the test-lock log.
- Outputs: test predictions.csv per model, metrics with 95% bootstrap CIs, paired MAE differences between models (with CIs), and subgroup metrics by sex and age band (< 40, 40–60, > 60, adjusted if a band has < 5 patients; report n per band; CIs will be wide). Plus a metrics table for the main scanner vs others if n allows; otherwise say so.
**Figures:** per model, Bland–Altman, predicted vs reference scatter, residual vs reference LL; one combined MAE-with-CI bar/dot plot of all models.
**Report [TRIPOD 12e, 12g, 23a, 23b, 14]:** `reports/T12_test_results.md`.
**Checks:** `runs/TEST_USED.jsonl` has exactly one entry per model; the test aliases evaluated match `splits.csv` exactly.
**Notes:**

---

## T13 — Interpretability
Status: todo
**Do:**
- ResNet-18: Grad-CAM on `layer4`. DINOv2 (both): last-layer CLS→patch attention averaged over heads (`attn_implementation="eager"`) and Grad-CAM on the head's first conv.
- Use **test images with fold ensembles**: 4 lowest-error, 4 median-error and 4 highest-error cases per model, the same cases across models where possible. Panels go to `reports/final/figures/mri/`.
- **Objective score (uses masks only for evaluation):** fraction of saliency mass inside the L1 and S1 bone regions (dilated 5 mm) vs their share of the image area. Report it per model (mean, CI) on all test images.
**Report [TRIPOD 12e, 25]:** `reports/T13_interpretability.md`: what each method shows, the score table, and an honest plain-language reading (attention maps are suggestive, not proof).
**Notes:**

---

## T14 — TRIPOD+AI results package for the team
Status: todo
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

---

## T15 — Independent audit (fresh session, read-only)
Status: todo
**Run this in a NEW Codex session** that only reads the repo and the reports. Don't fix anything without asking.
**Checklist → `reports/final/AUDIT.md` with PASS/FAIL + evidence for each:**
1. No subject group in more than one fold or split; no test alias in any training/tuning log.
2. `TEST_USED.jsonl` shows a single use per final model, after tuning finished (timestamps).
3. LL sign convention and mm units are consistent across geometry, labels and reports; the T02 tests pass.
4. Normalisation/target scaling are fitted on training folds only.
5. Augmentation settings match AGENTS.md (no rotation/flip/shear); the visibility check passed.
6. The shuffled-label checks are reported and passed for all models.
7. Numbers in `reports/final/` match the underlying CSV/JSON (recompute a sample).
8. `lordosis.report` regenerates `reports/final/` from scratch without errors.
9. No raw data, MRI figures or identifiers are committed (`git ls-files` scan).
10. The TRIPOD checklist has no item missing; every TEAM TO FILL is listed at the top.
**Notes:**
