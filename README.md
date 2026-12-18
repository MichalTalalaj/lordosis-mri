# Can AI estimate lumbar lordosis directly from MRI?

We predict the L1–S1 angle from one sagittal T2 MRI slice, using 115 scans with mask-derived reference angles (92 development, 23 test).
ResNet-18 achieved a test mean absolute error (MAE) of **5.2° (95% CI 3.2–7.6°)**, versus **7.4° (95% CI 4.7–10.7°)** for the Mean baseline.

## Results

Held-out results use the same test patients for every predictor. Each network averages its tuned fold models; the baseline predicts the development mean.
Brackets show 95% confidence intervals from patient-group bootstrap resampling. Errors are prediction minus reference; angles and agreement limits are in degrees.

| Predictor | Test MAE (°) [95% CI] | Pearson r [95% CI] | Lower agreement limit (°) [95% CI] | Upper agreement limit (°) [95% CI] |
|---|---|---|---|---|
| Mean baseline | 7.4 [4.7, 10.7] | Undefined | -19.7 [-25.1, -11.7] | 23.0 [10.0, 33.9] |
| ResNet-18 | 5.2 [3.2, 7.6] | 0.74 [0.55, 0.88] | -14.8 [-19.4, -8.7] | 15.6 [6.5, 24.1] |
| DINOv2 (frozen) | 6.1 [4.1, 8.5] | 0.65 [0.45, 0.83] | -17.2 [-21.9, -10.7] | 15.5 [5.2, 24.5] |
| DINOv2 (fine-tuned, 2 blocks) | 6.4 [4.4, 9.0] | 0.61 [0.27, 0.82] | -15.5 [-20.5, -8.8] | 18.7 [10.1, 26.7] |

The constant baseline has no defined correlation. Bland–Altman limits describe individual agreement; their wide span matters even when mean error is small.
Source: [saved performance table](reports/final/tables/performance.csv).

![Held-out MAE with confidence intervals for every predictor](reports/final/figures/slides/test_mae.png)
*ResNet-18 had the lowest average test error; uncertainty remains substantial.*

![Predicted versus reference angles for every predictor](reports/final/figures/slides/test_scatter_grid.png)
*Every predictor overestimated the lowest test angle, which lay outside the development range.*

![Saliency mass inside the L1 and S1 regions](reports/final/figures/slides/saliency_overlap.png)
*ResNet-18 saliency concentrated most strongly around L1 and S1; overlap does not prove angle measurement.*

### Key findings

- **CV was more optimistic than test performance.** ResNet-18's pooled tuned CV MAE was 4.0 (3.2–4.8)°, versus 5.2 [3.2, 7.6]° on test. Tuning and early stopping reused the validation folds.
- **Frozen DINOv2 selected a middle layer.** The eighth-from-last block won the development search. Layer options received unequal search budgets, so this does not isolate a layer effect. Its last-layer attention comes after the features used by the regressor.
- **Leak checks passed.** The [independent audit](reports/final/AUDIT.md) found no patient groups across folds or splits and no test aliases in training or tuning records. Scaling used training folds only; shuffled-label controls showed no clear advantage over their baseline.
- **Saliency supported anatomical plausibility.** ResNet-18 placed 24.1% of positive Grad-CAM mass inside the dilated L1/S1 regions, above their image area share. These maps cannot establish that the model measured endplate angles.

### Limitations

- The test sample is small, with wide intervals and no external validation. Subgroup results cannot establish fairness.
- Known scanner metadata covered one model. Transfer to other scanners or postures is untested.
- A single slice omits surrounding anatomy. Mask-dependent slice selection limits automation, although networks receive only MRI pixels.
- References came from mask geometry without independent reader or level validation. Geometry exclusions may favour easier cases.
- The test group was younger by median age, and its lowest angle fell outside the development range. Performance at unusual angles remains uncertain.

Read the [Results](reports/final/RESULTS.md), [Methods](reports/final/METHODS.md), [figure catalogue and slide storyline](reports/final/FIGURES.md), [TRIPOD+AI checklist](reports/final/TRIPOD_AI_CHECKLIST.md), and [independent audit](reports/final/AUDIT.md).

## How to reproduce

### Requirements

- Windows 11, Git and [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU and a driver compatible with CUDA 12.8 or later. Tested on RTX 5070. The uv configuration selects the CUDA-enabled PyTorch wheels.
- Python 3.11, managed by uv. Internet access is needed for initial packages and pretrained weights.
- Allow roughly **25 GiB** of disk space. This local run used about 16.4 GiB across raw data, environment, caches and run outputs; downloads and additional trials need headroom. The raw dataset occupied about 2.9 GiB. These are local file-size estimates, not a fixed requirement.

## Data

The MRI data were provided by the instructors for educational use within the course. They are not included in this repository and must not be redistributed.

What we verified in the files (see [the dataset report](DATASET_REPORT.md) and [cohort tables](reports/final/tables/characteristics.md)):
- 173 subject folders with sagittal and axial T2-weighted lumbar spine MRI (DICOM and NIfTI); 169 have a sagittal series.
- Segmentation masks with three structures (vertebral bone including the sacrum, intervertebral discs, spinal canal) for 161 sagittal series; no level numbering and no lordosis angles were provided.
- Study years 2013–2018; mostly Philips Ingenia 1.5 T; typical in-plane resolution 0.8 mm, 4 mm slices, 13–20 sagittal slices; patients scanned supine.
- Ages and sex are available from DICOM headers for most subjects; no clinical diagnoses or outcomes were provided.

Run in PowerShell:

```powershell
git clone https://github.com/MichalTalalaj/lordosis-mri.git
Set-Location lordosis-mri
uv sync --locked
$env:LORDOSIS_DATA_ROOT = 'D:\datasets\lumbar'
uv run python -m lordosis.env_check
uv run pytest tests -k "not test_frozen_split" --basetemp=runs/readme_pytest -o cache_dir=runs/readme_pytest_cache
```

Replace the example data path with your local root. The environment variable lasts for the current shell.
For a persistent fallback, copy [configs/paths.example.yaml](configs/paths.example.yaml) to `configs/paths.yaml` and set `data_root`; the environment variable takes priority.
The environment check counts folders without opening images. Its output includes the local path, so keep its log private.
The pytest command runs synthetic and reporting checks while excluding the check that opens the real frozen cohort. Reporting checks need saved local outputs and otherwise skip.

### Option A: run the whole pipeline with Codex

[run_pipeline.ps1](run_pipeline.ps1) runs the tasks in [TASKS.md](TASKS.md) in order. It needs an installed, authenticated **Codex CLI**, plus Git and uv.
It asks Codex to implement or verify each task, runs requested long jobs, then starts another session to verify their outputs. Logs, checkpoints and status files stay under `runs/`.
**The script creates Git commits automatically.** Review the working tree first: its next commit includes existing changes.

```powershell
.\run_pipeline.ps1 -From T00 -StopAfter T16
```

`-From` chooses the first task. `-StopAfter` chooses the last task; set it explicitly to include the presentation figures, since the default ends at T15.
`-Push` additionally pushes after each commit; it is off by default. The script stops on failed checks, failed runs, missing status or `NEEDS_USER`.
Optional human QC is outside this automatic sequence. Existing splits and test locks remain protected.

### Option B: run stages without Codex

Run from the repository root, in order, with the data variable set. Use a fresh local workspace for computation. Historical report rows additionally require the saved task evidence archive; they can be skipped when using the committed task summaries.
Do not rerun preparation, tuning or final evaluation over the archived study outputs; use the report-only path below to revisit the existing results. Keep the frozen [split file](splits/splits.csv).

| Stage | Exact command | Produces | Approximate recorded runtime |
|---|---|---|---|
| Manifest and groups | `uv run python -m lordosis.manifest` | Private `cache/manifest.csv`; alias-only manifest report | Not recorded |
| Reference geometry | `uv run python -m lordosis.labels` | `cache/labels_auto.csv`; private QC panels | Not recorded |
| Reference report, from archived evidence | `uv run python -m lordosis.labels_report` | Ground-truth report and geometry figures | Not recorded |
| Frozen split | `uv run python -m lordosis.splits` | `splits/splits.csv`, `cache/dataset_final.csv`; split report | Not recorded |
| Preprocess and visibility QC | `uv run python -m lordosis.preprocess_audit --verify` | Development slice cache, visibility checks and preprocessing report | Not recorded |
| Mean baseline | `uv run python -m lordosis.evaluate` | Development baseline predictions and metrics in `runs/T07/` | Not recorded |
| ResNet-18 CV | `uv run python -m lordosis.cv --config configs/resnet18.yaml` | Fold checkpoints, OOF predictions, metrics and shuffled-label control | ~200.5 s |
| Frozen DINOv2 CV | `uv run T2python -m lordosis.cv --config configs/dino_frozen.yaml` | Cached features, fold heads, OOF predictions and control | ~47.1 s |
| Fine-tuned DINOv2 CV | `uv run python -m lordosis.cv --config configs/dino_ft2.yaml` | Fold checkpoints, OOF predictions and control | ~15804.2 s |
| CV reports, with archived test XML | `uv run python -m lordosis.cv_report`<br>`uv run python -m lordosis.cv_report --model dino_frozen`<br>`uv run python -m lordosis.cv_report --model dino_ft2` | Development reports and figures; rechecks saved checkpoints | Not recorded |
| Tune ResNet-18 and refit | `uv run python -m lordosis.tune --model resnet18` | Optuna study, tuned YAML and refitted fold models | ~31.4 min search; refit extra |
| Tune frozen DINOv2 and refit | `uv run python -m lordosis.tune --model dino_frozen` | Same, including layer selection | ~11.7 min search; refit extra |
| Tune fine-tuned DINOv2 and refit | `uv run python -m lordosis.tune --model dino_ft2` | Same, with adapted final blocks | ~17.1 min search; refit extra |
| Tuning report, with archived profile | `uv run python -m lordosis.tune_report` | Tuning summary, selected settings and plots | Not recorded |
| Final test, once | `uv run python -m lordosis.evaluate --final` | Locked ensemble predictions and metrics in `runs/T12/`; `TEST_USED.jsonl` | ~8.1 s logged window; preflight extra |
| Test report, with archived test XML | `uv run python -m lordosis.final_report` | Held-out results report and plots | Not recorded |
| Explanation-only pass | `uv run python -m lordosis.explain --explain` | Saved maps, overlap scores and private panels; `TEST_EXPLAIN.jsonl` | ~33.0 s logged window |
| Explanation report, with archived test XML | `uv run python -m lordosis.explain_report` | Interpretability report from saved outputs | Not recorded |
| Final package and slides | `uv run python -m lordosis.report` | TRIPOD+AI package, tables and presentation figures | ~16.8 s |

CV times come from the [development reports](reports/T08_resnet_cv.md), [frozen DINOv2 report](reports/T09_dino_frozen_cv.md) and [fine-tuned DINOv2 report](reports/T10_dino_ft2_cv.md); each includes original and shuffled labels. The fine-tuned run included download rate-limit waits.
Search spans come from local Optuna trial timestamps; final and explanation windows come from the local access logs and completion marker. Package timing was measured during this documentation check. Unrecorded stage times are left explicit rather than estimated.
Historical reports require saved evidence: reference QC checks, task pytest XML files, and `runs/optuna/profile.json` for the tuning report. The compute commands above do not recreate every historical evidence file. The package builder uses the committed task summaries and archived figures; retain these with the run outputs.

**What was checked here:** environment setup, synthetic/reporting pytest checks, and package regeneration ran successfully. Training, tuning, preprocessing, final evaluation and explanation CLI arguments were checked with `--help` only. Manifest, geometry and split entry points were inspected without execution because they read the dataset and do not implement `--help`. Historical report entry points were inspected, and help was checked where supported; their saved outputs were consumed by the package builder. Clone/setup syntax and the pipeline script were checked without cloning or running the committing pipeline.

### Regenerate only the report and figures

With saved `runs/`, task reports, configs and `cache/report_figures/` available:

```powershell
uv run python -m lordosis.report
```

This rebuilds the final tables, narrative and figures from saved outputs. It does not open test images or model weights, train models, or perform inference.
The command includes numerical consistency checks, slide layout checks, a clean-directory rebuild comparison and a test-log hash check. It refreshes the presentation-task verification report but preserves the independent audit.
There is no separate `--verify` CLI flag. To rerun its table/checklist verification directly:

```powershell
uv run python -c "from pathlib import Path; from lordosis.report import verify; print(verify(Path('reports/final'), 42))"
```

Saved outputs and the figure archive are local, so a repository clone alone cannot rebuild the package. Obtain the permitted local archive from the team; the committed results remain readable without it.

### Test-set lock and local files

`--final` explicitly enables the held-out evaluation. Each predictor's use is appended to `runs/TEST_USED.jsonl`, with timestamp, configuration hash and Git commit.
Existing use blocks a repeat; `--force` requires a nonempty `--reason`, and the reason is logged. This protects the test set from repeated tuning or selective reporting. Do not clear the log to bypass the lock.
The explanation-only exception uses frozen ensembles, checks checkpoint hashes before and after, and logs separately to `runs/TEST_EXPLAIN.jsonl`. It cannot train, tune, select models or alter the saved test results. The [audit](reports/final/AUDIT.md) explains the limits of the historical checkpoint evidence.

Keep **`data/`, `cache/`, `runs/` and `reports/final/figures/mri/` local and never committed**. They contain raw data, paths, caches, model weights, logs or MRI pixels. `configs/paths.yaml` and `.venv/` are also ignored.
Public tables use aliases; MRI panels are for the team's local slides only.

## Repository layout

```text
src/lordosis/   Data preparation, geometry, models, training, evaluation and reports.
configs/        Experiment settings; final/ contains tuned configurations.
tests/          Synthetic checks, leakage guards, metrics and reporting tests.
splits/         Frozen patient-group train/test and cross-validation assignments.
reports/        Task reports and the final/ results, tables and figure package.
data/           Optional read-only dataset location; ignored.
cache/          Private metadata, labels, slices, features and figure archive; ignored.
runs/           Local checkpoints, studies, predictions, logs and test-use records; ignored.
```
