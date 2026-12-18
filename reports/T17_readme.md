# Repository front page

The [README](../README.md) now leads with the study question, held-out results and presentation figures. It explains reproduction, local data requirements and the limits of the study. This documentation task ran no new analysis or model inference.

## Changes and sources

The headline, performance table, cohort counts, CV comparison and saliency finding were generated from the saved final CSV tables. Runtime labels use saved CV summaries, read-only Optuna trial timestamps and test/explanation access records. Missing runtimes remain explicitly unrecorded. Disk estimates use file sizes only, without opening raw data.

The reproduction guide distinguishes computation from historical report regeneration. Historical reports require additional saved task evidence; the standalone compute commands do not produce every historical audit file. No dependency was added.

## Commands and scope

- `uv sync --locked`
- `uv run python -m lordosis.env_check`
- `uv run pytest tests -q -k "not test_frozen_split" --basetemp=runs/readme_pytest -o cache_dir=runs/readme_pytest_cache --junitxml=runs/readme_tests.xml`
- `uv run python -m lordosis.report`
- `uv run python -c "from pathlib import Path; from lordosis.report import verify; print(verify(Path('reports/final'), 42))"`
- `uv run python runs/readme_build.py` regenerates the README from saved outputs; `uv run python runs/readme_verify.py` independently checks its numeric cells, claims, links and module entry points.
- `uv run ruff format .`, `uv run ruff check --fix .`, `git diff --check` and `git status --short`.

The guarded pytest invocation is recorded in `runs/readme_commands.py` and `runs/readme_guard.py`. It ran synthetic networks and fixtures, excluded the real-cohort test, and rejected access to real image caches, raw scans, the held-out cohort and model weight files. The initial unscoped collection hit inaccessible historical temporary folders; restricting collection to `tests/` and using fresh local temporary/cache directories resolved it. No permissions were changed.

Training, tuning, preprocessing, final evaluation and explanation arguments were checked with `--help`. CV-report model arguments and label-report help were also checked. Dataset-reading entry points without help and historical report entry points were inspected without execution. PowerShell parsed the setup and pipeline commands and the pipeline script without running its committing actions. Clone syntax was inspected without cloning again.

The package builder includes data/model access guards, numerical checks, slide layout checks, a clean rebuild comparison and test-log hashing. Regeneration left the final package byte-identical. Its refreshed historical presentation-task inventory count was restored to retain that earlier report exactly. Code, configs, splits, prior reports and test-access logs stayed unchanged. Verification scripts, logs and evidence remain ignored under `runs/`. No Git staging, commit or push was performed.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Environment and dependency setup | PASS | Locked sync and environment check exited successfully; GPU and data root available. |
| Guarded pytest | PASS | 75 passed; real-cohort test deliberately deselected. No trained weights or real images opened. |
| README scientific values | PASS | 61 numeric occurrences checked, including 16 performance cells; baseline correlation remains undefined. |
| Runtime and storage provenance | PASS | 12 comparisons against saved run metadata and file-size evidence. |
| Links and presentation images | PASS | 18 relative links resolve; 3 requested images exist and are nonempty. |
| Commands | PASS | 22 distinct module commands inspected; 10 computation help invocations plus historical report help checks passed; PowerShell syntax passed. Long jobs were not run. |
| Report rebuild and direct verification | PASS | Both commands exited successfully; direct verification checked 93 rendered numeric tokens and the checklist. Built-in clean rebuild, figure layout and isolation checks passed. |
| Protected project outputs and access logs | PASS | 217 protected files preserved byte for byte; 2 test-access logs unchanged. |
| Working tree | PASS | Only README and task documentation changed; whitespace check passed. All local evidence stays gitignored. |
