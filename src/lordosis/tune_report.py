"""Audit development-only studies and regenerate the tuning report."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lordosis.config import PROJECT_ROOT
from lordosis.plotting import tuning_history

RUNS = PROJECT_ROOT / "runs"
ROOT = RUNS / "optuna"
MODELS = ("resnet18", "dino_frozen", "dino_ft2")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def table(header: str, rows: list) -> str:
    return "\n".join(
        [
            header,
            "|".join(["---"] * len(header.split("|"))),
            *("|".join(map(str, row)) for row in rows),
        ]
    )


def predictions(folder: Path, dev: pd.DataFrame) -> tuple[float, str]:
    """Check coverage against the frozen development folds before scoring."""
    p = pd.read_csv(folder / "predictions.csv", index_col="alias").sort_index()
    assert p.index.equals(dev.index) and p.fold.equals(dev.fold)
    assert np.allclose(p.ref, dev.LL) and np.isfinite(p.pred).all()
    err = (p.pred - p.ref).abs()
    scores = err.groupby(p.fold).mean()
    if folder.name == "oof":
        refit = read(folder.parent / "refit.json")
        assert np.allclose(scores, refit["fold_mae"]) and np.isclose(
            scores.mean(), refit["mean_mae"]
        )
        for k in scores.index:
            fold = folder / f"fold{k}"
            assert sorted(pd.read_csv(fold / "train.csv").alias) == sorted(
                dev.index[dev.fold != k]
            )
            assert (fold / "best.pt").stat().st_size > 0
    return scores.mean(), interval(folder, "model", err.mean())


def interval(folder: Path, key: str, expected: float) -> str:
    mae = read(folder / "metrics.json")[key]["mae"]
    assert np.isclose(mae["value"], expected)
    lo, hi = mae["ci"]
    return f"{expected:.1f} ({lo:.1f}–{hi:.1f})"


def study(model: str, dev: pd.DataFrame) -> tuple[list, dict, dict]:
    """Check the trial export, objective, winner and refit configuration."""
    folder = ROOT / model
    assert (folder / "DONE").exists() and (folder / "oof/DONE").exists()
    run = read(folder / "run.json")
    saved = pd.DataFrame(run["development"]).set_index("alias").sort_index()
    saved["fold"] = saved.fold.astype(int)
    pd.testing.assert_frame_equal(saved[dev.columns], dev)
    data = read(folder / "study.json")
    trials = data["trials"]
    with sqlite3.connect((folder / "study.db").as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute(
            "select number,state from trials order by number"
        ).fetchall() == [(t["number"], t["state"]) for t in trials]
        spaces = {
            name: json.loads(dist)["attributes"]
            for name, dist in db.execute(
                "select distinct param_name,distribution_json from trial_params"
            )
        }
    for trial in trials:
        folds = trial["folds"]
        assert (trial["state"] == "COMPLETE" and len(folds) == dev.fold.nunique()) or (
            trial["state"] == "PRUNED" and 0 < len(folds) < dev.fold.nunique()
        )
        for k, value in enumerate(folds):
            assert (
                read(folder / f"trial{trial['number']}/fold{k}/result.json")["val_mae"]
                == value
            )
        assert np.isclose(np.mean(folds), trial["mae"])
    complete = [t for t in trials if t["state"] == "COMPLETE"]
    best = min(complete, key=lambda t: t["mae"])
    assert (best["number"], best["mae"]) == (data["best_trial"], data["mean_mae"])
    cfg = yaml.safe_load((PROJECT_ROOT / f"configs/final/{model}.yaml").read_text())
    assert (
        cfg == run["config"] | best["params"] == read(folder / "oof/run.json")["config"]
    )
    return complete, spaces, run


def describe(space: dict) -> str:
    if "choices" in space:
        return ", ".join(map(str, space["choices"]))
    return f"{space['low']:g}–{space['high']:g} (log)"


def main() -> None:
    split = pd.read_csv(PROJECT_ROOT / "splits/splits.csv", dtype=str)
    assert (
        split.alias.is_unique
        and split.groupby("subject_group").split.nunique().max() == 1
    )
    dev = (
        split[split.split == "train"]
        .set_index("alias")[["fold", "subject_group"]]
        .sort_index()
    )
    dev["fold"] = dev.fold.astype(int)
    assert (
        set(dev.fold) == set(range(5))
        and dev.groupby("subject_group").fold.nunique().max() == 1
    )
    dev["LL"] = (
        pd.DataFrame(read(ROOT / MODELS[0] / "run.json")["development"])
        .set_index("alias")
        .LL
    )
    assert dev.LL.notna().all()
    baseline = dev.fold.map(
        {k: dev.LL[dev.fold != k].mean() for k in dev.fold.unique()}
    )
    errors = (baseline - dev.LL).abs()
    base = errors.groupby(dev.fold).mean().mean()
    base_ci = interval(ROOT / MODELS[0] / "oof", "train_mean", errors.mean())
    comparison = [
        ["Training mean", "—", "—", f"{base:.1f}", "—", f"{base:.1f}", base_ci, base_ci]
    ]
    histories, spaces, winners = {}, {}, {}
    refits = {}
    layers, checks = [], []
    for model in MODELS:
        complete, spaces[model], run = study(model, dev)
        history = {t["number"]: t["mae"] for t in complete}
        histories[model] = history
        best = min(complete, key=lambda t: t["mae"])
        winners[model] = best["params"]
        trials = read(ROOT / model / "study.json")["trials"]
        default, d_ci = predictions(RUNS / model / "original", dev)
        final, f_ci = predictions(ROOT / model / "oof", dev)
        refits[model] = final
        comparison.append(
            [
                model,
                len(complete),
                len(trials) - len(complete),
                f"{default:.1f}",
                f"{best['mae']:.1f}",
                f"{final:.1f}",
                d_ci,
                f_ci,
            ]
        )
        checks.append(
            [
                model,
                "PASS",
                len(trials),
                sum(len(t["folds"]) for t in trials),
                best["number"],
                len(dev),
                dev.fold.nunique(),
            ]
        )
        if model == "dino_frozen":
            for layer in spaces[model]["layer"]["choices"]:
                subset = [t for t in complete if t["params"]["layer"] == layer]
                layers.append(
                    [layer, len(subset), f"{min(t['mae'] for t in subset):.1f}"]
                )
    params = []
    for key in sorted(set().union(*spaces.values())):
        cells = []
        for model in MODELS:
            value = winners[model].get(key, "—")
            if isinstance(value, float):
                value = f"{value:.5g}"
            cells.append(
                f"{describe(spaces[model][key])} → **{value}**"
                if key in spaces[model]
                else "—"
            )
        params.append([key, *cells])
    profile = read(ROOT / "profile.json")
    timings = []
    for model in ("resnet18", "dino_ft2"):
        for mode in ("before", "after"):
            row = profile[model][mode]
            if not row.get("unchanged"):
                timings.append(
                    [
                        model,
                        mode,
                        *[
                            f"{row[key]:.2f}"
                            for key in (
                                "seconds",
                                "train_wait_s",
                                "train_compute_s",
                                "gpu_pct",
                            )
                        ],
                        row["samples"],
                    ]
                )
    tuning_history(histories)
    folds = dev.fold.nunique()
    lines = [
        "# Tuning on the development set",
        f"{min(refits, key=refits.get)} had the smallest average angle error after tuning ({min(refits.values()):.1f}°). We chose settings using these same validation folds, so the scores may be optimistic. The locked test set will provide the independent estimate in T12.",
        "## Validation errors",
        f"Mean absolute error (MAE) is in degrees. Default, winning trial and fresh refit give equal weight to each of the {folds} validation folds. The last columns pool all {len(dev)} out-of-fold predictions and show patient-group bootstrap 95% confidence intervals. The baseline predicts the mean angle of each fold’s training patients.",
        table(
            "Predictor|Complete|Pruned|Default|Winner|Refit|Pooled default|Pooled refit",
            comparison,
        ),
        "The fine-tuned DINO refit differed slightly from its winning trial. Selection used the trial score. The refit supplies the saved predictions and checkpoints.",
        "## Search settings",
        f"Optuna used TPE with seed {run['config']['seed']} and median pruning. Each study stopped at its trial budget or {run['hours']} hours. The table shows choices or ranges followed by the selected setting. Beta applies only to Smooth L1. Augmentation stayed light except for frozen DINO, which reused unaugmented patch features.",
        table("Parameter|" + "|".join(MODELS), params),
        "## Frozen DINO features",
        f"The best trial used the **{winners['dino_frozen']['layer']}** option. Layer positions count back from the output. Mean4 averages the last four layers. The options received unequal numbers of trials and other settings varied, so these minima do not isolate the effect of layer choice.",
        table("Features|Completed trials|Best mean fold MAE (°)", layers),
        "![Optimisation history](final/figures/tuning_history.png)",
        "## Loader timing",
        "One warmed epoch per setting. ResNet used pinned memory and a single CPU thread after profiling. GPU computation took longer than data loading for fine-tuned DINO, so its original loader stayed in use. GPU utilisation is a short sample from nvidia-smi.",
        table(
            "Model|Setting|Epoch (s)|Data wait (s)|Compute (s)|GPU (%)|Samples", timings
        ),
        "Regenerate with `uv run python -m lordosis.tune_report`.",
        "## Verification",
        f"PASS — {len(dev)} development aliases across {dev.subject_group.nunique()} groups matched the frozen split in every study. No group crossed folds or splits. All refit training lists excluded validation and test aliases.",
        "Each row checks SQLite trial states, saved fold errors and objectives, the winning trial against the final YAML and refit configuration, default and refit prediction coverage, saved MAEs and nonempty checkpoints.",
        table(
            "Model|Result|Trials|Fold results|Winning trial|Predictions per run|Checkpoints",
            checks,
        ),
    ]
    (PROJECT_ROOT / "reports/T11_tuning.md").write_text(
        "\n\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
