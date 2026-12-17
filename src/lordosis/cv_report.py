"""Recheck the full ResNet run and regenerate the development report."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lordosis import plotting
from lordosis.config import PROJECT_ROOT
from lordosis.cv import partition, scores
from lordosis.evaluate import RUNS, align, train_mean
from lordosis.metrics import CONFIDENCE, RESAMPLES
from lordosis.preprocess_audit import development

ROOT = RUNS / "resnet18"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(dev: pd.DataFrame, mode: str, summary: dict) -> tuple[dict, pd.DataFrame]:
    """Reconstruct fold memberships, target scales and scores independently of run metadata."""
    root = ROOT / mode
    info = read(root / "run.json")
    cfg = summary["config"]
    assert (root / "DONE").is_file()
    assert info["config"] == cfg and info["git_commit"] == summary["git_commit"]
    assert info["development"] == dev[["alias", "fold", "subject_group", "LL"]].to_dict(
        "records"
    )
    pooled = pd.read_csv(root / "predictions.csv")
    rows = []
    for k in sorted(dev.fold.astype(int).unique()):
        train, val = partition(dev, k, False)
        folder = root / f"fold{k}"
        result = read(folder / "metrics.json")
        history = pd.read_csv(folder / "epochs.csv")
        best = int(history.val_mae.idxmin() + 1)
        assert history.epoch.tolist() == list(range(1, len(history) + 1))
        assert len(history) == min(cfg["epochs"], best + cfg["patience"])
        assert np.isfinite(history.values).all() and history.updates.gt(0).all()
        checkpoint = torch.load(
            folder / "best.pt", map_location="cpu", weights_only=True
        )
        assert (
            checkpoint["fold"] == k
            and checkpoint["epoch"] == best == result["best_epoch"]
        )
        assert checkpoint["model"]["fc.weight"].shape == (1, 512)
        mean = train.LL.mean()
        for data in (checkpoint, result):
            np.testing.assert_allclose(
                [data["mean"], data["sd"]], [mean, train.LL.std(ddof=0)]
            )
        path = folder / "predictions.csv"
        pred = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            pred, pooled[pooled.fold == k].reset_index(drop=True)
        )
        for frame, expected, key in [
            (pd.read_csv(folder / "train.csv"), train, "train_mae"),
            (pred, val, "val_mae"),
        ]:
            assert frame.alias.is_unique and set(frame.alias) == set(expected.alias)
            np.testing.assert_allclose(
                frame.ref, expected.set_index("alias").loc[frame.alias, "LL"]
            )
            np.testing.assert_allclose(
                (frame.ref - frame.pred).abs().mean(), result[key], atol=1e-4
            )
        np.testing.assert_allclose(history.val_mae.min(), result["val_mae"])
        metrics = scores(val, path, np.full(len(val), mean))
        assert metrics == result["metrics"]
        rows.append(
            {
                "fold": k,
                "n": len(val),
                "epochs": len(history),
                "best": best,
                "train": result["train_mae"],
                "validation": result["val_mae"],
                "baseline": metrics["train_mean"]["mae"]["value"],
            }
        )
    total = scores(dev, root / "predictions.csv", train_mean(dev).pred.to_numpy())
    assert total == read(root / "metrics.json")
    return total, pd.DataFrame(rows)


def interval(metric: dict, digits: int = 1) -> str:
    """Format a point estimate with its percentile interval."""
    value = metric["value"]
    lo, hi = metric["ci"]
    return f"{value:z.{digits}f} [{lo:z.{digits}f}, {hi:z.{digits}f}]"


def main() -> None:
    """Build the report only after the saved evidence passes the checks."""
    assert (ROOT / "DONE").is_file()
    summary = read(ROOT / "summary.json")
    cfg = summary["config"]
    assert cfg == yaml.safe_load((PROJECT_ROOT / "configs/resnet18.yaml").read_text())
    dev = development()
    assert dev.subject_group.is_unique
    real, folds = audit(dev, "original", summary)
    control = dev.assign(LL=np.random.default_rng(cfg["seed"]).permutation(dev.LL))
    shuffled, other = audit(control, "shuffled", summary)
    delta = shuffled["mae_minus_train_mean"]
    if delta["ci"][1] < 0:
        raise ValueError("Shuffled labels clearly beat the baseline")
    suite = ET.parse(RUNS / "t08_tests.xml").find("testsuite")
    assert all(int(suite.get(key)) == 0 for key in ("errors", "failures", "skipped"))
    model = cfg["model"]
    plotting.fold_boxplot(
        {model: folds.validation.tolist(), "train_mean": folds.baseline.tolist()},
        "T08_folds",
    )
    plotting.bland_altman(
        dev.LL.to_numpy(),
        align(dev, ROOT / "original/predictions.csv"),
        model,
        "T08_agreement",
    )
    curves = []
    for k in folds.fold:
        log = pd.read_csv(ROOT / f"original/fold{k}/epochs.csv")
        name = f"T08_curve_fold{k}"
        plotting.training_curves(
            log.train_mae.tolist(), log.val_mae.tolist(), model, name
        )
        curves.append(f"![Fold {k}](final/figures/{name}.png)")
    names = ["T08_folds", "T08_agreement", *(f"T08_curve_fold{k}" for k in folds.fold)]
    for name in names:
        for suffix, signature in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
            assert (
                (plotting.FIGURES / f"{name}.{suffix}")
                .read_bytes()
                .startswith(signature)
            )
    table = []
    for row in folds.itertuples():
        table.append(
            f"| {row.fold} | {row.n} | {row.best} | {row.train:.1f} | {row.validation:.1f} | {row.baseline:.1f} |"
        )
    averages = " | ".join(
        f"{s.mean():.1f} ± {s.std():.1f}"
        for s in (folds.train, folds.validation, folds.baseline)
    )
    table.append(f"| Mean ± SD | | | {averages} |")
    metrics = []
    labels = {
        "mae": "MAE",
        "rmse": "RMSE",
        "bias": "Bias",
        "sd": "SD of errors",
        "loa_low": "Lower agreement limit",
        "loa_high": "Upper agreement limit",
        "pearson_r": "Pearson r",
    }
    for key, label in labels.items():
        digits = 2 if key == "pearson_r" else 1
        metrics.append(
            f"| {label} | {interval(real['model'][key], digits)} | {interval(real['train_mean'][key], digits)} |"
        )
    gap = folds.validation - folds.train
    join = "\n".join
    gallery = join(f"### Fold {k}\n\n{curve}\n" for k, curve in enumerate(curves))
    report = f"""# ResNet-18 development results

Across {len(dev)} patients, the model missed the reference angle by {real["model"]["mae"]["value"]:.1f}° on average, compared with {real["train_mean"]["mae"]["value"]:.1f}° for the training mean.
Validation error exceeded training error in {sum(gap > 0)} of {len(folds)} folds, suggesting overfitting.
These estimates may be optimistic because each validation fold also determined when to stop training.

## Best checkpoints

Mean absolute error (MAE) is in degrees. Training errors use unaugmented images at the selected checkpoint. The last row weights folds equally.

| Fold | Patients held out | Best epoch | Training MAE | Validation MAE | Training-mean MAE |
|---|---:|---:|---:|---:|---:|
{join(table)}

![Fold errors](final/figures/T08_folds.png)

## Out-of-fold predictions

Each patient contributes once. Brackets give {CONFIDENCE:.0%} intervals from {RESAMPLES} patient-group bootstrap samples of the saved predictions. Errors are predictions minus references in degrees. Correlation is unitless.

| Measure | ResNet-18 | Training mean |
|---|---:|---:|
{join(metrics)}

![Agreement](final/figures/T08_agreement.png)

## Shuffled labels

After shuffling angles across patients, MAE was {interval(shuffled["model"]["mae"])}° versus {interval(shuffled["train_mean"]["mae"])}° for the corresponding training mean. The apparent advantage is uncertain. The paired interval includes zero, and selecting checkpoints on validation error can favour the model even with random labels.

## Training curves

Training curves use augmented batches during updates. Validation curves use the held-out fold after each epoch.

{gallery}

Regenerate with `uv run python -m lordosis.cv_report` after saving the test results with `uv run pytest -q -o junit_family=legacy --junitxml=runs/t08_tests.xml`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Completion and provenance | PASS | Both conditions finished in {summary["seconds"]:.1f} s combined, seed {cfg["seed"]}, commit `{summary["git_commit"][:10]}` |
| Frozen groups, training membership and OOF coverage | PASS | {len(dev)} unique patients per condition, no test aliases or group overlap |
| Training-only mean and SD, checkpoint epoch, logs and prediction errors | PASS | {len(folds) + len(other)} checkpoints, {folds.epochs.sum() + other.epochs.sum()} epochs |
| Recomputed fold and pooled scores including intervals | PASS | {len(folds) + len(other)} folds and both pooled results match |
| Seeded permutation and leakage alarm | PASS | Shuffled minus baseline MAE {interval(delta)}°, upper bound at or above zero |
| Overfitting comparison | PASS | Mean validation minus clean training MAE {gap.mean():.1f}° |
| Paired OOF comparison | PASS | Model minus baseline MAE {interval(real["mae_minus_train_mean"])}° |
| Automated tests | PASS | {suite.get("tests")} passed |
| Figure exports | PASS | {len(names)} PNG and PDF pairs |
"""
    (PROJECT_ROOT / "reports/T08_resnet_cv.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
