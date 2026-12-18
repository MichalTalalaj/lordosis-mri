"""Recheck a full CV run and regenerate its development report."""

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lordosis import dino, plotting
from lordosis.config import PROJECT_ROOT
from lordosis.cv import partition, scores
from lordosis.evaluate import RUNS, align, train_mean
from lordosis.metrics import CONFIDENCE, RESAMPLES
from lordosis.preprocess_audit import development


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(dev: pd.DataFrame, mode: str, summary: dict) -> tuple[dict, pd.DataFrame]:
    """Reconstruct fold memberships, target scales and scores independently of run metadata."""
    root = RUNS / summary["config"]["model"] / mode
    info = read(root / "run.json")
    cfg = summary["config"]
    assert (root / "DONE").is_file()
    assert info["config"] == cfg
    start, end = info["git_commit"], summary["git_commit"]
    if start != end:
        # A long run can span planning edits. Reject any other tracked changes.
        assert all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (start, end))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", start, end],
            cwd=PROJECT_ROOT,
            check=True,
        )
        paths = subprocess.check_output(
            ["git", "log", "-m", "--format=", "--name-only", f"{start}..{end}"],
            cwd=PROJECT_ROOT,
            text=True,
        )
        assert set(paths.split()) == {"TASKS.md"}, "Run inputs may have changed"
    assert info["development"] == dev[["alias", "fold", "subject_group", "LL"]].to_dict(
        "records"
    )
    pooled = pd.read_csv(root / "predictions.csv")
    if cfg["model"] == "dino_ft2":
        initial = dino.FineTuned(cfg).backbone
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
        if cfg["model"] == "dino_frozen":
            dino.head(cfg["dropout"]).load_state_dict(checkpoint["model"])
            assert history.seconds.gt(0).all() and result["peak_mib"] > 0
        elif cfg["model"] == "dino_ft2":
            state = checkpoint["model"]
            for name, param in initial.named_parameters():
                assert torch.equal(param, state["backbone." + name]) == (
                    not param.requires_grad
                ), name
            assert history.seconds.gt(0).all() and result["peak_mib"] > 0
        else:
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
                "seconds": history.seconds.sum(),
                "peak": result.get("peak_mib"),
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["resnet18", "dino_frozen", "dino_ft2"], default="resnet18"
    )
    model = parser.parse_args().model
    frozen = model == "dino_frozen"
    task, title, filename = {
        "resnet18": ("T08", "ResNet-18", "T08_resnet_cv.md"),
        "dino_frozen": ("T09", "Frozen DINOv2 ViT-B/14", "T09_dino_frozen_cv.md"),
        "dino_ft2": ("T10", "Fine-tuned DINOv2 ViT-B/14", "T10_dino_ft2_cv.md"),
    }[model]
    root = RUNS / model
    assert (root / "DONE").is_file()
    summary = read(root / "summary.json")
    cfg = summary["config"]
    assert cfg["model"] == model
    assert cfg == yaml.safe_load((PROJECT_ROOT / f"configs/{model}.yaml").read_text())
    dev = development()
    assert dev.subject_group.is_unique
    real, folds = audit(dev, "original", summary)
    control = dev.assign(LL=np.random.default_rng(cfg["seed"]).permutation(dev.LL))
    shuffled, other = audit(control, "shuffled", summary)
    provenance = f"commit `{summary['git_commit'][:10]}`"
    starts = [
        read(root / mode / "run.json")["git_commit"]
        for mode in ("original", "shuffled")
    ]
    if any(sha != summary["git_commit"] for sha in starts):
        provenance = f"original `{starts[0][:10]}`, shuffled `{starts[1][:10]}`, finish `{summary['git_commit'][:10]}`. Only TASKS.md changed."
    delta = shuffled["mae_minus_train_mean"]
    if delta["ci"][1] < 0:
        raise ValueError("Shuffled labels clearly beat the baseline")
    tests = f"{task.lower()}_tests.xml"
    suite = ET.parse(RUNS / tests).find("testsuite")
    assert all(int(suite.get(key)) == 0 for key in ("errors", "failures", "skipped"))
    resources = cache_check = ""
    batches = "augmented batches"
    command = "uv run python -m lordosis.cv_report"
    if model == "dino_ft2":
        command += f" --model {model}"
        assert (
            cfg["augment"] == "light"
            and cfg["size"] == 518
            and "features" not in summary
        )
        both = pd.concat([folds, other])
        resources = f"""
## Fine-tuning and GPU use

We applied light augmentation during training and computed fresh patch features from each {cfg["size"]} × {cfg["size"]} image. We trained the last two transformer blocks and final layer norm at an initial learning rate of {cfg["backbone_lr"]:g} and the convolutional head at {cfg["head_lr"]:g}.

Peak PyTorch GPU allocation was {both.peak.max():.1f} MiB. Training and validation averaged {folds.seconds.sum() / folds.epochs.sum():.3f} s per epoch with original labels and {other.seconds.sum() / other.epochs.sum():.3f} s with shuffled labels, excluding setup.
"""
        cache_check = f"\n| Pretrained weights and resource logs | PASS | Frozen parameters unchanged and fine-tuned layers updated in {len(both)} checkpoints |"
    if frozen:
        command += f" --model {model}"
        batches = "cached features without augmentation"
        features = summary["features"]
        assert cfg["augment"] == "none" and cfg["size"] == 518
        assert features["count"] == len(dev) and tuple(features["shape"]) == dino.SHAPE
        assert 0 <= features["created"] <= len(dev) and features["peak_mib"] > 0
        for alias in dev.alias:
            dino.load_feature(dino.feature_path(alias, cfg))
        channels, height, width = features["shape"]
        both = pd.concat([folds, other])
        first = pd.read_csv(root / "original/fold0/epochs.csv").seconds.iloc[0]
        upper = real["mae_minus_train_mean"]["ci"][1]
        rounding = (
            "The paired MAE difference has an upper confidence limit just below zero. "
            "It rounds to zero in the verification table, so the evidence for an improvement is borderline."
            if -0.05 < upper < 0
            else ""
        )
        resources = f"""
{rounding}

## Frozen features and GPU use

The frozen backbone processed {cfg["size"]} × {cfg["size"]} slices directly. After dropping the CLS token, we cached one {height} × {width} grid of {channels} features per slice. Only the convolutional head learned from the angles. We used no augmentation because a transformed image would need a new grid.

Cache preparation took {features["seconds"]:.1f} s and peaked at {features["peak_mib"]:.1f} MiB of PyTorch-allocated GPU memory. Head training peaked at {both.peak.max():.1f} MiB across both conditions. Training and validation averaged {folds.seconds.sum() / folds.epochs.sum():.3f} s per epoch with original labels and {other.seconds.sum() / other.epochs.sum():.3f} s with shuffled labels, excluding setup.
The original-label average includes an unusually slow first epoch ({first:.2f} s).
"""
        cache_check = f"\n| Slice hashes, revision, finite float32 grids and resource logs | PASS | {features['created']} new grids, {len(dev) - features['created']} reused, {len(both)} fold logs |"
    plotting.fold_boxplot(
        {model: folds.validation.tolist(), "train_mean": folds.baseline.tolist()},
        f"{task}_folds",
    )
    plotting.bland_altman(
        dev.LL.to_numpy(),
        align(dev, root / "original/predictions.csv"),
        model,
        f"{task}_agreement",
    )
    curves = []
    for k in folds.fold:
        log = pd.read_csv(root / f"original/fold{k}/epochs.csv")
        name = f"{task}_curve_fold{k}"
        plotting.training_curves(
            log.train_mae.tolist(), log.val_mae.tolist(), model, name
        )
        curves.append(f"![Fold {k}](final/figures/{name}.png)")
    names = [
        f"{task}_folds",
        f"{task}_agreement",
        *(f"{task}_curve_fold{k}" for k in folds.fold),
    ]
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
    interpretation = (
        "The shuffled model performed worse than the training mean."
        if delta["ci"][0] > 0
        else "The paired interval includes zero, so there is no clear difference."
    )
    if not frozen and delta["ci"][0] <= 0 and delta["value"] < 0:
        interpretation = (
            "The apparent advantage is uncertain. The paired interval includes zero, "
            "and selecting checkpoints on validation error can favour the model even with random labels."
        )
    report = f"""# {title} development results

Across {len(dev)} patients, the model missed the reference angle by {real["model"]["mae"]["value"]:.1f}° on average, compared with {real["train_mean"]["mae"]["value"]:.1f}° for the training mean.
Validation error exceeded training error in {sum(gap > 0)} of {len(folds)} folds, suggesting overfitting.
These estimates may be optimistic because each validation fold also determined when to stop training.
{resources}
## Best checkpoints

Mean absolute error (MAE) is in degrees. Training errors use unaugmented images at the selected checkpoint. The last row weights folds equally.

| Fold | Patients held out | Best epoch | Training MAE | Validation MAE | Training-mean MAE |
|---|---:|---:|---:|---:|---:|
{join(table)}

![Fold errors](final/figures/{task}_folds.png)

## Out-of-fold predictions

Each patient contributes once. Brackets give {CONFIDENCE:.0%} intervals from {RESAMPLES} patient-group bootstrap samples of the saved predictions. Errors are predictions minus references in degrees. Correlation is unitless.

| Measure | {title} | Training mean |
|---|---:|---:|
{join(metrics)}

![Agreement](final/figures/{task}_agreement.png)

## Shuffled labels

After shuffling angles across patients, MAE was {interval(shuffled["model"]["mae"])}° versus {interval(shuffled["train_mean"]["mae"])}° for the corresponding training mean. {interpretation}

## Training curves

Training curves use {batches} during updates. Validation curves use the held-out fold after each epoch.

{gallery}

Regenerate with `{command}` after saving the test results with `uv run pytest -q -o junit_family=legacy --junitxml=runs/{tests}`.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Completion and provenance | PASS | Both conditions finished in {summary["seconds"]:.1f} s combined, seed {cfg["seed"]}, {provenance} |
| Frozen groups, training membership and OOF coverage | PASS | {len(dev)} unique patients per condition, no test aliases or group overlap |
| Training-only mean and SD, checkpoint epoch, logs and prediction errors | PASS | {len(folds) + len(other)} checkpoints, {folds.epochs.sum() + other.epochs.sum()} epochs |
| Recomputed fold and pooled scores including intervals | PASS | {len(folds) + len(other)} folds and both pooled results match |
| Seeded permutation and leakage alarm | PASS | Shuffled minus baseline MAE {interval(delta)}°, upper bound at or above zero |
| Overfitting comparison | PASS | Mean validation minus clean training MAE {gap.mean():.1f}° |
| Paired OOF comparison | PASS | Model minus baseline MAE {interval(real["mae_minus_train_mean"])}° |
| Automated tests | PASS | {suite.get("tests")} passed |{cache_check}
| Figure exports | PASS | {len(names)} PNG and PDF pairs |
"""
    (PROJECT_ROOT / "reports" / filename).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
