"""Evaluate development predictions or run the locked final ensembles."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from lordosis import plotting
from lordosis.config import PROJECT_ROOT
from lordosis.metrics import CONFIDENCE, RESAMPLES, SEED, bootstrap, paired_mae
from lordosis.preprocess_audit import development

RUNS = PROJECT_ROOT / "runs"
BASE = RUNS / "T07"
LOG = RUNS / "TEST_USED.jsonl"


def commit() -> str:
    """Identify the source revision used for evaluation."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def record_test_use(
    model: str, config: dict, *, final: bool, force: bool = False, reason: str = ""
) -> None:
    """Reserve a final evaluation before accessing test records, under a Windows file lock."""
    import msvcrt

    if not final or (force and not reason.strip()):
        raise PermissionError("Requires --final and a nonempty --reason with --force")
    digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a+", encoding="utf-8") as file:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        for line in file:
            entry = json.loads(line)
            if entry["config_hash"] == digest and not force:
                raise PermissionError(
                    "Already evaluated. Repeat requires --force --reason"
                )
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "model": model,
            "config_hash": digest,
            "git_commit": commit(),
            "force": force,
            "reason": reason.strip(),
        }
        file.write(json.dumps(entry) + "\n")


def train_mean(dev: pd.DataFrame) -> pd.DataFrame:
    """Assign each held fold the mean of all other development folds."""
    if (
        not dev.split.eq("train").all()
        or dev[["alias", "subject_group", "fold"]].isna().any().any()
        or not dev.alias.is_unique
        or dev.fold.nunique() < 2
        or dev.groupby("subject_group").fold.nunique().gt(1).any()
    ):
        raise ValueError("Invalid development partition")
    means = {k: dev.loc[dev.fold != k, "LL"].mean() for k in dev.fold.unique()}
    return dev[["alias", "fold"]].assign(pred=dev.fold.map(means))


def align(dev: pd.DataFrame, path: Path) -> np.ndarray:
    """Require one finite prediction per frozen development alias and fold."""
    frame = pd.read_csv(path, dtype={"fold": str})
    if len(frame) != len(dev) or not frame.alias.is_unique:
        raise ValueError("Invalid prediction coverage")
    rows = dev.merge(
        frame[["alias", "fold", "pred"]],
        on=["alias", "fold"],
        how="left",
        validate="one_to_one",
    )
    pred = rows.pred.to_numpy(float)
    if not np.isfinite(pred).all():
        raise ValueError("Missing or invalid prediction for frozen alias and fold")
    return pred


def evaluate(path: Path, model: str, dev: pd.DataFrame) -> dict:
    """Score aligned OOF predictions alongside a fold-specific baseline."""
    baseline = train_mean(dev).pred.to_numpy()
    pred = align(dev, path)
    ref = dev.LL.to_numpy(float)
    groups = dev.subject_group.to_numpy()
    results = {model: bootstrap(ref, pred, groups)}
    if model == "train_mean":
        if not np.allclose(pred, baseline, rtol=0, atol=1e-10):
            raise ValueError("Incorrect baseline")
    else:
        results["train_mean"] = bootstrap(ref, baseline, groups)
        results["mae_minus_train_mean"] = paired_mae(ref, pred, baseline, groups)
    folds = {}
    for label, values in [(model, pred), ("train_mean", baseline)]:
        folds[label] = [
            float(abs(values[dev.fold == k] - ref[dev.fold == k]).mean())
            for k in sorted(dev.fold.unique())
        ]
    config = {
        "model": model,
        "seed": SEED,
        "resamples": RESAMPLES,
        "confidence": CONFIDENCE,
    }
    output = {
        "config": config,
        "git_commit": commit(),
        "versions": {
            "python": sys.version.split()[0],
            **{p: version(p) for p in ("numpy", "pandas", "matplotlib")},
        },
        "volumes": len(dev),
        "groups": dev.subject_group.nunique(),
        "fold_mae": folds,
        "metrics": results,
    }
    path.with_name("metrics.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    prefix = f"OOF_{model}"
    plotting.bland_altman(ref, pred, model, prefix + "_agreement")
    plotting.reference_plot(ref, pred, model, prefix + "_scatter")
    plotting.reference_plot(ref, pred, model, prefix + "_residual", residual=True)
    plotting.fold_boxplot(folds, prefix + "_folds")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--model", choices=list(plotting.MODEL_COLORS), default="train_mean"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    if (args.force or args.reason) and not (
        args.final and args.force and args.reason.strip()
    ):
        parser.error("Overrides require --final --force --reason")
    if args.final or args.smoke:
        if args.predictions or args.model != "train_mean":
            parser.error("Ensemble evaluation always runs all predictors")
        from lordosis.final_eval import run

        run(final=args.final, force=args.force, reason=args.reason)
        return
    if args.predictions and not args.predictions.resolve().is_relative_to(
        RUNS.resolve()
    ):
        parser.error("Keep prediction files under runs/")
    dev = development()
    if args.predictions:
        evaluate(args.predictions, args.model, dev)
    elif args.model == "train_mean":
        BASE.mkdir(parents=True, exist_ok=True)
        (BASE / "DONE").unlink(missing_ok=True)
        path = BASE / "predictions.csv"
        train_mean(dev).to_csv(path, index=False)
        evaluate(path, args.model, dev)
        (BASE / "DONE").touch()
    else:
        parser.error("Provide --predictions for a model")


if __name__ == "__main__":
    main()
