"""Run resumable development CV and its shuffled-label control."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TextIO

import numpy as np
import pandas as pd
import yaml

from lordosis.evaluate import RUNS, align, commit, train_mean
from lordosis.metrics import bootstrap, paired_mae
from lordosis.preprocess_audit import development
from lordosis.train import fit_fold


def save(path: Path, data: dict) -> None:
    """Publish only complete JSON files, including fold completion records."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def partition(
    dev: pd.DataFrame, k: int, smoke: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reject invalid partitions before constructing either loader."""
    if (
        not dev.split.eq("train").all()
        or not dev.alias.is_unique
        or dev.subject_group.isna().any()
        or dev.groupby("subject_group").fold.nunique().ne(1).any()
        or set(dev.fold) != set(map(str, range(5)))
        or not np.isfinite(dev.LL).all()
    ):
        raise ValueError("Invalid development folds")
    held = dev.fold == str(k)
    train, val = dev[~held], dev[held]
    return (train.head(16), val.head(5)) if smoke else (train, val)


def scores(rows: pd.DataFrame, path: Path, baseline: np.ndarray) -> dict:
    """Verify coverage and compare matched model and training-mean errors."""
    pred = align(rows, path)
    ref = rows.LL.to_numpy()
    groups = rows.subject_group.to_numpy()
    return {
        "model": bootstrap(ref, pred, groups),
        "train_mean": bootstrap(ref, baseline, groups),
        "mae_minus_train_mean": paired_mae(ref, pred, baseline, groups),
    }


def run_cv(
    dev: pd.DataFrame, cfg: dict, root: Path, smoke: bool, restart: bool, log: TextIO
) -> dict:
    """Keep control and original predictions in separate run directories."""
    root.mkdir(exist_ok=True, parents=True)
    folds = [0] if smoke else list(range(5))
    metadata = {
        "config": cfg,
        "git_commit": commit(),
        "python": sys.version.split()[0],
        "versions": {
            p: version(p) for p in ("torch", "torchvision", "numpy", "pandas", "scipy")
        },
        "development": dev[["alias", "fold", "subject_group", "LL"]].to_dict("records"),
    }
    if cfg.get("model") in ("dino_frozen", "dino_ft2"):
        metadata["versions"]["transformers"] = version("transformers")
    info = root / "run.json"
    if info.exists() and not restart and json.loads(info.read_text()) != metadata:
        raise ValueError("Run inputs changed. Use --restart to retrain all folds.")
    (root / "DONE").unlink(missing_ok=True)
    if restart:
        for k in folds:
            (root / f"fold{k}/metrics.json").unlink(missing_ok=True)
    save(info, metadata)
    paths = []
    for k in folds:
        train, val = partition(dev, k, smoke)
        folder = root / f"fold{k}"
        folder.mkdir(exist_ok=True)
        final = folder / "metrics.json"
        path = folder / "predictions.csv"
        if not final.exists():
            result = fit_fold(train, val, k, cfg, folder, log)
            result["metrics"] = scores(val, path, np.full(len(val), train.LL.mean()))
            save(final, result)
        else:
            align(val, path)
            if not all(
                (folder / name).is_file()
                for name in ("best.pt", "epochs.csv", "train.csv")
            ):
                raise ValueError("Missing fold artifacts. Use --restart")
        paths.append(path)
    output = root / "predictions.csv"
    pd.concat([pd.read_csv(p) for p in paths]).to_csv(output, index=False)
    pooled = (
        scores(val, output, np.full(len(val), train.LL.mean()))
        if smoke
        else scores(dev, output, train_mean(dev).pred.to_numpy())
    )
    save(root / "metrics.json", pooled)
    (root / "DONE").touch()
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    dev = development()[["alias", "subject_group", "split", "fold", "LL"]]
    partition(dev, 0, args.smoke)
    if not dev.subject_group.is_unique:
        raise ValueError("Patient permutation requires one angle per group")
    cfg = yaml.safe_load(args.config.read_text())
    if args.smoke:
        cfg["epochs"] = 2
    root = RUNS / (cfg["model"] + ("_smoke" if args.smoke else ""))
    logs = RUNS / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    (root / "DONE").unlink(missing_ok=True)
    start = perf_counter()
    extra = {}
    task = "T10" if cfg["model"] == "dino_ft2" else "T08"
    if cfg["model"] == "dino_frozen":
        from lordosis.dino import prepare

        task = "T09"
        selected = pd.concat(partition(dev, 0, True)) if args.smoke else dev
        extra["features"] = prepare(selected, cfg)
    with (logs / f"{task}_{root.name}.log").open("a", encoding="utf-8") as log:
        for mode in ("original", "shuffled"):
            rows = dev.copy()
            if mode == "shuffled":
                rows["LL"] = np.random.default_rng(cfg["seed"]).permutation(dev.LL)
            pooled = run_cv(rows, cfg, root / mode, args.smoke, args.restart, log)
            if (
                mode == "shuffled"
                and not args.smoke
                and pooled["mae_minus_train_mean"]["ci"][1] < 0
            ):
                raise RuntimeError(
                    "Shuffled labels clearly beat training mean. Investigate leakage."
                )
    save(
        root / "summary.json",
        {
            "seconds": perf_counter() - start,
            "config": cfg,
            "git_commit": commit(),
            **extra,
        },
    )
    (root / "DONE").touch()


if __name__ == "__main__":
    main()
