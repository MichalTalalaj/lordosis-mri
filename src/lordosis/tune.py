"""Profile development training and tune one model at a time."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TextIO

import numpy as np
import optuna
import pandas as pd
import torch
import yaml

from lordosis import dino
from lordosis.config import PROJECT_ROOT
from lordosis.cv import partition, run_cv, save
from lordosis.evaluate import RUNS, commit
from lordosis.preprocess_audit import development
from lordosis.train import fit_fold

BUDGET = {"resnet18": 25, "dino_frozen": 100, "dino_ft2": 6}
CONFIGS = PROJECT_ROOT / "configs"


def defaults(model: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{model}.yaml").read_text())


def profile(dev: pd.DataFrame, root: Path, log: TextIO) -> dict:
    """Compare warmed epochs on the identical full development fold."""
    train, val = partition(dev, 0, False)
    results = {}
    threads = torch.get_num_threads()
    for model in ("resnet18", "dino_ft2"):
        results[model] = {}
        for mode in ("before", "after"):
            cfg = dict(
                defaults(model),
                epochs=2,
                threads=threads if mode == "before" else 1,
                pin_memory=mode == "after",
            )
            folder = root / model / mode
            folder.mkdir(parents=True, exist_ok=True)
            samples = folder / "gpu.csv"
            with samples.open("w") as out:
                proc = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "200",
                    ],
                    stdout=out,
                )
                try:
                    record = fit_fold(train, val, 0, cfg, folder, log, search=True)[
                        "timing"
                    ]
                finally:
                    proc.terminate()
                    proc.wait()
            values = [
                int(s) for s in samples.read_text().splitlines() if s.strip().isdigit()
            ]
            if not values:
                raise RuntimeError("Missing GPU utilisation")
            # Keep the trailing samples covering the warmed epoch, excluding startup.
            values = values[-max(1, round(record["seconds"] / 0.2)) :]
            results[model][mode] = dict(
                record, gpu_pct=float(np.mean(values)), samples=len(values), config=cfg
            )
            if mode == "before" and record["train_wait_s"] <= record["train_compute_s"]:
                results[model]["after"] = dict(results[model]["before"], unchanged=True)
                break
        for key in ("train_mae", "val_mae"):
            if not np.isclose(
                results[model]["before"][key], results[model]["after"][key], atol=1e-4
            ):
                raise ValueError(f"Loader changed {model} {key}")
        results[model]["selected"] = min(
            ("before", "after"), key=lambda mode: results[model][mode]["seconds"]
        )
    results["git_commit"] = commit()
    results["versions"] = {
        p: version(p) for p in ("torch", "torchvision", "transformers", "numpy")
    }
    save(root / "profile.json", results)
    return results


def suggest(trial: optuna.Trial, model: str) -> dict:
    """Small conditional search with a fixed augmentation policy."""
    params = {
        "head_lr": trial.suggest_float("head_lr", 0.0001, 0.003, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_categorical("dropout", [0.0, 0.25, 0.5]),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16]),
        "loss": trial.suggest_categorical("loss", ["smooth_l1", "mse"]),
    }
    if params["loss"] == "smooth_l1":
        params["beta"] = trial.suggest_categorical("beta", [0.5, 1.0])
    if model != "resnet18":
        params["width"] = trial.suggest_categorical("width", [128, 256])
    if model == "dino_frozen":
        params["layer"] = trial.suggest_categorical("layer", dino.LAYERS)
    else:
        lr = defaults(model)["backbone_lr"]
        params["backbone_lr"] = trial.suggest_float(
            "backbone_lr", lr / 5, lr * 2, log=True
        )
    return params


def tune(
    dev: pd.DataFrame, model: str, smoke: bool, budget: int, hours: float, log: TextIO
) -> None:
    """Resume a single local study, then regenerate its winning fold models."""
    partition(dev, 0, smoke)
    base = RUNS / ("optuna_smoke" if smoke else "optuna")
    root = base / model
    root.mkdir(exist_ok=True, parents=True)
    (root / "DONE").unlink(missing_ok=True)
    cfg = defaults(model)
    if smoke:
        cfg["epochs"] = 2
    if model == "dino_frozen":
        selected = pd.concat(partition(dev, 0, True)) if smoke else dev
        created = dino.prepare_layers(selected, cfg)
        print(f"Cached new grids {created}", flush=True)
    else:
        path = base / "profile.json"
        profiles = (
            json.loads(path.read_text()) if path.exists() else profile(dev, base, log)
        )
        for key in ("threads", "pin_memory"):
            chosen = profiles[model]["selected"]
            cfg[key] = profiles[model][chosen]["config"][key]
    inputs = {
        "config": cfg,
        "development": dev[["alias", "fold", "subject_group", "LL"]].to_dict("records"),
        "versions": {
            p: version(p)
            for p in (
                "optuna",
                "torch",
                "torchvision",
                "transformers",
                "numpy",
                "pandas",
                "scipy",
            )
        },
    }
    study = optuna.create_study(
        study_name=model,
        storage=f"sqlite:///{(root / 'study.db').as_posix()}",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4),
        direction="minimize",
        load_if_exists=True,
    )
    if study.user_attrs.get("inputs", inputs) != inputs:
        raise ValueError("Study inputs changed")
    study.set_user_attr("inputs", inputs)
    save(
        root / "run.json", dict(inputs, git_commit=commit(), budget=budget, hours=hours)
    )
    state = optuna.trial.TrialState
    for old in study.get_trials(states=(state.RUNNING,)):
        study.tell(old.number, state=state.FAIL)
    if model == "dino_frozen":
        for layer in dino.LAYERS[: 2 if smoke else 4]:
            if not any(
                t.params.get(
                    "layer", t.system_attrs.get("fixed_params", {}).get("layer")
                )
                == layer
                for t in study.get_trials(states=(state.COMPLETE, state.WAITING))
            ):
                study.enqueue_trial(
                    dict(
                        layer=layer,
                        width=256,
                        loss="smooth_l1",
                        beta=1.0,
                        **{
                            k: cfg[k]
                            for k in (
                                "head_lr",
                                "weight_decay",
                                "batch_size",
                                "dropout",
                            )
                        },
                    ),
                    skip_if_exists=False,
                )

    def objective(trial: optuna.Trial) -> float:
        config = dict(cfg, **suggest(trial, model))
        trial.set_user_attr("git_commit", commit())
        errors = []
        for k in range(1 if smoke else 5):
            train, val = partition(dev, k, smoke)
            folder = root / f"trial{trial.number}" / f"fold{k}"
            folder.mkdir(parents=True, exist_ok=True)
            result = fit_fold(train, val, k, config, folder, log, search=True)
            save(folder / "result.json", result)
            errors.append(result["val_mae"])
            trial.set_user_attr("fold_mae", errors)
            trial.report(float(np.mean(errors)), step=k)
            if k < 4 and not smoke and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(errors))

    start = perf_counter()
    initial = len(study.get_trials(states=(state.COMPLETE, state.PRUNED)))

    def progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        n = len(study.get_trials(states=(state.COMPLETE, state.PRUNED)))
        elapsed = perf_counter() - start
        eta = max(
            0, min(hours * 3600 - elapsed, elapsed * (budget - n) / (n - initial))
        )
        line = f"{model} trial {n}/{budget} {trial.state.name} MAE {trial.value:.3f} best {study.best_value:.3f} ETA {eta / 60:.1f} min"
        print(line, flush=True)
        print(line, file=log, flush=True)

    if budget > initial:
        study.optimize(
            objective,
            n_trials=budget - initial,
            timeout=hours * 3600,
            callbacks=[progress],
        )
    best = dict(cfg, **study.best_params)
    save(
        root / "study.json",
        {
            "best_trial": study.best_trial.number,
            "mean_mae": study.best_value,
            "trials": [
                {
                    "number": t.number,
                    "state": t.state.name,
                    "params": t.params,
                    "mae": t.value,
                    "folds": t.user_attrs.get("fold_mae"),
                }
                for t in study.trials
            ],
        },
    )
    out = root / "oof"
    previous = out / "run.json"
    restart = False
    if previous.exists():
        prior = json.loads(previous.read_text())
        restart = prior["config"] != best or prior["git_commit"] != commit()
    run_cv(dev, best, out, smoke, restart, log)
    errors = [
        json.loads((out / f"fold{k}/metrics.json").read_text())["val_mae"]
        for k in range(1 if smoke else 5)
    ]
    save(root / "refit.json", {"fold_mae": errors, "mean_mae": float(np.mean(errors))})
    dest = root if smoke else CONFIGS / "final"
    dest.mkdir(exist_ok=True)
    path = dest / f"{model}.yaml"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(best, sort_keys=False))
    tmp.replace(path)
    (root / "DONE").touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BUDGET, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--timeout-hours", type=float, default=4.0)
    args = parser.parse_args()
    if args.timeout_hours <= 0 or (args.trials is not None and args.trials < 1):
        parser.error("Budgets must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev = development()[["alias", "subject_group", "fold", "split", "LL"]]
    logs = RUNS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"T11_{args.model}.log").open("a", encoding="utf-8") as log:
        tune(
            dev,
            args.model,
            args.smoke,
            2 if args.smoke else args.trials or BUDGET[args.model],
            args.timeout_hours,
            log,
        )


if __name__ == "__main__":
    main()
