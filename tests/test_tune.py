"""Exercise layer selection, study recovery and development isolation."""

import json
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
import torch

from lordosis import dino, tune


def test_layer_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dino, "SHAPE", (1, 1, 2))
    states = tuple(torch.tensor([[[999.0], [i], [i + 1]]]) for i in range(13))
    for name, value in zip(dino.LAYERS, [12, 9, 5, 10.5], strict=True):
        grid = dino.layer_grid(states, name, torch.nn.Identity())
        assert grid.flatten().tolist() == [value, value + 1]


def test_resume_and_mean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = pd.DataFrame(
        {
            "alias": list("abcde"),
            "subject_group": list("ABCDE"),
            "fold": list("01234"),
            "split": "train",
            "LL": range(5),
        }
    )
    monkeypatch.setattr(tune, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "CONFIGS", tmp_path)
    monkeypatch.setattr(
        tune,
        "defaults",
        lambda model: {
            "model": model,
            "head_lr": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 16,
            "dropout": 0.5,
            "augment": "none",
        },
    )
    monkeypatch.setattr(dino, "prepare_layers", lambda *args: {})
    calls = []

    def fit(train, val, k, cfg, *args, **kwargs):
        assert set(train.subject_group).isdisjoint(val.subject_group)
        calls.append(k)
        return {"val_mae": float(k)}

    def refit(dev, cfg, out, *args):
        for k in range(5):
            folder = out / f"fold{k}"
            folder.mkdir(parents=True, exist_ok=True)
            tune.save(folder / "metrics.json", {"val_mae": k})

    monkeypatch.setattr(tune, "fit_fold", fit)
    monkeypatch.setattr(tune, "run_cv", refit)

    def run(rows, budget):
        tune.tune(rows, "dino_frozen", False, budget, 1, StringIO())

    with pytest.raises(ValueError):
        run(dev.assign(split="test"), 4)
    run(dev, 4)
    run(dev, 4)
    assert calls == list(range(5)) * 4
    run(dev, 5)
    assert calls == list(range(5)) * 5
    study = json.loads((tmp_path / "optuna/dino_frozen/study.json").read_text())
    assert study["mean_mae"] == 2
    assert {t["params"]["layer"] for t in study["trials"]} == set(dino.LAYERS)
    with pytest.raises(ValueError, match="inputs changed"):
        run(dev.assign(LL=0), 6)
