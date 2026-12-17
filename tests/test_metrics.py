"""Independent checks for grouped uncertainty, OOF alignment and test access."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lordosis import evaluate as ev
from lordosis import plotting
from lordosis.metrics import bootstrap, metrics, paired_mae


def test_hand_calculation() -> None:
    # Errors -1, 1, 3. Predictions are affine in reference.
    assert metrics([1, 2, 3], [0, 3, 6]) == pytest.approx(
        {
            "mae": 5 / 3,
            "rmse": np.sqrt(11 / 3),
            "bias": 1,
            "sd": 2,
            "loa_low": -2.92,
            "loa_high": 4.92,
            "pearson_r": 1,
        }
    )
    assert metrics([1, 2, 3], [1, 3, 2])["pearson_r"] == pytest.approx(0.5)
    for invalid in ([1], [1, np.nan], [1, 2, 3]):
        with pytest.raises(ValueError):
            metrics([1, 2], invalid)


def test_known_distribution() -> None:
    # Ten independent Bernoulli observations. Binomial(10, .5) quantiles are 2 and 8.
    ref = np.zeros(10)
    pred = np.repeat([0, 1], 5)
    result = bootstrap(ref, pred, np.arange(10))
    assert result == bootstrap(ref, pred, np.arange(10))
    assert result["mae"] == {"value": 0.5, "ci": [0.2, 0.8], "valid_draws": 2000}
    assert result["pearson_r"] == {"value": None, "ci": None, "valid_draws": 0}


def test_group_pairing() -> None:
    ref = [0, 0, 0]
    groups = ["a", "a", "b"]
    # Whole blocks yield MAE 2, 4 or 8. Individual draws could yield zero.
    assert bootstrap(ref, [0, 4, 8], groups)["mae"] == {
        "value": 4,
        "ci": [2, 8],
        "valid_draws": 2000,
    }
    assert paired_mae(ref, [0, 4, 8], [1, 5, 9], groups) == {
        "value": -1,
        "ci": [-1, -1],
        "valid_draws": 2000,
    }
    assert paired_mae(ref, [0, 4, 8], ref, groups)["ci"] == [2, 8]


def test_test_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "test.jsonl"
    monkeypatch.setattr(ev, "LOG", log)
    cfg = {"seed": 42, "size": 448}
    with pytest.raises(PermissionError):
        ev.record_test_use("example", cfg, final=False)
    assert not log.exists()
    ev.record_test_use("example", cfg, final=True)
    for kwargs in ({}, {"reason": "alone"}, {"force": True, "reason": " "}):
        with pytest.raises(PermissionError):
            ev.record_test_use(
                "example", dict(reversed(list(cfg.items()))), final=True, **kwargs
            )
    ev.record_test_use(
        "example", cfg, final=True, force=True, reason="synthetic repeat"
    )
    first, last = map(json.loads, log.read_text().splitlines())
    assert first["config_hash"] == last["config_hash"]
    assert last["reason"] == "synthetic repeat" and last["force"]
    assert first["timestamp"] and first["git_commit"] and first["model"] == "example"


def test_oof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = pd.DataFrame(
        {
            "alias": list("abcd"),
            "subject_group": list("aabc"),
            "fold": list("0012"),
            "split": "train",
            "LL": [1, 3, 5, 7],
        }
    )
    frame = ev.train_mean(dev)
    assert frame.pred.tolist() == [6, 6, 11 / 3, 3]
    path = tmp_path / "predictions.csv"
    for column, value in [
        ("alias", "unknown"),
        ("alias", "b"),
        ("fold", "2"),
        ("pred", np.inf),
    ]:
        bad = frame.copy()
        bad.loc[0, column] = value
        bad.to_csv(path, index=False)
        with pytest.raises(ValueError):
            ev.align(dev, path)
    frame["pred"] = dev.LL
    frame.iloc[::-1].to_csv(path, index=False)
    monkeypatch.setattr(plotting, "FINAL", tmp_path)
    monkeypatch.setattr(plotting, "FIGURES", tmp_path / "figures")
    ev.evaluate(path, "resnet18", dev)
    result = json.loads((tmp_path / "metrics.json").read_text())["metrics"]
    assert result["resnet18"]["mae"]["value"] == 0
    assert (
        result["mae_minus_train_mean"]["value"] == -result["train_mean"]["mae"]["value"]
    )
    plotting.training_curves([3, 2], [4, 3], "resnet18", "curve")
    plotting.characteristics_histogram(dev.LL.to_numpy(), "LL (degrees)", "hist")
    plotting.flow_diagram([("Eligible", 5, "")], {"0": 2, "1": 1, "2": 1}, 4, 1, "flow")
    catalogue = (tmp_path / "FIGURES.md").read_text(encoding="utf-8")
    for ext in ["pdf", "png"]:
        files = list(plotting.FIGURES.glob("*." + ext))
        assert len(files) == 7 and all(
            f.name in catalogue and f.stat().st_size for f in files
        )
