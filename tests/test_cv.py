"""Exercise fold isolation and interruption recovery without patient data."""

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lordosis import cv
from lordosis.train import target_scale


@pytest.fixture
def dev() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "alias": [f"P{i:03}" for i in range(10)],
            "subject_group": range(10),
            "split": "train",
            "fold": list("01234" * 2),
            "LL": np.arange(10, dtype=float),
        }
    )


def test_isolation(dev: pd.DataFrame) -> None:
    train, val = cv.partition(dev, 0, False)
    assert set(train.subject_group).isdisjoint(val.subject_group)
    dev.loc[dev.fold == "0", "LL"] = 1000
    expected = np.array([1, 2, 3, 4, 6, 7, 8, 9])
    assert target_scale(cv.partition(dev, 0, False)[0]) == pytest.approx(
        (expected.mean(), expected.std())
    )
    with pytest.raises(ValueError):
        cv.partition(dev.assign(split="test"), 0, False)
    dev.loc[0, "subject_group"] = 1
    with pytest.raises(ValueError):
        cv.partition(dev, 0, False)


def test_resume(
    dev: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_fit(train, val, k, cfg, folder, log):
        calls.append(k)
        val.assign(pred=train.LL.mean()).to_csv(folder / "predictions.csv", index=False)
        for name in ("best.pt", "train.csv", "epochs.csv"):
            (folder / name).touch()
        return {}

    monkeypatch.setattr(cv, "fit_fold", fake_fit)
    monkeypatch.setattr(
        cv, "scores", lambda rows, path, baseline: {"n": len(cv.align(rows, path))}
    )

    def run(restart=False):
        return cv.run_cv(dev, {}, tmp_path, False, restart, StringIO())

    assert run() == {"n": len(dev)}
    assert (tmp_path / "DONE").exists()
    (tmp_path / "fold2/metrics.json").unlink()
    run()
    assert calls == [0, 1, 2, 3, 4, 2]
    run(True)
    assert calls[6:] == list(range(5))
    dev.loc[0, "LL"] = 100
    with pytest.raises(ValueError, match="inputs changed"):
        run()
