"""Exercise allocation, review handling and freeze protection."""

from pathlib import Path

import pandas as pd
import pytest

from lordosis.splits import CACHE, FROZEN, assign, cohort, freeze, verify


def test_frozen_split() -> None:
    if not (CACHE / "labels_auto.csv").exists():
        pytest.skip("Private cohort unavailable")
    data, _, _ = cohort(CACHE)
    saved = pd.read_csv(FROZEN, dtype=str)
    verify(data, saved)
    pd.testing.assert_frame_equal(saved, assign(data))
    assert sorted(data.alias) == sorted(saved.alias.unique()) and saved.alias.is_unique
    assert saved.groupby("subject_group")[["split", "fold"]].nunique().eq(1).all().all()
    assert saved.loc[saved.split == "test", "fold"].eq("-").all()
    bins = pd.qcut(data.LL, 5, labels=False)
    assert (
        bins[saved.split == "test"]
        .value_counts()
        .reindex(range(5), fill_value=0)
        .between(4, 5)
        .all()
    )


def test_group_guard(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "alias": range(100),
            "subject_group": [i // 2 for i in range(100)],
            "LL": range(100),
        }
    )
    saved = assign(data)
    verify(data, saved)
    assert saved.groupby("subject_group").fold.nunique().max() == 1
    test = saved.index[saved.split == "test"]
    train = saved.index[saved.split == "train"]
    with pytest.raises(ValueError, match="training alias"):
        verify(data, saved, (test[0],))
    for index, col, value in [
        (test, "fold", "0"),
        (train, "split", "test"),
        (train, "fold", str((int(saved.loc[train[0], "fold"]) + 1) % 5)),
    ]:
        bad = saved.copy()
        bad.loc[index[0], col] = value
        with pytest.raises(ValueError, match="leakage"):
            verify(data, bad)
    bad = saved.copy()
    bad.loc[test, "fold"] = "0"
    with pytest.raises(ValueError, match="Invalid split"):
        verify(data, bad)
    for bad in [saved.iloc[1:], pd.concat([saved, saved.iloc[:1]])]:
        with pytest.raises(ValueError, match="coverage"):
            verify(data, bad)
    path = tmp_path / "frozen.csv"
    path.write_text("alias\nP001\n")
    with pytest.raises(ValueError, match="Frozen"):
        freeze(path, saved)
    assert path.read_text() == "alias\nP001\n"


def test_optional_review(tmp_path: Path) -> None:
    aliases = ["P001", "P002", "P003"]
    pd.DataFrame(
        {
            "alias": aliases,
            "subject_group": aliases,
            "usable": True,
            "exclude_reason": "",
        }
    ).to_csv(tmp_path / "manifest.csv", index=False)
    pd.DataFrame(
        {
            "alias": aliases,
            "included": [True, True, False],
            "LL": [40, 50, 60],
            "flags": ["", "", "failure"],
        }
    ).to_csv(tmp_path / "labels_auto.csv", index=False)
    assert cohort(tmp_path)[0].LL.tolist() == [40, 50]
    (tmp_path / "qc").mkdir()
    (tmp_path / "qc/review.csv").write_text(
        "alias,LL,verdict\nP001,99,\nP002,99,exclude\nP003,99,keep\n"
    )
    data, flow, checked = cohort(tmp_path)
    assert checked == 2 and flow[-1][1] == 1 and data.LL.tolist() == [40]
