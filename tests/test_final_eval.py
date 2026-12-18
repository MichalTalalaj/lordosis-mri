"""Exercise T12 with synthetic records only."""

import json

import pandas as pd
import pytest

from lordosis import evaluate
from lordosis.final_metrics import age_bands, summarize


def test_age_boundaries_and_group_counts():
    rows = pd.DataFrame(
        {
            "age": [39] * 5 + [40, 50, 50, 50, 60] + [61] * 5 + [None],
            "subject_group": range(16),
        }
    )
    assert list(age_bands(rows)) == ["<40"] * 5 + ["40–60"] * 5 + [">60"] * 5 + [
        "Unknown"
    ]
    rows.loc[0, "subject_group"] = 1
    assert list(age_bands(rows)) == ["≤60"] * 10 + [">60"] * 5 + ["Unknown"]
    rows.loc[14, "subject_group"] = 13
    assert set(age_bands(rows)) == {"All known ages", "Unknown"}


def test_final_checks(tmp_path, monkeypatch):
    cohort = pd.DataFrame(
        {"alias": ["a", "b"], "subject_group": ["a", "b"], "ref": [1, 2]}
    )
    cohort.to_csv(tmp_path / "cohort.csv", index=False)
    folder = tmp_path / "resnet18"
    folder.mkdir()
    path = folder / "predictions.csv"
    data = cohort.assign(pred=[2, 2], **{f"fold{k}": k for k in range(5)})
    log = tmp_path / "test.jsonl"
    monkeypatch.setattr(evaluate, "LOG", log)
    cfg = {"resnet18": {}}
    data.head(1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="coverage"):
        summarize(tmp_path, cohort, cfg, True)
    data.assign(pred=1).to_csv(path, index=False)
    with pytest.raises(AssertionError):
        summarize(tmp_path, cohort, cfg, True)
    data.to_csv(path, index=False)
    log.write_text('{"model":"resnet18"}\n' * 2)
    with pytest.raises(ValueError, match="exactly one"):
        summarize(tmp_path, cohort, cfg, True)
    log.write_text('{"model":"resnet18"}\n')
    cohort.assign(age=[40, None], sex=["F", "M"], scanner=["A", None]).to_csv(
        tmp_path / "cohort.csv", index=False
    )
    summarize(tmp_path, cohort, cfg, True)
    result = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert result["overall"]["resnet18"]["mae"]["value"] == 0.5
    assert result["subgroups"]["scanner · Unknown"]["groups"] == 1
    assert not result["subgroups"]["scanner · A"]["metrics"]
