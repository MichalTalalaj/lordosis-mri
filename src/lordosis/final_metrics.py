"""Compute group bootstrap summaries from saved ensemble predictions."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from lordosis import evaluate
from lordosis.metrics import CONFIDENCE, RESAMPLES, bootstrap, paired_mae


def age_bands(rows: pd.DataFrame) -> pd.Series:
    """Merge sparse adjacent bands, keeping the larger outer band separate."""
    age = rows.age
    bands = pd.Series(
        np.select([age < 40, age > 60], ["<40", ">60"], default="40–60"),
        index=rows.index,
    )
    bands[age.isna()] = "Unknown"

    def count(label: str) -> int:
        return rows.loc[bands == label, "subject_group"].nunique()

    left, middle, right = map(count, ("<40", "40–60", ">60"))
    if min(left, middle, right) < 5:
        if left <= right:
            bands = bands.replace({"<40": "≤60", "40–60": "≤60"})
        else:
            bands = bands.replace({">60": "≥40", "40–60": "≥40"})
        if min(map(count, ("≤60", ">60") if left <= right else ("<40", "≥40"))) < 5:
            bands[age.notna()] = "All known ages"
    return bands


def summarize(root: Path, selected: pd.DataFrame, configs: dict, final: bool) -> None:
    """Save validated summaries alongside predictions."""
    summary = calculate(root, selected, configs, final)
    (root / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )


def calculate(root: Path, selected: pd.DataFrame, configs: dict, final: bool) -> dict:
    """Validate coverage from disk, including all constituent predictions."""
    table = pd.read_csv(root / "cohort.csv", dtype={"subject_group": str})
    keys = ["alias", "subject_group"]
    if not table[keys].equals(selected[keys].reset_index(drop=True)):
        raise ValueError("Frozen cohort mismatch")
    groups = table.subject_group.to_numpy()
    ref = table.ref.to_numpy()
    preds = {}
    for model in configs:
        data = pd.read_csv(
            root / model / "predictions.csv", dtype={"subject_group": str}
        )
        if not data[keys + ["ref"]].equals(table[keys + ["ref"]]):
            raise ValueError("Prediction coverage mismatch")
        if model != "train_mean":
            cols = [f"fold{k}" for k in range(5 if final else 1)]
            np.testing.assert_allclose(
                data.pred, data[cols].mean(axis=1, skipna=False), rtol=0, atol=1e-10
            )
        preds[model] = data.pred.to_numpy()
    log = []
    if final:
        log = [
            json.loads(line)["model"] for line in evaluate.LOG.read_text().splitlines()
        ]
        if sorted(log) != sorted(configs):
            raise ValueError("Expected exactly one test use per predictor")
    summary = {
        "resamples": RESAMPLES,
        "confidence": CONFIDENCE,
        "log": log,
        "overall": {m: bootstrap(ref, x, groups) for m, x in preds.items()},
        "paired": {
            f"{a} minus {b}": paired_mae(ref, preds[a], preds[b], groups)
            for a, b in combinations(preds, 2)
        },
    }
    main = table.scanner.mode()
    scanner = table.scanner.where(
        table.scanner.isna() | table.scanner.isin(main.head(1)), "Others"
    )
    subgroups = {}
    for field, values in [
        ("sex", table.sex),
        ("age", age_bands(table)),
        ("scanner", scanner),
    ]:
        labels = values.fillna("Unknown")
        counts = table.groupby(labels).subject_group.nunique()
        compare = field != "scanner" or (
            len(main) > 0
            and min(counts.get("Others", 0), counts.get(main.iloc[0], 0)) >= 5
        )
        for label, n in counts.items():
            idx = (labels == label).to_numpy()
            scores = {}
            if compare and label != "Unknown" and n >= (5 if field == "age" else 2):
                scores = {
                    m: bootstrap(ref[idx], x[idx], groups[idx])
                    for m, x in preds.items()
                }
            subgroups[f"{field} · {label}"] = {
                "groups": int(n),
                "volumes": int(idx.sum()),
                "metrics": scores,
            }
    summary.update(
        groups=table.subject_group.nunique(), volumes=len(table), subgroups=subgroups
    )
    return summary
