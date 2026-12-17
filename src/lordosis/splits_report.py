"""Aggregate T05 tables and figures from cohort and allocation records."""

import pandas as pd

from lordosis.plotting import FINAL, split_figures
from lordosis.splits import FOLDS, HOLDOUT, SEED


def characteristics(data: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> str:
    """Save matching CSV and Markdown tables with explicit missing counts."""

    def describe(frame: pd.DataFrame) -> dict[str, str]:
        age = frame.age
        years = frame.study_year
        ll = frame.LL
        rows = {
            "Volumes": str(len(frame)),
            "Subject groups": str(frame.subject_group.nunique()),
            "Age in years, median (IQR)": f"{age.median():.1f} ({age.quantile(0.25):.1f}–{age.quantile(0.75):.1f})",
            "Age missing": str(age.isna().sum()),
        }
        for col, name in [
            ("sex", "Sex"),
            ("manufacturer", "Manufacturer"),
            ("model", "Scanner"),
            ("field_strength_T", "Field strength (T)"),
        ]:
            for value in sorted(data[col].dropna().unique()):
                rows[f"{name} · {value}"] = str(frame[col].eq(value).sum())
            rows[f"{name} missing"] = str(frame[col].isna().sum())
        rows.update(
            {
                "Study years": f"{years.min():.0f}–{years.max():.0f}",
                "Study year missing": str(years.isna().sum()),
                "LL in degrees, mean (SD)": f"{ll.mean():.1f} ({ll.std():.1f})",
                "LL in degrees, range": f"{ll.min():.1f}–{ll.max():.1f}",
            }
        )
        return rows

    table = pd.DataFrame(
        {
            "Overall": describe(data),
            "Development": describe(dev),
            "Test": describe(test),
        }
    )
    path = FINAL / "tables/characteristics"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.index.name = "Characteristic"
    table.to_csv(path.with_suffix(".csv"))
    lines = [
        "| Characteristic | Overall | Development | Test |",
        "|---|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in table.itertuples(name=None))
    md = "\n".join(lines) + "\n"
    path.with_suffix(".md").write_text(md, encoding="utf-8")
    return md


def report(
    data: pd.DataFrame,
    flow: list[tuple[str, int, str]],
    checked: int,
    checks: dict[str, str],
) -> None:
    """Publish descriptive statistics without model evaluation."""
    dev = data[data.split == "train"]
    test = data[data.split == "test"]
    folds = dev.fold.value_counts().sort_index().to_dict()
    split_figures(flow, folds, dev.LL.to_numpy(), test.LL.to_numpy())
    table = characteristics(data, dev, test)
    verification = "\n".join(
        f"| {name} | PASS | {value} |" for name, value in checks.items()
    )
    text = f"""# Dataset and validation plan

Of {flow[0][1]} folders, {len(data)} scans met the inclusion rules. The team can use {len(dev)} scans for model development and has reserved {len(test)} for final testing.

## Participant flow

![Participant flow](final/figures/T05_flow.png)

Each excluded scan counts once, under its first recorded geometry flag where applicable.
The optional review recorded {checked} explicit verdicts and removed {flow[-2][1] - flow[-1][1]} additional scans.
Blank or absent verdicts leave eligibility unchanged and cannot confirm that a scan was reviewed.

We used all eligible data without a formal sample-size calculation.
**[TEAM TO FILL: any justification required by the course]**

## Allocation

We divided subject groups into quintiles by mean lumbar lordosis (LL) and reserved {HOLDOUT:.0%} of groups by stratified random sampling.
StratifiedGroupKFold used the same quintiles to divide the remaining groups into {FOLDS} folds.
Both steps used seed {SEED}. Each fold serves once as validation while the others supply training data.
The [frozen assignments](../splits/splits.csv) label development rows as train.

## Characteristics

Counts refer to scans unless marked as groups. Age brackets show the lower and upper quartiles.
Missing values are omitted from numerical summaries.

{table}
![Reference angle distributions](final/figures/T05_angles.png)

Regenerate with `uv run python -m lordosis.splits`.

## Verification

| Check | Result | Evidence |
|---|---|---|
{verification}
"""
    (FINAL.parent / "T05_splits.md").write_text(text, encoding="utf-8")
    print(verification)
