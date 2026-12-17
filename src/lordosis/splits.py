"""Build the eligible cohort and freeze group assignments without reading scans."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from lordosis.config import PROJECT_ROOT

CACHE = PROJECT_ROOT / "cache"
FROZEN = PROJECT_ROOT / "splits/splits.csv"
SEED = 42
FOLDS = 5
HOLDOUT = 0.2


def cohort(cache: Path) -> tuple[pd.DataFrame, list[tuple[str, int, str]], int]:
    """Apply exclusions in order. Only verdicts can affect inclusion."""
    manifest = pd.read_csv(cache / "manifest.csv")
    labels = pd.read_csv(cache / "labels_auto.csv")
    if (
        not manifest.alias.str.fullmatch(r"P\d{3}").all()
        or manifest.alias.duplicated().any()
    ):
        raise ValueError("Invalid manifest aliases")
    flow = [("Folders", len(manifest), "")]
    remaining = manifest
    for stage, reason in [
        ("Sagittal image", "missing sagittal image"),
        ("Image and mask", "missing mask"),
        ("Non-duplicate pairs", "duplicate image"),
    ]:
        remaining = remaining[~remaining.exclude_reason.isin([reason])]
        flow.append((stage, len(remaining), reason))
    if not remaining.equals(manifest[manifest.usable]) or set(remaining.alias) != set(
        labels.alias
    ):
        raise ValueError("Manifest and automatic labels disagree")
    pairs = remaining.merge(labels, on="alias", validate="one_to_one")
    included = pairs[pairs.included]
    reasons = (
        pairs.loc[~pairs.included, "flags"]
        .str.split("|", regex=False)
        .str[0]
        .value_counts()
    )
    if reasons.sum() != len(pairs) - len(included):
        raise ValueError("Missing geometry exclusion reason")
    flow.append(
        (
            "Valid geometry",
            len(included),
            ", ".join(f"{n} {flag.replace('_', ' ')}" for flag, n in reasons.items()),
        )
    )
    review = cache / "qc/review.csv"
    checked = 0
    if review.exists():
        rows = pd.read_csv(review, keep_default_na=False)
        verdict = rows.verdict.str.strip().str.lower()
        if (
            rows.alias.duplicated().any()
            or not rows.alias.isin(labels.alias).all()
            or not verdict.isin(["", "keep", "exclude"]).all()
        ):
            raise ValueError("Invalid review aliases or verdicts")
        checked = int(verdict.ne("").sum())
        included = included[~included.alias.isin(rows.alias[verdict == "exclude"])]
    flow.append(("After optional review", len(included), "review exclusions"))
    if (
        not np.isfinite(included.LL).all()
        or not included.subject_group.str.fullmatch(r"P\d{3}", na=False).all()
    ):
        raise ValueError("Missing angle or invalid group")
    return included.sort_values("alias").reset_index(drop=True), flow, checked


def assign(data: pd.DataFrame) -> pd.DataFrame:
    """Stratify groups by mean angle, retaining the same bins for CV."""
    means = data.groupby("subject_group").LL.mean()
    bins = pd.qcut(means, 5, labels=False)
    dev, test = train_test_split(
        means.index, test_size=HOLDOUT, stratify=bins, random_state=SEED
    )
    result = data[["alias", "subject_group"]].copy()
    result["split"] = np.where(result.subject_group.isin(test), "test", "train")
    result["fold"] = "-"
    groups = result.loc[result.subject_group.isin(dev), "subject_group"]
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(cv.split(groups, groups.map(bins), groups)):
        result.loc[groups.index[valid], "fold"] = str(fold)
    return result


def verify(
    data: pd.DataFrame, splits: pd.DataFrame, training_aliases: tuple[str, ...] = ()
) -> dict[str, str]:
    """Reject missing aliases, changed groups, leakage and invalid fold membership."""
    expected = data.set_index("alias").subject_group.sort_index()
    actual = splits.set_index("alias").subject_group.sort_index()
    if not actual.index.is_unique or not actual.equals(expected):
        raise ValueError("Alias coverage or group mismatch")
    if (
        splits.groupby("subject_group")[["split", "fold"]]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Group leakage")
    train = splits[splits.split == "train"]
    test = splits[splits.split == "test"]
    if (
        len(train) + len(test) != len(data)
        or set(train.fold) != set(map(str, range(FOLDS)))
        or set(test.fold) != {"-"}
    ):
        raise ValueError("Invalid split or fold")
    if not set(training_aliases).issubset(train.alias):
        raise ValueError("Test or unknown training alias")
    groups = data.subject_group.nunique()
    if test.subject_group.nunique() != np.ceil(groups * HOLDOUT):
        raise ValueError("Incorrect hold-out size")
    return {
        "Eligible aliases present exactly once with original group": f"{len(actual)} of {len(data)}",
        "Groups confined to one partition and fold": f"{groups} of {groups}",
        "Test groups held out": f"{test.subject_group.nunique()} of {groups}",
        "Test aliases without a fold": f"{len(test)} of {len(test)}",
        "Development aliases with valid folds": f"{len(train)} across {FOLDS} folds",
    }


def freeze(path: Path, assignments: pd.DataFrame) -> pd.DataFrame:
    """Create once and check saved assignments against deterministic regeneration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        assignments.to_csv(path, index=False, mode="x", lineterminator="\n")
    saved = pd.read_csv(path, dtype=str)
    if not saved.equals(assignments):
        raise ValueError(
            "Frozen split differs from regenerated split. File left unchanged."
        )
    return saved


def main() -> None:
    """Regenerate the cohort and aggregate report, protecting existing assignments."""
    from lordosis.splits_report import report

    data, flow, checked = cohort(CACHE)
    assignments = assign(data)
    verify(data, assignments)
    saved = freeze(FROZEN, assignments)
    checks = verify(data, saved)
    checks["Saved assignments match regeneration"] = f"{len(saved)} rows"
    data.to_csv(CACHE / "dataset_final.csv", index=False)
    report(
        data.merge(saved, on=["alias", "subject_group"], validate="one_to_one"),
        flow,
        checked,
        checks,
    )


if __name__ == "__main__":
    main()
