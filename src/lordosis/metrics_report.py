"""Regenerate the development benchmark from saved predictions and test results."""

import json
import xml.etree.ElementTree as ET

import numpy as np

from lordosis.config import PROJECT_ROOT
from lordosis.evaluate import BASE, RUNS, align, development
from lordosis.plotting import FIGURES, FINAL


def main() -> None:
    """Check baseline provenance and render metrics and verification tables."""
    data = json.loads((BASE / "metrics.json").read_text())
    cfg = data["config"]
    stats = data["metrics"]["train_mean"]
    folds = data["fold_mae"]["train_mean"]
    dev = development()
    pred = align(dev, BASE / "predictions.csv")
    expected = (dev.LL.sum() - dev.groupby("fold").LL.transform("sum")) / (
        len(dev) - dev.groupby("fold").LL.transform("size")
    )
    matches = np.isclose(expected, pred, rtol=0, atol=1e-10).sum()
    mae = abs(dev.LL - pred).mean()
    suite = ET.parse(RUNS / "t07_tests.xml").find("testsuite")
    tests = int(suite.attrib["tests"])
    passed = {
        case.attrib["name"] for case in suite.findall("testcase") if not len(case)
    }
    catalogue = (FINAL / "FIGURES.md").read_text(encoding="utf-8")
    plots = ["agreement", "scatter", "residual", "folds"]
    files = [f"OOF_train_mean_{plot}.{ext}" for plot in plots for ext in ("png", "pdf")]
    exported = sum(
        (FIGURES / f).is_file() and (FIGURES / f).stat().st_size > 0 and f in catalogue
        for f in files
    )
    checks = [
        (
            "Full test suite",
            tests > 0
            and all(
                int(suite.attrib[k]) == 0 for k in ("failures", "errors", "skipped")
            ),
            f"{tests} tests",
        ),
        (
            "Hand calculations for signed errors, agreement and correlation",
            "test_hand_calculation" in passed,
            f"{len(stats)} measures",
        ),
        (
            "Known binomial percentiles and repeatability",
            "test_known_distribution" in passed,
            f"{cfg['resamples']} draws",
        ),
        (
            "Whole groups and paired error differences",
            "test_group_pairing" in passed,
            "Unequal group sizes",
        ),
        (
            "Temporary test log rejects repeat use without force and reason",
            "test_test_lock" in passed,
            "Synthetic records only",
        ),
        (
            "CSV alignment, paired comparison and figure exports",
            "test_oof" in passed,
            "Synthetic predictions",
        ),
        (
            "Frozen group and fold checks, independent training mean for every prediction",
            (BASE / "DONE").exists()
            and matches == len(dev) == data["volumes"]
            and dev.subject_group.nunique() == data["groups"]
            and len(folds) == dev.fold.nunique(),
            f"{matches}/{len(dev)} across {len(folds)} folds",
        ),
        (
            "Saved MAE matches prediction errors",
            np.isclose(mae, stats["mae"]["value"]),
            f"{mae:.1f}°",
        ),
        (
            "Valid bootstrap estimates for every measure",
            all(s["valid_draws"] == cfg["resamples"] for s in stats.values()),
            f"{min(s['valid_draws'] for s in stats.values())} per measure",
        ),
        (
            "PNG and PDF files in the figure catalogue",
            exported == len(files),
            f"{exported}/{len(files)} files",
        ),
    ]
    lines = [
        "# Development benchmark",
        "",
        f"Predicting the average angle from the other folds missed the reference angle by {mae:.1f}° on average. This gives the image models a benchmark to beat. The test set remains locked.",
        "",
        f"We used {data['volumes']} development volumes from {data['groups']} patient groups. Each volume contributed once. Errors are predictions minus reference angles, so positive values mean overestimation.",
        "",
        f"Intervals use the percentiles of {cfg['resamples']} resamples of whole patient groups with replacement (seed {cfg['seed']}). They describe uncertainty for the saved predictions with folds held fixed.",
        "",
        f"| Measure | Estimate | {cfg['confidence']:.0%} confidence interval |",
        "|---|---:|---:|",
    ]
    labels = {
        "mae": "Mean absolute error",
        "rmse": "Root mean squared error",
        "bias": "Mean bias",
        "sd": "Sample SD of differences",
        "loa_low": "Lower limit of agreement",
        "loa_high": "Upper limit of agreement",
        "pearson_r": "Pearson correlation",
    }
    for key, label in labels.items():
        fmt = ".2f" if key == "pearson_r" else "z.1f"
        unit = "" if key == "pearson_r" else "°"
        value, lo, hi = [
            format(x, fmt) + unit for x in [stats[key]["value"], *stats[key]["ci"]]
        ]
        lines.append(f"| {label} | {value} | {lo} to {hi} |")
    lines += [
        "",
        "The baseline gives everyone in a fold the same prediction. Its pooled correlation reflects differences between folds and says little about individual prediction.",
        "",
        "Fold mean absolute errors in fold order were "
        + ", ".join(f"{v:.1f}°" for v in folds)
        + ".",
        "",
        "See the [figure catalogue](final/FIGURES.md) for the agreement, scatter, residual and fold plots.",
        "",
        "## Verification",
        "",
        "| Check | Result | Evidence |",
        "|---|---|---|",
    ]
    for label, ok, detail in checks:
        lines.append(f"| {label} | {'PASS' if ok else 'FAIL'} | {detail} |")
    (PROJECT_ROOT / "reports/T07_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Verification failed")


if __name__ == "__main__":
    main()
