"""Reproduce the locked results report using saved predictions only."""

import hashlib
import json
import xml.etree.ElementTree as ET

import pandas as pd

from lordosis import evaluate, plotting
from lordosis.final_metrics import calculate
from lordosis.splits import FROZEN

ROOT = evaluate.RUNS / "T12"


def verify() -> dict:
    """Reconcile the lock, split, fold averages and bootstrap summaries."""
    run = json.loads((ROOT / "run.json").read_text())
    configs = run["config"]
    if (
        not (ROOT / "DONE").exists()
        or not run["final"]
        or set(configs) != set(plotting.MODEL_COLORS)
    ):
        raise ValueError("Incomplete final run")
    for line in evaluate.LOG.read_text().splitlines():
        entry = json.loads(line)
        encoded = json.dumps(configs[entry["model"]], sort_keys=True).encode()
        if (
            entry["force"]
            or entry["git_commit"] != run["git_commit"]
            or entry["config_hash"] != hashlib.sha256(encoded).hexdigest()
        ):
            raise ValueError("Test log mismatch")
    split = pd.read_csv(FROZEN, dtype=str)
    test = split[split.split == "test"]
    if (
        not split.alias.is_unique
        or split.groupby("subject_group").split.nunique().max() != 1
    ):
        raise ValueError("Duplicate alias or group overlap")
    saved = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    if calculate(ROOT, test, configs, True) != saved:
        raise ValueError("Metrics differ from saved predictions")
    return saved


def interval(score: dict, digits: int = 1) -> str:
    """Render a point estimate and percentile bounds."""
    if score["value"] is None:
        return "Undefined"
    low, high = score["ci"]
    return f"{score['value']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def table(scores: dict) -> str:
    """Keep the same metric order for every subgroup."""
    rows = [
        "| Predictor | MAE | RMSE | Bias | SD | Lower limit | Upper limit | Pearson r |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, stats in scores.items():
        cells = [
            interval(stats[key], 2 if key == "pearson_r" else 1)
            for key in ("mae", "rmse", "bias", "sd", "loa_low", "loa_high", "pearson_r")
        ]
        rows.append("| " + " | ".join([model, *cells]) + " |")
    return "\n".join(rows)


def figures(data: dict) -> list[str]:
    """Publish and check both formats of each plot."""
    plotting.test_mae(data["overall"], data["confidence"])
    names = ["T12_mae"]
    for model in data["overall"]:
        frame = pd.read_csv(ROOT / model / "predictions.csv")
        args = frame.ref.to_numpy(), frame.pred.to_numpy(), model
        prefix = f"T12_{model}_"
        plotting.bland_altman(*args, prefix + "agreement")
        plotting.reference_plot(*args, prefix + "scatter")
        plotting.reference_plot(*args, prefix + "residual", residual=True)
        names.extend(prefix + kind for kind in ("agreement", "scatter", "residual"))
    index = (plotting.FINAL / "FIGURES.md").read_text(encoding="utf-8")
    for name in names:
        for ext in ("png", "pdf"):
            path = plotting.FIGURES / f"{name}.{ext}"
            if not path.stat().st_size or index.count(f"(figures/{path.name})") != 1:
                raise ValueError(path.name)
    return names


def main() -> None:
    """Generate the report after checking the pipeline outputs."""
    data = verify()
    tests = ET.parse(evaluate.RUNS / "T12_tests.xml").findall(".//testcase")
    if not tests or any(
        t.find(tag) is not None
        for t in tests
        for tag in ("failure", "error", "skipped")
    ):
        raise ValueError("Check pytest results")
    names = figures(data)
    scores = data["overall"]
    best = min(scores, key=lambda m: scores[m]["mae"]["value"])
    n = len(scores)
    folds = len(pd.read_csv(FROZEN).query("split == 'train'").fold.unique())
    parts = [
        "# Held-out lumbar lordosis results",
        (
            f"Across {data['groups']} patient groups, {best} had the lowest average absolute error "
            f"({scores[best]['mae']['value']:.1f}° compared with {scores['train_mean']['mae']['value']:.1f}° for the training mean). "
            f"Individual errors could still be large, with estimated agreement limits of {scores[best]['loa_low']['value']:.1f}° to {scores[best]['loa_high']['value']:.1f}°. "
            "The small test sample leaves substantial uncertainty, especially within subgroups."
        ),
        "## Overall performance",
        (
            f"Each network prediction averaged {folds} tuned fold models. The baseline always predicted the development mean. "
            f"Errors are predictions minus mask-derived reference angles for {data['volumes']} scans. "
            f"Brackets show {data['confidence']:.0%} percentile intervals from {data['resamples']:,} patient-group bootstrap samples."
        ),
        (
            "All measures except correlation are in degrees. MAE averages absolute errors. RMSE gives larger errors more weight. "
            "Bias is the mean signed error and SD measures its spread. The Bland–Altman limits describe individual agreement. "
            "Correlation is undefined for constant predictions."
        ),
        table(scores),
        "![Test MAE](final/figures/T12_mae.png)",
        "[Agreement, prediction and residual plots for each predictor](final/FIGURES.md)",
        "## Paired MAE differences",
        (
            "Negative values favour the first predictor. Each comparison uses the same patient groups on both sides. "
            "Intervals are unadjusted for multiple comparisons. A bound displayed as −0.0 is slightly below zero."
        ),
        "| Comparison | Difference (°) |\n|---|---|\n"
        + "\n".join(
            f"| {pair} | {interval(s).replace('-0.0]', '−0.0]')} |"
            for pair, s in data["paired"].items()
        ),
        "## Subgroups",
        "Counts refer to patient groups. Age is in years. Wide intervals limit comparisons between subgroups.",
    ]
    for label, group in data["subgroups"].items():
        parts.append(f"### {label} (n = {group['groups']})")
        if group["metrics"]:
            parts.append(table(group["metrics"]))
        elif label.startswith("scanner") and not label.endswith("Unknown"):
            parts.append(
                "All recorded scanners had this model. No other known scanner was available for comparison."
            )
        else:
            parts.append("Missing metadata excluded from this comparison.")
    parts.extend(
        [
            "## Verification",
            (
                "| Check | Result | Evidence |\n|---|---|---|\n"
                f"| Test log, hashes and commit | PASS | {len(data['log'])} unforced entries for {n} predictors, one each |\n"
                f"| Frozen split and prediction coverage | PASS | {data['volumes']} matching aliases per predictor, no group overlap |\n"
                f"| Ensemble means | PASS | {n - 1} networks × {folds} folds |\n"
                f"| Recomputed estimates and intervals | PASS | {n} predictors, {len(data['paired'])} pairs, {len(data['subgroups'])} subgroup records |\n"
                f"| Catalogue and exports | PASS | {len(names)} plots in both PNG and PDF |\n"
                f"| pytest | PASS | {len(tests)} tests passed |"
            ),
        ]
    )
    (plotting.FINAL.parent / "T12_test_results.md").write_text(
        "\n\n".join(parts) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
