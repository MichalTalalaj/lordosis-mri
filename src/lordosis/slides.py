"""Assemble presentation inputs from saved numbers and check the rendered package."""

import csv
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from lordosis import plotting
from lordosis.metrics import metrics
from lordosis.plotting import MODEL_NAMES

RUN = Path("runs")
KEYS = {v: k for k, v in MODEL_NAMES.items()}


def readable(body: str) -> str:
    """Leave link targets intact while changing all visible predictor names."""
    names = {
        **MODEL_NAMES,
        "The fine-tuned DINO refit": "The DINOv2 (fine-tuned, 2 blocks) refit",
        "Frozen DINO uses": "DINOv2 (frozen) uses",
        "ResNet’s": "ResNet-18’s",
        "for ResNet or": "for ResNet-18 or",
        "Training mean": "Mean baseline",
        "Frozen DINOv2": MODEL_NAMES["dino_frozen"],
        "Fine-tuned DINOv2": MODEL_NAMES["dino_ft2"],
    }
    parts = re.split(r"(\]\([^)]+\))", body)
    for i in range(0, len(parts), 2):
        for k, v in names.items():
            parts[i] = parts[i].replace(k, v)

    return "".join(parts)


STORY = [
    (
        "Question",
        "T03_distribution",
        "Can one sagittal MRI slice tell us how far the lumbar spine curves?",
    ),
    (
        "Reference",
        "T03_schematic",
        "We measured the difference between the slopes of the upper edges of L1 and S1.",
    ),
    (
        "Cohort",
        "T05_flow",
        "We excluded incomplete scans and unreliable measurements before splitting by patient group.",
    ),
    (
        "Models",
        "slides/tuning_history",
        "We tuned ResNet-18 and two DINOv2 variants using development folds only.",
    ),
    (
        "Validation",
        "slides/cv_comparison",
        "ResNet-18 had the lowest pooled validation error after tuning.",
    ),
    (
        "Test",
        "slides/test_mae",
        "ResNet-18 also had the lowest average error on held-out scans.",
    ),
    (
        "Range",
        "slides/test_scatter_grid",
        "The lowest reference angle fell below the development range and every predictor overestimated it.",
    ),
    (
        "Comparison",
        "slides/paired_differences",
        "The interval for the reduction in error with ResNet-18 versus the Mean baseline excludes zero before adjustment.",
    ),
    (
        "Agreement",
        "slides/bland_altman_grid",
        "Even a small average bias can hide large errors on individual scans.",
    ),
    (
        "Interpretability",
        "slides/saliency_overlap",
        "ResNet-18 gave the most weight to the measurement regions, though this cannot establish how it estimated the angle.",
    ),
    (
        "Limitations",
        "slides/subgroups",
        "Small subgroups leave too much uncertainty to draw firm conclusions about fairness.",
    ),
]


def storyline() -> str:
    lines = [
        "\n## Suggested slide storyline\n",
        "MRI panels stay in the private folder `figures/mri/` for local team use only.\n",
    ]
    for i, (label, path, text) in enumerate(STORY, 1):
        lines.append(
            f"{i}. **[{label}](figures/{path}.png)** · [PDF](figures/{path}.pdf) — {text}"
        )
    return "\n".join(lines) + "\n\n## Supporting figures\n"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def numbers(cell: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+\.\d+", cell.replace("−", "-"))]


def triple(stat: dict) -> list:
    return [stat["value"], *stat["ci"]]


def render(out: Path, data: dict, seed: int) -> dict:
    """Check estimates against table cells and repeat the numerical part of audit item seven."""

    def table(name: str) -> list:
        with (out / "tables" / f"{name}.csv").open(encoding="utf8") as f:
            return list(csv.reader(f))[1:]

    def check(cell: str, stat: dict) -> list:
        values = numbers(cell)
        np.testing.assert_array_equal(values, np.round(triple(stat), 1))
        return values

    scores = pd.read_csv(RUN / "T13/scores.csv").sort_values("subject_group")
    results = (out / "RESULTS.md").read_text(encoding="utf8")
    n = len(scores)
    if (
        n != data["groups"]
        or n != data["volumes"]
        or not scores.subject_group.is_unique
    ):
        raise ValueError("Inconsistent group counts")
    if (
        int(table("characteristics")[0][-1]) != n
        or f"{data['confidence']:.0%} confidence intervals" not in results
    ):
        raise ValueError("Test count or confidence mismatch")
    draws = np.random.default_rng(seed).integers(n, size=(data["resamples"], n))

    def interval(x: np.ndarray) -> list:
        return [x.mean(), *np.percentile(x[draws].mean(axis=1), [2.5, 97.5])]

    test = {}
    errors = {}
    perf = {r[0]: r[1:] for r in table("performance")}
    heads = dict(table("headlines"))
    for m, label in MODEL_NAMES.items():
        df = pd.read_csv(RUN / "T12" / m / "predictions.csv").sort_values(
            "subject_group"
        )
        np.testing.assert_array_equal(
            df[["alias", "subject_group"]], scores[["alias", "subject_group"]]
        )
        ref, pred = df.ref.to_numpy(), df.pred.to_numpy()
        if test:
            np.testing.assert_array_equal(ref, test["train_mean"][0])
        test[m] = (ref, pred)
        stats = data["overall"][m]
        for (k, v), cell in zip(metrics(ref, pred).items(), perf[label], strict=True):
            if stats[k]["value"] is None:
                if np.ptp(pred) or cell != "Undefined":
                    raise ValueError("Unexpected undefined correlation")
            else:
                np.testing.assert_allclose(v, stats[k]["value"])
                np.testing.assert_equal(
                    numbers(cell)[0], round(v, 2 if k == "pearson_r" else 1)
                )
        errors[m] = abs(pred - ref)
        np.testing.assert_allclose(interval(errors[m]), triple(stats["mae"]))
        check(heads[label], stats["mae"])
        check(perf[label][0], stats["mae"])
    paired = table("paired")
    for label, cell in paired:
        a, b = [KEYS[x] for x in label.split(" minus ")]
        stat = data["paired"][a + " minus " + b]
        np.testing.assert_allclose(interval(errors[a] - errors[b]), triple(stat))
        check(cell, stat)
    groups = {}
    keys = {
        "sex · F": "female",
        "sex · M": "male",
        "age · <40": "age_younger",
        "age · 40–60": "age_middle",
        "age · >60": "age_older",
    }
    for group, key in keys.items():
        sub = data["subgroups"][group]
        if f"### {group} (n = {sub['volumes']})" not in results:
            raise ValueError("Subgroup count mismatch")
        label = group.split(" · ")[1]
        name = {"F": "Female", "M": "Male"}.get(label, label)
        values = {
            KEYS[l]: check(cell, sub["metrics"][KEYS[l]]["mae"])
            for l, cell, *_ in table(key)
        }
        groups[f"{name}  (n = {sub['volumes']})"] = values
    overlap = []
    for label, method, mass, excess in table("overlap"):
        m = KEYS[label]
        x = scores[m + " " + method].to_numpy()
        np.testing.assert_array_equal(
            numbers(mass), np.round(np.array(interval(x)) * 100, 1)
        )
        np.testing.assert_equal(
            numbers(excess)[0], round(100 * (x - scores.area).mean(), 1)
        )
        overlap.append((m, method, numbers(mass)))
    area = round(100 * scores.area.mean(), 1)
    if (
        f"**{area:.1f}%" not in (out / "RESULTS.md").read_text(encoding="utf8")
        or len(overlap) != 5
        or len(paired) != 6
    ):
        raise ValueError("Incomplete map or paired comparisons")

    histories = {}
    cv = {}
    for label, complete, _, _, _, _, before, after in table("cv"):
        m = KEYS[label]
        if m == "train_mean":
            old = new = load(RUN / "T07/metrics.json")["metrics"][m]["mae"]
        else:
            folder = RUN / "optuna" / m
            old = load(RUN / m / "original/metrics.json")["model"]["mae"]
            new = load(folder / "oof/metrics.json")["model"]["mae"]
            trials = load(folder / "study.json")["trials"]
            histories[m] = {
                t["number"]: t["mae"] for t in trials if t["state"] == "COMPLETE"
            }
            np.testing.assert_equal(len(histories[m]), int(complete))
        cv[m] = (check(before, old), check(after, new))
    if list(cv) != list(MODEL_NAMES) or list(heads) != list(KEYS):
        raise ValueError("Predictor order mismatch")
    counts = plotting.presentation(
        out, data, test, histories, cv, groups, overlap, area
    )
    plotting.refresh_plots(
        out / "figures", test, histories, data["overall"], data["confidence"]
    )
    return counts


def certify(build: Callable, out: Path) -> None:
    """Rebuild in an empty directory, compare exports and confirm test isolation."""
    lock = RUN / "TEST_USED.jsonl"
    original = load(RUN / "T13/run.json")["after"][lock.as_posix()]

    def guard(event: str, args: tuple) -> None:
        if event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if (
                path.name.lower().endswith(
                    (
                        ".pt",
                        ".pth",
                        ".safetensors",
                        ".nii",
                        ".nii.gz",
                        ".dcm",
                        ".npz",
                        ".npy",
                    )
                )
                or path.name == "cohort.csv"
            ):
                raise RuntimeError("Unexpected image, cohort or model access")

    sys.addaudithook(guard)

    def digest(p: Path) -> str:
        return sha256(p.read_bytes()).hexdigest()

    def inventory(root: Path) -> dict:
        return {
            p.relative_to(root): digest(p)
            for p in root.rglob("*")
            if p.is_file() and p.name != "AUDIT.md"
        }

    if digest(lock) != original:
        raise ValueError("Test log changed since explanation")
    counts = build(out)
    expected = inventory(out)
    with TemporaryDirectory(dir=RUN) as tmp:
        clean = Path(tmp) / "final"
        if (
            build(clean) != counts
            or inventory(clean) != expected
            or inventory(out) != expected
        ):
            raise ValueError("Non-reproducible report")
    if (
        digest(lock) != original
        or {"torch", "transformers", "lordosis.models"} & sys.modules.keys()
    ):
        raise ValueError("Unexpected model import or test use")

    paths = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        .decode()
        .strip("\0")
        .split("\0")
    )
    catalogue = (out / "FIGURES.md").read_text(encoding="utf8")
    sensitive = re.compile(
        r"(?:\d+\.){6,}\d{6,}|[a-z]:[\\/](?:users|studiowe)[\\/]|[\\/]SAGITTAL[\\/](?:images|labels)",
        re.IGNORECASE,
    )
    embedded = []
    for name in paths:
        p = Path(name)
        if name.startswith(
            (
                "cache/",
                "runs/",
                "data/",
                "configs/paths.yaml",
                "reports/final/figures/mri/",
            )
        ):
            raise ValueError("Private path in Git inventory")
        if p.suffix in (".pdf", ".png"):
            if (
                p.parent not in (out / "figures", out / "figures/slides")
                or p.relative_to(out).as_posix() not in catalogue
            ):
                raise ValueError("Unexpected public graphic")
            if p.suffix == ".pdf" and re.search(rb"/Subtype\s*/Image", p.read_bytes()):
                embedded.append(p.stem)
        elif (
            p.suffix not in {".md", ".py", ".yaml", ".toml", ".lock", ".ps1", ".csv"}
            and p.name != ".gitignore"
        ) or sensitive.search(name + "\n" + p.read_text(encoding="utf8")):
            raise ValueError("Private or unexpected file in Git inventory")
    if embedded != ["T03_schematic"]:
        raise ValueError("Unexpected embedded images")
    counts.update(
        files=len(expected),
        paths=len(paths),
        log=len(lock.read_text().splitlines()),
        slides=len(STORY),
    )
    suite = RUN / "T16_tests.xml"
    if suite.exists():
        cases = ET.parse(suite).findall(".//testcase")
        if not any(t.get("name") == "test_clean_package" for t in cases) or any(
            t.find(tag) is not None
            for t in cases
            for tag in ("error", "failure", "skipped")
        ):
            raise ValueError("Check saved T16 test results")
        counts["tests"] = len(cases)
    evidence = RUN / "T16_checks.json"
    evidence.write_text(json.dumps(counts, indent=2), encoding="utf8")
    c = load(evidence)
    report = f"""# Presentation figures

The [presenter guide](final/FIGURES.md) pairs each slide with a figure and a sentence to say. The plots use saved predictions and scores. The original MRI panels remain private and retain their original embedded titles.

Rebuild with `uv run python -m lordosis.report`. Keep the saved task summaries and figure archive for the existing package. The slide data come from saved CSV and JSON exports. The independent audit remains a record of the earlier package.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Slide exports and guide | PASS | {c["figures"]} widescreen PNG/PDF pairs and {c["slides"]} speaking prompts |
| Plotted data and table agreement | PASS | {c["values"]} coordinates and values checked against saved predictions, trial records and verified summary data |
| Text bounds and font sizes | PASS | {c["labels"]} text boxes across both formats, no collisions or clipping |
| Test isolation | PASS | Image and checkpoint guard active, no model imports, all {c["log"]} test log entries unchanged by SHA-256 |
| Audit item 7 · numerical consistency | PASS | Overall estimates, paired intervals, map scores and subgroup MAEs checked against saved exports |
| Audit item 8 · clean build | PASS | {c["files"]} package files identical byte for byte, excluding the independent audit |
| Audit item 9 · privacy | PASS | {c["paths"]} tracked and pending paths checked for private directories, file types, identifiers and figure inventory. Only the synthetic schematic embeds a raster in its PDF. |
"""
    if "tests" in c:
        report += f"| Saved report and metrics tests | PASS | {c['tests']} tests including tampering and layout checks |\n"
    (out.parent / "T16_slides.md").write_text(report, encoding="utf8")
