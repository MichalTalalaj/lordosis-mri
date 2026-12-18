"""Assemble the slide package from previously exported results only."""

import csv
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

FINAL = Path("reports/final")
METRICS = Path("runs/T12/metrics.json")
ASSETS = Path("cache/report_figures")
ITEMS = [
    "1",
    "2",
    "3a",
    "3b",
    "3c",
    "4",
    "5a",
    "5b",
    "6a",
    "6b",
    "6c",
    "7",
    "8a",
    "8b",
    "8c",
    "9a",
    "9b",
    "9c",
    "10",
    "11",
    "12a",
    "12b",
    "12c",
    "12d",
    "12e",
    "12f",
    "12g",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18a",
    "18b",
    "18c",
    "18d",
    "18e",
    "18f",
    "19",
    "20a",
    "20b",
    "20c",
    "21",
    "22",
    "23a",
    "23b",
    "24",
    "25",
    "26",
    "27a",
    "27b",
    "27c",
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf8")


def write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.strip() + "\n", encoding="utf8")


def source(task: str) -> str:
    """Reuse the generated summaries without rerunning training or inference."""
    (path,) = Path("reports").glob(task + "_*.md")
    return (
        read(path)
        .split("## Verification")[0]
        .replace("final/figures/", "figures/")
        .replace("final/FIGURES.md", "FIGURES.md")
        .strip()
    )


def rows(block: str) -> list[list[str]]:
    return [
        [x.strip() for x in line.strip("|").split("|")]
        for i, line in enumerate(block.splitlines())
        if i != 1
    ]


def blocks(body: str) -> list[str]:
    return [b for b in body.split("\n\n") if re.search(r"\n\|?:?---", b)]


def export(out: Path, name: str, block: str) -> None:
    data = rows(block)
    if len(data) < 2 or any(len(row) != len(data[0]) for row in data):
        raise ValueError(name)
    write(out / "tables" / f"{name}.md", block.replace("](", "](../"))
    with (out / "tables" / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
        csv.writer(f).writerows(
            [
                [re.sub(r"\[(.*?)\]\(.*?\)", r"\1", x.replace("**", "")) for x in row]
                for row in data
            ]
        )


def figures(out: Path) -> int:
    """Retain the upstream exports locally so a clean build needs no test access."""
    if not ASSETS.exists():
        staging = ASSETS.with_suffix(".tmp")
        shutil.copytree(FINAL / "figures", staging / "figures", dirs_exist_ok=True)
        shutil.copyfile(FINAL / "FIGURES.md", staging / "FIGURES.md")
        staging.rename(ASSETS)
    lines = [
        "# Figures",
        "",
        "Use the slide suggestions below. MRI panels are private and available only locally.",
        "",
    ]
    names = []
    for entry in read(ASSETS / "FIGURES.md").splitlines():
        if not entry.startswith("- ["):
            continue
        name = entry[3:].split("]")[0]
        names.append(name)
        slide = {
            "T03": "Reference measurement",
            "T05": "Cohort",
            "T06": "Image preparation",
            "T12": "Held-out performance",
            "T13": "Interpretability",
            "tuning": "Hyperparameter search",
        }.get(Path(name).name.split("_")[0], "Cross-validation")
        lines.append(f"{entry.split(' **Slide ·')[0]} **Slide · {slide}**")
        for suffix in (".png", ".pdf"):
            file = Path("figures") / (name + suffix)
            if not (ASSETS / file).stat().st_size or file.as_posix() not in entry:
                raise ValueError(file)
            (out / file).parent.mkdir(parents=True, exist_ok=True)
            if (
                not (out / file).exists()
                or (out / file).read_bytes() != (ASSETS / file).read_bytes()
            ):
                shutil.copyfile(ASSETS / file, out / file)
    if not names or sorted(names) != sorted(
        p.relative_to(ASSETS / "figures").with_suffix("").as_posix()
        for p in (ASSETS / "figures").rglob("*.png")
    ):
        raise ValueError("Incomplete figure inventory")
    write(out / "FIGURES.md", "\n".join(lines))
    return len(names)


def checklist(out: Path, headline: str, flow: str, years: str) -> None:
    entries = f"""1|?|Approve a title identifying development and internal evaluation of an MRI lordosis estimator.
2|?|Complete the structured abstract using KEY_NUMBERS.md.
3a|?|Explain clinical context and existing measurement methods.
3b|?|Define intended patients, users and place in care.
3c|?|Describe relevant health inequalities and access to imaging.
4|METHODS.md|We developed and internally evaluated direct angle regression from sagittal MRI.
5a|?|Identify the dataset, recruitment design, representativeness and provenance of masks.
5b|?|Header years span {years}. Confirm collection dates and recruitment period.
6a|?|Confirm country, centres, imaging position and care setting.
6b|tables/flow.md|Eligibility required unique sagittal image and mask pairs passing geometry checks.
6c|-|Treatment effects were outside this same-scan measurement task.
7|METHODS.md|All groups used the same geometry checks, physical crop and intensity scaling.
8a|figures/T03_schematic.png|Upper endplate tilts on the same scan supplied a continuous reference for spinal curvature.
8b|?|Confirm original mask assessors and qualifications. Angle fitting was automatic.
8c|METHODS.md|Reference angles were computed before prediction. Slice choice shared the reference masks.
9a|METHODS.md|We prespecified sagittal intensities to test image-only regression without demographic features.
9b|METHODS.md|The selected slice came from the reference examination and underwent fixed preprocessing.
9c|-|Slice ranking and intensity measurement required no subjective reader decisions.
10|METHODS.md|All eligible scans were used without a formal power calculation.
11|tables/characteristics.md|Incomplete pairs were excluded. Missing descriptors were counted and omitted from summaries.
12a|METHODS.md|Angle-stratified groups separated development folds and the locked test set.
12b|METHODS.md|Networks received replicated grayscale pixels with fixed channel normalization.
12c|tables/search.md|Cross-validation compared convolutional regression with frozen and partly adapted transformers.
12d|METHODS.md|Subject groups stayed together in allocation and bootstrap resampling. Site effects could not be estimated.
12e|RESULTS.md|Absolute and squared errors quantify accuracy while bias, limits and residual plots assess agreement.
12f|-|No recalibration or updating followed evaluation.
12g|METHODS.md|The ensemble averaged fold predictions in degrees.
13|-|Continuous regression has no outcome classes.
14|RESULTS.md|Exploratory sex and age comparisons assessed uneven errors without subgroup-specific tuning.
15|METHODS.md|Output was a continuous angle without decision thresholds.
16|tables/characteristics.md|Both partitions used the same source and measurements. Test participants were younger by median age.
17|?|Provide ethics committee, approval reference and consent or waiver.
18a|?|List funding sources and funder roles.
18b|?|Declare conflicts and financial interests.
18c|?|Give protocol access or confirm absence.
18d|?|Supply registration details or confirm absence.
18e|?|Explain data access and restrictions.
18f|?|Specify repository access and code licence.
19|?|Describe patient and public involvement or confirm none.
20a|figures/T05_flow.png|{flow}
20b|tables/characteristics.md|Age, sex, scanner, field strength, years, angles and missingness are tabulated by split.
20c|figures/T05_angles.png|The test angle range extends below the development minimum.
21|KEY_NUMBERS.md|{flow}
22|?|Local configurations and ensemble inference are documented in METHODS.md. Specify access to trained weights.
23a|tables/performance.md|{headline}
23b|-|No independent centre comparisons were possible with the available metadata.
24|-|No updated models were fitted.
25|RESULTS.md|The lowest error improved on the mean baseline. Subgroup uncertainty limits fairness conclusions.
26|RESULTS.md|Selection, mask dependence and limited scanner diversity constrain generalisation.
27a|METHODS.md|Reject incomplete or failed quality checks and seek manual review.
27b|METHODS.md|Users would need to supply a suitable slice or masks and check landmark visibility.
27c|RESULTS.md|External validation against independent readers and mask-free slice selection are needed."""
    lines = ["Item|What we report|Where|Status", "---|---|---|---"]
    pending = []
    for line in entries.splitlines():
        item, where, description = line.split("|")
        status = "DONE"
        if where == "?":
            pending.append(item)
            status = "TEAM TO FILL"
            description = "**[TEAM TO FILL: " + description + "]**"
            where = "Team manuscript"
        elif where == "-":
            status = "N/A — " + description
            where = "Study scope"
        else:
            where = f"[{where}]({where})"
        lines.append(f"{item}|{description}|{where}|{status}")
    block = "\n".join(lines)
    write(
        out / "TRIPOD_AI_CHECKLIST.md",
        "# TRIPOD+AI checklist\n\nTeam input is needed for items "
        + ", ".join(pending)
        + ". The remaining rows map the study to the [official checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf).\n\n"
        + block,
    )
    export(out, "checklist", block)


def verify(out: Path, seed: int) -> int:
    """Compare rendered estimates and bounds with independently loaded test JSON."""
    items = [r[0] for r in rows(blocks(read(out / "TRIPOD_AI_CHECKLIST.md"))[0])[1:]]
    if items != ITEMS:
        raise ValueError("Missing or repeated TRIPOD item")
    data = json.loads(read(METRICS))
    checks = []
    for document in ("RESULTS.md", "KEY_NUMBERS.md"):
        table = next(
            b for b in blocks(read(out / document)) if b.startswith("| Predictor | MAE")
        )
        for model, *cells in rows(table)[1:]:
            for key, cell in zip(
                ["mae", "rmse", "bias", "sd", "loa_low", "loa_high", "pearson_r"][
                    : len(cells)
                ],
                cells,
                strict=True,
            ):
                stat = data["overall"][model][key]
                if stat["value"] is None:
                    if cell != "Undefined":
                        raise ValueError(cell)
                    continue
                digits = 2 if key == "pearson_r" else 1
                checks.extend(
                    zip(
                        re.findall(r"-?\d+\.\d+", cell),
                        [f"{v:.{digits}f}" for v in [stat["value"], *stat["ci"]]],
                        strict=True,
                    )
                )
    for actual, expected in random.Random(seed).sample(checks, 10) + checks:
        if actual != expected:
            raise ValueError(f"Test metric {actual} expected {expected}")
    return len(checks)


def build(out: Path = FINAL) -> None:
    """Build the complete package, including a separate task verification report."""
    data = json.loads(read(METRICS))
    scores = data["overall"]
    best = min(
        (k for k in scores if k != "train_mean"),
        key=lambda k: scores[k]["mae"]["value"],
    )
    seed = yaml.safe_load(read(Path(f"configs/final/{best}.yaml")))["seed"]
    test = source("T12")
    tuning = source("T11")
    geom = source("T03")
    split = source("T05")
    explain = source("T13")
    flow = blocks(source("T01"))[0]
    characteristics = blocks(split)[0]
    info = {r[0]: r[1:] for r in rows(characteristics)[1:]}
    total, dev, held = info["Volumes"]
    flow += f"\n| Geometry accepted | {total} |\n| Development branch | {dev} |\n| Test branch | {held} |"
    if int(held) != data["volumes"]:
        raise ValueError("Test count mismatch")
    sentence = f"Of {rows(flow)[1][1]} folders, {total} scans qualified, with {dev} for development and {held} for testing."
    ci = f"{data['confidence']:.0%}"
    label = {
        "resnet18": "ResNet-18",
        "dino_frozen": "Frozen DINOv2",
        "dino_ft2": "Fine-tuned DINOv2",
    }[best]
    headline = f"{label} had the lowest test MAE at {scores[best]['mae']['value']:.1f}° compared with {scores['train_mean']['mae']['value']:.1f}° for the training mean."
    summary = sentence + " " + headline
    overall = blocks(test)[0]
    short = "\n".join(
        "| " + " | ".join(r[:2]) + " |"
        if i
        else f"| Predictor | MAE (°) [{ci} CI] |\n|---|---|"
        for i, r in enumerate(rows(overall))
    )
    pair = next(
        r[1] for r in rows(blocks(test)[1]) if r[0] == f"train_mean minus {best}"
    )
    write(
        out / "KEY_NUMBERS.md",
        f"""# Lumbar lordosis from sagittal MRI

{summary}

{flow}

{short}

MAE is mean absolute error. The DINOv2 variants used a frozen backbone (dino_frozen) or fine-tuned the last two blocks (dino_ft2).

The paired reduction in mean absolute error against the baseline was **{pair}°**. Brackets give patient-group bootstrap confidence intervals. The lowest observed error does not establish clinical readiness.

[Methods](METHODS.md) · [Full results](RESULTS.md) · [Slide figures](FIGURES.md) · [Team checklist](TRIPOD_AI_CHECKLIST.md)""",
    )
    prep = (
        source("T06")
        .split("## Predictor and preparation\n\n")[1]
        .split(" Test behaviour")[0]
    )
    methods = f"""# Methods

We tested whether a single sagittal MRI slice could predict the lumbar curve measured from bone outlines. We compared convolutional and transformer networks with a simple prediction of the average training angle.

## Source and eligibility

**[TEAM TO FILL: dataset, recruitment dates, setting, ethics and mask provenance]**. Available header years span {info["Study years"][0]}. We required paired sagittal NIfTI images and masks, removed duplicate images and grouped related records using identifiers and image hashes. Missing descriptors were counted and omitted from summaries without imputation. See [flow](figures/T05_flow.png) and [characteristics](tables/characteristics.md).

## Reference angle

{geom.split("## How the angle was measured")[1].split("## Automatic exclusions")[0].strip()}

Any [geometry flag](tables/exclusions.md) excluded the scan. Checks covered chain completeness, sacral size, fit quality, adjacent slices, angle range, border truncation and merged bones. The reference was derived before model fitting without manual correction.

## Predictor

{prep}

See the [private augmentation grid](figures/mri/T06_augmentation.png). Slice selection requires masks in this workflow. For future use, an operator would need to supply a suitable slice or masks and check landmark visibility. Refer incomplete or poor-quality inputs for manual assessment.

## Development

We used all eligible scans without a formal sample-size calculation.

{split.split("## Allocation")[1].split("The [frozen")[0].strip()}

ResNet-18 used a pretrained convolutional backbone and a linear regression head. DINOv2 ViT-B/14 used spatial patch features with a convolutional head. We compared a frozen backbone with adapting the last two blocks to assess the value of task-specific features. AdamW used cosine learning-rate decay and early stopping on validation MAE. Training-fold statistics scaled the targets, with predictions converted back to degrees.

{tuning.split("## Search settings")[1].split("The table")[0].strip()} We minimised mean fold MAE and refitted the winning settings. [Search ranges and selected values](tables/search.md) cover the losses and learning rates. Frozen features skipped augmentation. See [search history](figures/tuning_history.png), [final configurations](../../configs/final/) and [ensemble code](../../src/lordosis/final_eval.py).

## Evaluation

{test.split("## Overall performance")[1].split("| Predictor")[0].strip()}

We compared MAEs within the same bootstrap draws and explored errors by age, sex and scanner availability. Prediction plots show departures from identity and residual plots show systematic errors across angles. See [test estimates](tables/performance.md) and [plots](FIGURES.md).

## Interpretability

{explain.split("## Reading the maps")[1].split("## Private")[0].strip()}

See [overlap scores](tables/overlap.md) and [private examples](tables/examples.md)."""
    write(out / "METHODS.md", methods)
    cv = tuning.split("## Validation errors")[1].split("## Search settings")[0].strip()
    results = f"""# Results

{summary} Individual prediction errors remained substantial.

## Cohort

{flow}

[Participant flow](figures/T05_flow.png) counts exclusions once. [Geometry flags](tables/exclusions.md) may overlap.

{characteristics}

Test participants were younger by median age and the lowest test angle fell below the development range. Missing descriptors were omitted from numeric summaries. See [angle distributions](figures/T05_angles.png).

## Development cross-validation

{cv}

Using the same folds to tune and estimate performance can make these errors optimistic. See [selected settings](tables/search.md).

## Held-out evaluation

{test.split("## Overall performance")[1].strip()}

## Interpretation of the maps

{explain.splitlines()[2]}

{explain.split("## Overlap across all test images")[1].split("## Reading")[0].strip()}

[Private case panels](tables/examples.md) illustrate low, median and high errors. Attention can highlight regions unused by the regression head.

## Limitations and next steps

The paired MAE improvement over the mean was {pair}° for {best}. Male participants had higher observed MAE than female participants for this network, but the small subgroups and wide intervals preclude firm conclusions about fairness. The small test sample also limits precision for individual agreement.

Only one scanner model was recorded among known entries. **[TEAM TO FILL: confirm single-centre origin and supine acquisition]**. Transfer across centres, scanners or postures remains untested. Geometry exclusions may favour easier scans. The single slice omits surrounding anatomy and mask-based selection limits automation. The reference lacks independent reader validation and level errors could affect both training and evaluation. Validate mask-free selection against independent readers across centres and demographic groups before considering clinical use."""
    write(out / "RESULTS.md", results)
    names = [
        "flow",
        "characteristics",
        "cv",
        "performance",
        "paired",
        "female",
        "male",
        "age_middle",
        "age_younger",
        "age_older",
        "overlap",
    ]
    tables = dict(zip(names, blocks(results), strict=True))
    tables.update(
        exclusions=blocks(geom)[0],
        search=blocks(tuning)[1],
        examples=blocks(explain)[1],
        headlines=short,
    )
    for name, block in tables.items():
        export(out, name, block)
    checklist(out, headline, sentence, info["Study years"][0])
    count = figures(out)
    checked = verify(out, seed)
    report = f"""# Results package

{summary} The [checklist](final/TRIPOD_AI_CHECKLIST.md) identifies missing study details.

Rebuild with `uv run python -m lordosis.report` using the saved task reports, test metrics, final configuration and local figure archive in `cache/report_figures`. The first build archives the existing exports, including private panels. Keep that archive when rebuilding from an empty output folder.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Checklist coverage and uniqueness | PASS | {len(ITEMS)} items in official order |
| Rendered estimates and bounds against metrics.json | PASS | 10 seeded spot checks and all {checked} displayed overall values across results and headlines |
| Test count against saved metrics | PASS | {held} scans |
| Table exports | PASS | {len(tables) + 1} CSV and Markdown pairs |
| Catalogued figure pairs | PASS | {count} PNG and PDF pairs |"""
    if out == FINAL:
        links = [
            (p, link)
            for p in out.rglob("*.md")
            for link in re.findall(r"\]\(([^)]+)\)", read(p))
            if not link.startswith("https://")
        ]
        for page, link in links:
            if not (page.parent / link).exists():
                raise ValueError(f"Broken link in {page}: {link}")
        report += f"\n| Local links | PASS | {len(links)} destinations resolved |"
        suite = Path("runs/T14_tests.xml")
        if suite.exists():
            cases = ET.parse(suite).findall(".//testcase")
            if not any(c.get("name") == "test_clean_package" for c in cases) or any(
                c.find(tag) is not None
                for c in cases
                for tag in ("failure", "error", "skipped")
            ):
                raise ValueError("Check saved T14 test results")
            report += f"\n| Saved pytest suite including clean build and tampering checks | PASS | {len(cases)} tests |"
    write(out.parent / "T14_package.md", report)


if __name__ == "__main__":
    build()
