"""Rebuild private panels and the public report from saved explanations."""

import functools
import json
import operator
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from lordosis import evaluate, plotting
from lordosis.explain import BANDS, LOG, OUT, final, mass, snapshot
from lordosis.metrics import _draws
from lordosis.splits import FROZEN

NAMES = {
    "resnet18": "ResNet-18",
    "dino_frozen": "Frozen DINOv2",
    "dino_ft2": "Fine-tuned DINOv2",
}


def interval(
    values: np.ndarray, draws: np.ndarray, confidence: float, *, points: bool = False
) -> str:
    tail = (1 - confidence) / 2
    low, high = np.quantile(values[draws].mean(axis=1), [tail, 1 - tail])
    result = f"{values.mean():.1%} ({low:.1%} to {high:.1%})"
    return result.replace("%", "") if points else result


def main() -> None:
    if not (OUT / "DONE").exists():
        raise ValueError("Incomplete explanation run")
    meta = json.loads((OUT / "run.json").read_text())
    folds = meta["folds"]
    hashes = snapshot(meta["config"], range(folds), False)
    events = [json.loads(line) for line in LOG.read_text().splitlines()]
    aliases = meta["aliases"]
    if (
        hashes != meta["before"]
        or hashes != meta["after"]
        or folds != 5
        or [e["event"] for e in events[-2:]] != ["start", "end"]
        or any(
            e["hashes"] != hashes
            or e["aliases"] != aliases
            or e["git_commit"] != meta["git_commit"]
            for e in events[-2:]
        )
    ):
        raise ValueError("Explanation audit mismatch")
    tests = ElementTree.parse(evaluate.RUNS / "T13_tests.xml").find("testsuite").attrib
    if not int(tests["tests"]) or any(
        int(tests[k]) for k in ("failures", "errors", "skipped")
    ):
        raise ValueError("Incomplete test suite")
    split = pd.read_csv(FROZEN, dtype=str)
    selected = split[split.split == "test"]
    scores = pd.read_csv(OUT / "scores.csv")
    if (
        aliases != selected.alias.tolist()
        or aliases != scores.alias.tolist()
        or scores.subject_group.tolist() != selected.subject_group.tolist()
    ):
        raise ValueError("Case mismatch")
    n = len(scores)
    groups = scores.subject_group.to_numpy()
    confidence = meta["confidence"]
    draws = np.stack(list(_draws(groups, n, meta["resamples"], meta["seed"])))
    with np.load(OUT / "maps.npz") as archive:
        arrays = dict(archive)
    images = arrays.pop("images")
    regions = arrays.pop("regions")
    np.testing.assert_allclose(scores.area, regions.mean((1, 2)))
    methods = {
        m: ["Grad-CAM"] + ([] if m == "resnet18" else ["Attention"])
        for m in final.MODELS
    }
    rows = []
    for model, labels in methods.items():
        for label in labels:
            key = f"{model} {label}"
            values = mass(arrays[key], regions)
            np.testing.assert_allclose(values, scores[key])
            gap = values - scores.area.to_numpy()
            rows.append(
                f"| {NAMES[model]} | {label} | {interval(values, draws, confidence)} | {interval(gap, draws, confidence, points=True)} |"
            )
    panels = []
    count = 0
    for model, labels in methods.items():
        cases = meta["panels"][model]
        if len(set(functools.reduce(operator.iadd, cases.values(), []))) != 12:
            raise ValueError("Repeated panel cases")
        for band in BANDS:
            chosen = cases[band]
            if len(chosen) != 4:
                raise ValueError("Wrong panel size")
            indices = [aliases.index(a) for a in chosen]
            name = f"mri/T13_{model}_{band}"
            plotting.explanation_panel(
                name,
                model,
                band,
                chosen,
                images[indices],
                regions[indices],
                {label: arrays[f"{model} {label}"][indices] for label in labels},
            )
            for ext in ("png", "pdf"):
                if not (plotting.FIGURES / f"{name}.{ext}").stat().st_size:
                    raise ValueError("Empty panel")
            panels.append(
                f"| {NAMES[model]} | [{band}](final/figures/{name}.png) | {', '.join(chosen)} |"
            )
            count += 1
    area = interval(scores.area.to_numpy(), draws, confidence)
    table = "\n".join(rows)
    links = "\n".join(panels)
    weights = sum(p.endswith("best.pt") for p in hashes)
    report = f"""# Where did the models look?

ResNet’s positive Grad-CAM signal was most concentrated around the bones used to measure the angle. Both DINO attention maps gave those regions more weight than their size alone would suggest, while the frozen DINO regression head showed weaker overlap. These maps cannot establish that a model measured the endplate angles.

## Overlap across all test images

The combined L1 and S1 bone regions covered **{area}** of the image on average after dilation by {meta["radius"]} mm. A uniform map would put this same share of its mass there. The last column subtracts each image’s area share from its saliency share before averaging.

| Model | Map | Mean mass inside (CI) | Mean excess over area (CI, percentage points) |
|---|---|---:|---:|
{table}

Intervals are {confidence:.0%} percentile intervals from {meta["resamples"]} bootstrap draws of {len(set(groups))} patient groups, using seed {meta["seed"]}. Each draw keeps images from the same group together. The training-mean baseline ignores the image and has no spatial map.

## Reading the maps

Grad-CAM highlights features that locally support a larger predicted angle. We averaged spatial gradients of the degree output to weight channels at ResNet’s layer4 or the first convolution of each DINO regression head, then kept positive contributions. Negative contributions are invisible here. The coarse feature grids blur precise boundaries.

DINO attention shows how strongly the last classification token attended to patches, averaged across heads using eager attention. Both regressors use patch tokens and discard the classification token. Frozen DINO uses the {meta["config"]["dino_frozen"]["layer"]}-from-last block, so its final attention comes from beyond the features used for prediction. Attention alone cannot explain the predicted angle.

We averaged each method’s maps across {folds} frozen folds in full precision, then interpolated to the preprocessed image frame. Scores divide the mass inside the outlined region by total map mass before display scaling. The original slice and bone identification rules were reused. Dilation used native image spacing and nearest-neighbour mapping into the centred field. Masks were used only for scoring and outlines. A central location or surrounding anatomy could also explain overlap.

## Private slide panels

Cases are ranked separately by saved absolute error, using the bottom, central and top {len(chosen)} ranks. For an odd cohort the central window takes the extra lower rank. Matching aliases identify shared cases across models. Colours are scaled to each map’s peak. Links require local MRI figures.

| Model | Error band | Cases in display order |
|---|---|---|
{links}

Regenerate with `uv run python -m lordosis.explain_report`. The original evaluation logged configuration hashes only. File times preceded evaluation and the refit configurations matched. The weight hashes establish stability during this explanation pass, with no independent historical weight digest.

## Verification

| Check | Result | Evidence |
|---|---|---|
| Frozen split, checkpoint training membership and target scaling | PASS | {weights} fold checkpoints, {n} test aliases |
| Explanation log and SHA-256 comparison | PASS | {len(events)} log records, {len(hashes)} unchanged files including the pretrained backbone, evaluation outputs and lock |
| Reference geometry and both bones visible | PASS | {n} aligned image and mask pairs |
| Finite nonnegative maps with positive mass, scores reproduced | PASS | {n * len(rows)} maps and {n} area shares |
| Distinct examples and nonempty exports | PASS | {count} private PNG/PDF pairs |
| Automated tests | PASS | {tests["tests"]} passed |
"""
    (plotting.FINAL.parent / "T13_interpretability.md").write_text(
        report, encoding="utf-8"
    )


if __name__ == "__main__":
    main()
