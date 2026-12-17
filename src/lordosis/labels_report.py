"""Verify the automatic labels and regenerate the ground-truth report."""

import argparse
import json
import re
import subprocess
from xml.etree import ElementTree

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from skimage.measure import label, regionprops

from lordosis.config import PROJECT_ROOT
from lordosis.geometry import trim_endplate
from lordosis.labels import AUDIT, CONFIG, CSV, FLAGS, LABELS, QC, SQUARE
from lordosis.plotting import ground_truth_figures

REPORT = PROJECT_ROOT / "reports/T03_ground_truth.md"
RESULTS = PROJECT_ROOT / "runs/t03_checks.json"


def audit_borders(manifest: pd.DataFrame) -> dict:
    """Recheck assigned bones using bounding boxes from a separate labelling method."""
    cfg = json.loads(AUDIT.read_text(encoding="utf-8"))["config"]
    rows = pd.read_csv(LABELS).merge(manifest[["alias", "mask_path"]], on="alias")
    checked = mismatches = inferior_s1 = 0
    for row in rows.dropna(subset=["bones_below_s1"]).itertuples():
        image = nib.load(row.mask_path)
        mask = np.asarray(image.dataobj[:, :, row.slice_idx])
        pixel_area = float(np.prod(image.header.get_zooms()[:2], dtype=float))
        parts = regionprops(label(mask == 1, connectivity=2))
        bones = sorted(
            (p for p in parts if p.area * pixel_area >= cfg["min_area_mm2"]),
            key=lambda p: p.centroid[1],
        )
        anchor = len(bones) - 1 - int(row.bones_below_s1)
        for index, saved in (
            (anchor, row.S1_at_border),
            (anchor - 5, row.L1_at_border),
        ):
            if pd.isna(saved):
                continue
            x0, y0, x1, y1 = bones[index].bbox
            contact = x0 == 0 or y0 == 0 or x1 == mask.shape[0] or y1 == mask.shape[1]
            checked += 1
            mismatches += int(contact != saved)
            inferior_s1 += int(index == anchor and y1 == mask.shape[1])
    return {"checked": checked, "mismatches": mismatches, "inferior_s1": inferior_s1}


def verify() -> None:
    """Save test counts, gallery integrity and the current manifest's usable aliases."""
    RESULTS.parent.mkdir(exist_ok=True)
    xml = RESULTS.with_suffix(".xml")
    subprocess.run(
        ["uv", "run", "pytest", "-o", "junit_family=legacy", f"--junitxml={xml}"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    tests = ElementTree.parse(xml).findall(".//testcase")
    if any(t.find("skipped") is not None for t in tests):
        raise SystemExit("Incomplete pytest run")
    manifest = pd.read_csv(CSV)
    aliases = manifest.loc[manifest.usable, "alias"].tolist()
    valid = []
    for alias in aliases:
        try:
            with Image.open(QC / f"{alias}.png", formats=["PNG"]) as im:
                im.verify()
            valid.append(alias)
        except (OSError, SyntaxError):
            continue
    page = (QC / "index.html").read_text(encoding="utf-8")
    reference = np.column_stack((np.arange(101), np.zeros(101)))
    results = {
        "aliases": aliases,
        "border_audit": audit_borders(manifest),
        "valid_png": valid,
        "gallery": re.findall(r'<img [^>]*src="(P\d+)\.png"', page),
        "tests": len(tests),
        "geometry": sum(
            t.get("classname", "").endswith("test_geometry") for t in tests
        ),
        "neighbours": int(SQUARE.sum() - 1),
        "retained_fraction": np.ptp(trim_endplate(reference)[:, 0])
        / np.ptp(reference[:, 0]),
    }
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")


def render() -> None:
    """Rebuild figures and tables from persisted automatic results."""
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    cfg = audit["config"]
    checks = json.loads(RESULTS.read_text(encoding="utf-8"))
    data = pd.read_csv(LABELS)
    included = data[data.included]
    angles = included.LL
    ground_truth_figures(angles.to_numpy(), cfg)
    flagged = data[~data.included]
    expected = checks["aliases"]
    total = len(expected)
    png = checks["valid_png"]
    gallery = checks["gallery"]
    order = sorted(flagged.alias) + sorted(included.alias)
    finite = np.isfinite(angles).sum()
    delta = data[["LL_prev", "LL_next"]].sub(data.LL, axis=0).abs()
    pooled = delta.to_numpy().flatten()
    paired = pooled[np.isfinite(pooled)]
    kept = delta.loc[included.index].to_numpy().flatten()
    both = np.isfinite(kept).sum()
    flags = data["flags"].fillna("").str.split("|")
    counts = {f: sum(f in row for row in flags) for f in FLAGS}
    assigned = data.bones_below_s1.notna()
    changed = data.bones_below_s1.gt(0)
    l1_edge = data.L1_at_border.eq(True)
    s1_edge = data.S1_at_border.eq(True)
    touches = l1_edge | s1_edge
    border_flag = flags.map(lambda row: "truncated_at_border" in row)
    border_matches = (border_flag == touches).sum()
    edge_kept = (touches & data.included).sum()
    only_border = data["flags"].eq("truncated_at_border").sum()
    boxes = checks["border_audit"]
    targets = data[["L1_at_border", "S1_at_border"]]
    complete = targets.loc[included.index].notna().all(axis=1).sum()
    frame = included.l1_frame_only.eq(True).sum()
    clipped = data.l1_frame_only.eq(True).sum()
    tests = checks["tests"]
    geometry = checks["geometry"]
    aligned = audit["aligned_pairs"]
    consistent = (data.included == data["flags"].isna()).sum()
    rms = data[["L1_rms_mm", "S1_rms_mm"]].max(axis=1)
    failures = data[["failure", "failure_prev", "failure_next"]]
    rules = {
        "chain_broken": failures.eq("chain_broken").any(axis=1),
        "s1_not_sacrum_like": failures.eq("s1_not_sacrum_like").any(axis=1),
        "high_residual": rms > cfg["max_rms_mm"],
        "slice_unstable": delta.max(axis=1) > cfg["max_delta_deg"],
        "out_of_range": (data.LL < cfg["min_ll_deg"]) | (data.LL > cfg["max_ll_deg"]),
        "truncated_at_border": touches,
    }
    expected_flags = pd.DataFrame(rules).apply(
        lambda row: "|".join(row.index[row]), axis=1
    )
    matching = data["flags"].fillna("").eq(expected_flags).sum()
    table = [
        (
            "Aligned sagittal PIR pairs with spacing in mm",
            aligned == total,
            f"{aligned}/{total}",
        ),
        (
            "Saved thresholds match the configuration",
            cfg == yaml.safe_load(CONFIG.read_text(encoding="utf-8")),
            f"{len(cfg)} settings",
        ),
        (
            "Exactly one row per usable alias",
            sorted(data.alias) == sorted(expected) and data.alias.is_unique,
            f"{len(data)} rows for {total} usable volumes",
        ),
        ("Readable QC PNGs for usable aliases", png == expected, f"{len(png)}/{total}"),
        (
            "Gallery covers the same aliases, flagged first",
            gallery == order and len(order) == total,
            f"{len(gallery)} thumbnails",
        ),
        (
            "Exclusion reasons recomputed from saved measurements",
            matching == total,
            f"{matching}/{total} rows agree across {len(rules)} rules",
        ),
        (
            "Inclusion agrees with absence of flags",
            consistent == total,
            f"{consistent}/{total}",
        ),
        (
            "Finite included angles",
            finite == len(angles) > 0,
            f"{finite}/{len(angles)}",
        ),
        (
            "Both neighbours measured for included volumes",
            both == len(kept) > 0,
            f"{both}/{len(kept)} pairs, median absolute change {np.median(kept):.1f}°",
        ),
        (
            "Neighbour agreement across all measurable pairs",
            len(paired) > 0,
            f"{len(paired)}/{len(pooled)} pairs, median absolute change {np.median(paired):.1f}°",
        ),
        (
            "Pytest including the original geometry tests",
            tests >= geometry > 0,
            f"{tests} passed, including {geometry} geometry tests",
        ),
        (
            "Independent mask bounding boxes agree with border checks",
            boxes["checked"] == targets.count().sum() > 0 and boxes["mismatches"] == 0,
            f"{boxes['checked']} assigned bones, {boxes['mismatches']} disagreements",
        ),
        (
            "Border flag agrees with L1 or S1 contact on the measurement slice",
            border_matches == total and complete == len(included) and edge_kept == 0,
            f"{border_matches}/{total} flags correct, both levels checked in {complete}/{len(included)} retained, {edge_kept} retained with contact",
        ),
        (
            "L1 fits entirely on the top image edge excluded",
            frame == 0,
            f"{frame} retained of {clipped} such fits",
        ),
    ]
    text = f"""# Automatic reference angles

The masks yielded a lower-back curve angle for {data.LL.count()} of {total} usable scans. The automatic checks retained {len(angles)} and excluded {len(flagged)}. Border contact alone accounted for {only_border} exclusions.

## How the angle was measured

Within ±{cfg["central_radius"]} slices of the geometric centre, the algorithm selects the largest canal area. If the canal is absent, it uses the largest labelled area. Ties favour the nearest slice to the centre, then the lower index.

Bone and disc regions are separated using {checks["neighbours"]}-neighbour connectivity. Regions smaller than {cfg["min_area_mm2"]} mm² are discarded. The remaining regions are ordered by the height of their centres. A link requires a unique disc between consecutive bones that touches both, including diagonal contact.

Starting from the bottom, the first link with a lower bone at least {cfg["sacrum_ratio"]} times the median bone area defines S1. The algorithm follows successive links up to L1. It fits the upper edge touching the disc above each target bone. If the upper disc cannot be identified at L1, the first bone pixel in each column supplies that edge.

The fit uses the central {checks["retained_fraction"]:.0%} of each edge in millimetres and minimises perpendicular distances. Tilt is positive when the front is lower. Lumbar lordosis (LL) equals S1 tilt minus L1 tilt. The reference is a mask-derived estimate. There is no independent radiologist measurement for comparison, and the masks do not verify level numbering.

![Artificial example of the two endplate fits](final/figures/T03_schematic.png)

## Automatic exclusions

Any flag excludes a volume. Counts can overlap. A failed chain on either neighbouring slice prevents confirmation of the central measurement. Fit error, angle range and border contact refer to the selected measurement slice only.

| Flag | Rule | Volumes |
|---|---|---:|
| chain_broken | Missing link, incomplete chain or unmeasurable edge | {counts["chain_broken"]} |
| s1_not_sacrum_like | Links exist but no lower bone meets the size rule | {counts["s1_not_sacrum_like"]} |
| high_residual | Either root mean square fit error exceeds {cfg["max_rms_mm"]} mm | {counts["high_residual"]} |
| slice_unstable | Either adjacent angle differs by more than {cfg["max_delta_deg"]:.1f}° | {counts["slice_unstable"]} |
| out_of_range | LL outside {cfg["min_ll_deg"]:.1f}° to {cfg["max_ll_deg"]:.1f}° | {counts["out_of_range"]} |
| truncated_at_border | Any part of L1 or S1 touches any image edge | {counts["truncated_at_border"]} |

The border check uses the entire bone because a cut-off bone can produce a straight line along the image edge. L1 touched the border in {l1_edge.sum()} scans and S1 in {s1_edge.sum()}. In {boxes["inferior_s1"]} scans the S1 component reached the bottom edge. This rule can exclude scans even when the upper endplate is visible. The other checks alone would have retained {len(angles) + only_border} scans.

Of {assigned.sum()} scans with an S1 assignment, {changed.sum()} selected a different bone from the lowest retained bone on the same slice. This includes {changed[data.included].sum()} retained scans. There was no anchor to compare in {(~assigned).sum()} scans. The upper-edge fallback was used in {data.l1_fallback.eq(True).sum()} central slices.

## Included angles under the specified rules

Median LL was {angles.median():.1f}° with an interquartile range of {angles.quantile(0.25):.1f}° to {angles.quantile(0.75):.1f}°. The full range was {angles.min():.1f}° to {angles.max():.1f}°. The median absolute difference from a neighbour was {np.median(paired):.1f}° across all measurable pairs and {np.median(kept):.1f}° after exclusions. Each available neighbour contributes separately.

![Distribution of included reference angles](final/figures/T03_distribution.png)

Regenerate from the saved CSV and JSON with `uv run python -m lordosis.labels_report`.

## Verification

| Check | Result | Evidence |
|---|---|---|
"""
    for name, ok, evidence in table:
        text += f"| {name} | {'PASS' if ok else 'FAIL'} | {evidence} |\n"
    REPORT.write_text(text, encoding="utf-8")
    if not all(ok for _, ok, _ in table):
        raise SystemExit(
            "Verification requires attention. See reports/T03_ground_truth.md"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Refresh tests and QC file checks"
    )
    if parser.parse_args().verify:
        verify()
    render()
