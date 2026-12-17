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
from lordosis.geometry import boundary_pixels, trim_endplate
from lordosis.labels import AUDIT, CONFIG, CSV, FLAGS, LABELS, QC, SQUARE, measure
from lordosis.plotting import ground_truth_figures

REPORT = PROJECT_ROOT / "reports/T03_ground_truth.md"
RESULTS = PROJECT_ROOT / "runs/t03_checks.json"


def audit_masks(manifest: pd.DataFrame) -> dict:
    """Recheck the slice search and reconstruct lumbar and fit extents."""
    cfg = json.loads(AUDIT.read_text(encoding="utf-8"))["config"]
    rows = pd.read_csv(LABELS).merge(manifest[["alias", "mask_path"]], on="alias")
    checked = mismatches = inferior_s1 = 0
    fits = wrong_margin = 0
    choices = lumbar = wrong_lumbar = 0
    for row in rows.itertuples():
        image = nib.load(row.mask_path)
        volume = np.asarray(image.dataobj)
        spacing = np.asarray(image.header.get_zooms()[:2], dtype=float)
        center = (volume.shape[2] - 1) / 2
        indices = [
            i
            for i in range(volume.shape[2])
            if abs(i - center) <= cfg["central_radius"]
        ]
        area = {i: np.count_nonzero(volume[:, :, i] == 3) for i in indices}
        if not any(area.values()):
            area = {i: np.count_nonzero(volume[:, :, i]) for i in indices}
        indices.sort(key=lambda i: (-area[i], abs(i - center), i))
        chosen = indices[0]
        for i in indices:
            if "L1" in measure(volume[:, :, i], tuple(spacing), cfg).levels:
                chosen = i
                break
        choices += int(indices[0] == row.initial_slice_idx and chosen == row.slice_idx)
        if pd.isna(row.bones_below_s1):
            continue
        mask = volume[:, :, row.slice_idx]
        pixel_area = spacing.prod()
        bone_map = label(mask == 1, connectivity=2)
        disc_map = label(mask == 2, connectivity=2)
        discs = [
            d
            for d in regionprops(disc_map)
            if d.area * pixel_area >= cfg["min_area_mm2"]
        ]
        bones = sorted(
            (
                p
                for p in regionprops(bone_map)
                if p.area * pixel_area >= cfg["min_area_mm2"]
            ),
            key=lambda p: p.centroid[1],
        )
        anchor = len(bones) - 1 - int(row.bones_below_s1)
        if pd.notna(row.L1_at_border):
            lumbar += 1
            bodies = bones[anchor - 5 : anchor]
            heights = sorted(p.image.shape[1] * spacing[1] for p in bodies)
            ratio = heights[-1] / np.median(heights[:-1])
            # Independently check for fully enclosed disc spans using bounding boxes.
            levels = [
                f"L{i}"
                for i, p in enumerate(bodies, 1)
                if any(p.bbox[1] < d.bbox[1] and d.bbox[3] < p.bbox[3] for d in discs)
            ]
            saved_levels = (
                []
                if pd.isna(row.internal_disc_levels)
                else row.internal_disc_levels.split(",")
            )
            wrong_lumbar += int(
                not np.isclose(ratio, row.max_height_ratio)
                or levels != sorted(saved_levels)
            )
        for index, saved, margin in (
            (anchor, row.S1_at_border, row.S1_fit_margin_px),
            (anchor - 5, row.L1_at_border, row.L1_fit_margin_px),
        ):
            if pd.isna(saved):
                continue
            x0, y0, x1, y1 = bones[index].bbox
            contact = x0 == 0 or y0 == 0 or x1 == mask.shape[0] or y1 == mask.shape[1]
            checked += 1
            mismatches += int(contact != saved)
            inferior_s1 += int(index == anchor and y1 == mask.shape[1])
            if pd.isna(margin):
                continue
            fits += 1
            bone = bone_map == bones[index].label
            if index != anchor and row.l1_fallback:
                edge = boundary_pixels(bone)
            else:
                above = bones[index - 1].centroid[1] if index else -np.inf
                contacts = []
                links = []
                for d in discs:
                    if not above < d.centroid[1] < bones[index].centroid[1]:
                        continue
                    disc = disc_map == d.label
                    edge = boundary_pixels(bone, disc, fallback=False)
                    if len(edge):
                        contacts.append(edge)
                        if index and len(
                            boundary_pixels(
                                bone_map == bones[index - 1].label, disc, fallback=False
                            )
                        ):
                            links.append(edge)
                # Only L1 allows a superior disc without an adjoining bone above.
                if index == anchor or len(links) == 1:
                    contacts = links
                if len(contacts) != 1:
                    wrong_margin += 1
                    continue
                edge = contacts[0]
            x, y = (trim_endplate(edge * spacing) / spacing).T
            width, height = mask.shape
            distance = min(x.min(), y.min(), width - 1 - x.max(), height - 1 - y.max())
            wrong_margin += int(round(distance) != margin)
    return {
        "choices": choices,
        "lumbar": lumbar,
        "wrong_lumbar": wrong_lumbar,
        "checked": checked,
        "mismatches": mismatches,
        "inferior_s1": inferior_s1,
        "fits": fits,
        "wrong_margin": wrong_margin,
    }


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
        "mask_audit": audit_masks(manifest),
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
    targets = data[["L1_at_border", "S1_at_border"]]
    bone_contact = targets.eq(True).any(axis=1)
    margins = data[["L1_fit_margin_px", "S1_fit_margin_px"]]
    near_edge = margins.le(cfg["border_margin_px"]).any(axis=1)
    border_flag = flags.map(lambda row: "truncated_at_border" in row)
    border_matches = (border_flag == near_edge).sum()
    edge_kept = (near_edge & data.included).sum()
    only_border = data["flags"].eq("truncated_at_border").sum()
    boxes = checks["mask_audit"]
    complete = margins.loc[included.index].notna().all(axis=1).sum()
    switched = data.initial_slice_idx != data.slice_idx
    alternatives = (
        ", ".join(
            f"{r.alias} (slice {r.initial_slice_idx} to {r.slice_idx}, {r.flags if not r.included else 'included'})"
            for r in data[switched].itertuples()
        ).replace("|", ", ")
        or "none"
    )
    tall = data.max_height_ratio.gt(cfg["max_height_ratio"])
    fragment = data.internal_disc_levels.notna()
    merged = ", ".join(data.loc[tall | fragment, "alias"]) or "none"
    affected = ", ".join(data.loc[border_flag, "alias"]) or "none"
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
        "truncated_at_border": near_edge,
        "merged_bone": tall | fragment,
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
            "Slice ranking and first complete chain, keeping original if none",
            boxes["choices"] == total,
            f"{boxes['choices']}/{total} choices reproduced",
        ),
        (
            "Lumbar heights and internal disc levels from independent component bounds",
            boxes["lumbar"]
            == data.max_height_ratio.count()
            == data.L1_at_border.count()
            > 0
            and boxes["wrong_lumbar"] == 0,
            f"{boxes['lumbar']} complete chains, {boxes['wrong_lumbar']} disagreements",
        ),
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
            "Independent bounding boxes confirm whole-bone contact for comparison",
            boxes["checked"] == targets.count().sum() > 0 and boxes["mismatches"] == 0,
            f"{boxes['checked']} assigned bones, {boxes['mismatches']} disagreements",
        ),
        (
            "Fit margins reconstructed from separately labelled masks",
            boxes["fits"]
            == margins.count().sum()
            == data[["L1_rms_mm", "S1_rms_mm"]].count().sum()
            > 0
            and boxes["wrong_margin"] == 0,
            f"{boxes['fits']} fits, {boxes['wrong_margin']} disagreements",
        ),
        (
            "Border flag agrees with L1 and S1 fit margins on the measurement slice",
            border_matches == total and complete == len(included) and edge_kept == 0,
            f"{border_matches}/{total} flags correct, both levels checked in {complete}/{len(included)} retained, {edge_kept} retained within the border margin",
        ),
        (
            "L1 fits entirely on the top image edge excluded",
            frame == 0,
            f"{frame} retained of {clipped} such fits",
        ),
    ]
    text = f"""# Automatic reference angles

The masks yielded a lower-back curve angle for {data.LL.count()} of {total} usable scans. The automatic checks retained {len(angles)} and excluded {len(flagged)}. These angles come from the shapes in the masks and have no independent radiologist measurement for comparison.

## How the angle was measured

Within ±{cfg["central_radius"]} slices of the geometric centre, the algorithm selects the largest canal area. If the canal is absent, it uses the largest labelled area. Ties favour the nearest slice to the centre, then the lower index.

Bone and disc regions are separated using {checks["neighbours"]}-neighbour connectivity. Regions smaller than {cfg["min_area_mm2"]} mm² are discarded. The remaining regions are ordered by the height of their centres. A link requires a unique disc between consecutive bones that touches both, including diagonal contact.

Starting from the bottom, the first link with a lower bone at least {cfg["sacrum_ratio"]} times the median bone area defines S1. The algorithm follows successive links up to L1. If this chain is incomplete, it tries the remaining slices in the same window in ranked order. It stops at the first complete chain and applies all checks there, including comparison with its immediate neighbours. If no chain is complete, the original slice stays in the gallery as excluded.

The algorithm fits the upper edge touching the disc above each target bone. If the upper disc cannot be identified at L1, the first bone pixel in each column supplies that edge.

The fit uses the central {checks["retained_fraction"]:.0%} of each edge in millimetres and minimises perpendicular distances. Tilt is positive when the front is lower. Lumbar lordosis (LL) equals S1 tilt minus L1 tilt. The masks do not independently verify level numbering.

![Artificial example of the two endplate fits](final/figures/T03_schematic.png)

## Automatic exclusions

Any flag excludes a volume. Counts can overlap. A failed chain on either neighbouring slice prevents confirmation of the selected measurement. Fit error, angle range, merged bones and distance from the image edge refer to the selected slice only.

| Flag | Rule | Volumes |
|---|---|---:|
| chain_broken | Missing link, incomplete chain or unmeasurable edge | {counts["chain_broken"]} |
| s1_not_sacrum_like | Links exist but no lower bone meets the size rule | {counts["s1_not_sacrum_like"]} |
| high_residual | Either root mean square fit error exceeds {cfg["max_rms_mm"]} mm | {counts["high_residual"]} |
| slice_unstable | Either adjacent angle differs by more than {cfg["max_delta_deg"]:.1f}° | {counts["slice_unstable"]} |
| out_of_range | LL outside {cfg["min_ll_deg"]:.1f}° to {cfg["max_ll_deg"]:.1f}° | {counts["out_of_range"]} |
| truncated_at_border | Any pixel used in the final L1 or S1 fit lies within {cfg["border_margin_px"]} pixels of any image edge, inclusive | {counts["truncated_at_border"]} |
| merged_bone | Any L1–L5 height exceeds {cfg["max_height_ratio"]} times the median of the others, or an internal disc fragment is present | {counts["merged_bone"]} |

Of {(switched | data.L1_at_border.isna()).sum()} scans missing a complete chain on the preferred slice, {switched.sum()} had a complete chain elsewhere in the search window and {(switched & data.included).sum()} passed all checks. The list of slice changes includes {alternatives}.

A merged bone can shift the level count. The check compares superior-to-inferior heights in millimetres and looks for a retained disc component outside the chain whose entire vertical span lies strictly inside a lumbar bone’s span. The flag caught {merged}. Height alone accounted for {(tall & ~fragment).sum()}, a fragment alone for {(fragment & ~tall).sum()} and both for {(tall & fragment).sum()}.

The border check measures the shortest distance from the points remaining after trimming to the outermost row or column. A cut-off bone can make the image frame look like a straight endplate. The scans flagged by this check were {affected}. The border flag alone excluded {only_border} of them.

The sacrum reached the bottom edge in {boxes["inferior_s1"]} scans. Contact elsewhere on a bone can leave the fitted edge fully visible. Of the retained scans, {(bone_contact & data.included).sum()} had such contact and would have been excluded by the previous whole-bone rule.

Of {assigned.sum()} scans with an S1 assignment, {changed.sum()} selected a different bone from the lowest retained bone on the same slice. This includes {changed[data.included].sum()} retained scans. There was no anchor to compare in {(~assigned).sum()} scans. The upper-edge fallback was used in {data.l1_fallback.eq(True).sum()} selected slices.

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
