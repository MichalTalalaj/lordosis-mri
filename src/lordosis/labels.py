"""Measure lumbar lordosis on sagittal PIR masks and save the local QC set."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

from lordosis.config import PROJECT_ROOT
from lordosis.geometry import (
    LineFit,
    Spacing,
    boundary_pixels,
    fit_line,
    lordosis_deg,
    pixels_to_mm,
    trim_endplate,
)
from lordosis.manifest import CACHE, CSV

CONFIG = PROJECT_ROOT / "configs/labels.yaml"
LABELS = CACHE / "labels_auto.csv"
QC = CACHE / "qc"
AUDIT = CACHE / "labels_audit.json"
LEVELS = ("S1", "L5", "L4", "L3", "L2", "L1", "T12")
FLAGS = (
    "chain_broken",
    "s1_not_sacrum_like",
    "high_residual",
    "slice_unstable",
    "out_of_range",
    "truncated_at_border",
    "merged_bone",
)
SQUARE = np.ones((3, 3), bool)


def ranked_slices(mask: np.ndarray, radius: int) -> list[int]:
    """Prefer canal area, then proximity to the geometric middle, then lower index."""
    center = (mask.shape[2] - 1) / 2
    indices = sorted(
        (i for i in range(mask.shape[2]) if abs(i - center) <= radius),
        key=lambda i: abs(i - center),
    )
    window = mask[:, :, indices]
    area = np.count_nonzero(window == 3, axis=(0, 1))
    if not area.any():
        area = np.count_nonzero(window, axis=(0, 1))
    return [indices[i] for i in np.argsort(-area, kind="stable")]


def select_slice(mask: np.ndarray, radius: int) -> int:
    """Return the preferred slice before checking the chain."""
    return ranked_slices(mask, radius)[0]


@dataclass
class Component:
    pixels: np.ndarray
    area: float
    center: np.ndarray

    def si_extent(self, spacing: Spacing) -> tuple[float, float]:
        """Return the SI bounds in mm, including the full last voxel."""
        si = np.flatnonzero(self.pixels.any(axis=0))
        return si[0] * spacing[1], (si[-1] + 1) * spacing[1]

    @property
    def at_border(self) -> bool:
        """Check the entire component, including corners, before any edge trimming."""
        p = self.pixels
        return bool(p[0].any() or p[-1].any() or p[:, 0].any() or p[:, -1].any())


def components(
    mask: np.ndarray, value: int, spacing: Spacing, minimum: float
) -> list[Component]:
    """Order retained eight-connected components by physical SI centroid."""
    labels, count = ndimage.label(mask == value, SQUARE)
    areas = np.bincount(labels.ravel()) * np.prod(spacing)
    parts = []
    for i in range(1, count + 1):
        if areas[i] >= minimum:
            pixels = labels == i
            center = np.argwhere(pixels).mean(axis=0) * spacing
            parts.append(Component(pixels, areas[i], center))
    return sorted(parts, key=lambda p: p.center[1])


def links_between(
    bones: list[Component], discs: list[Component]
) -> dict[int, Component]:
    """Map each lower bone index to the unique disc touching both adjacent bones."""
    links = {}
    for i in range(1, len(bones)):
        above, below = bones[i - 1 : i + 1]
        between = []
        for disc in discs:
            if above.center[1] < disc.center[1] < below.center[1]:
                near = ndimage.binary_dilation(disc.pixels, SQUARE)
                if (near & above.pixels).any() and (near & below.pixels).any():
                    between.append(disc)
        if len(between) == 1:
            links[i] = between[0]
    return links


@dataclass
class Measurement:
    levels: dict[str, Component] = field(default_factory=dict)
    lines: dict[str, LineFit] = field(default_factory=dict)
    fit_margin_px: dict[str, int] = field(default_factory=dict)
    failure: str = ""
    below_s1: int | None = None
    skipped_discs: int | None = None
    lowest_ratio: float | None = None
    frame_only: bool | None = None
    l1_fallback: bool | None = None
    max_height_ratio: float = np.nan
    internal_disc_levels: str = ""
    ll: float = np.nan
    fit_pixels: dict[str, np.ndarray] = field(default_factory=dict)


def check_lumbar_bones(
    result: Measurement, fragments: list[Component], spacing: Spacing
) -> None:
    """Look for unusually tall bodies and disc remnants inside their SI span."""
    spans = {name: result.levels[name].si_extent(spacing) for name in LEVELS[1:6]}
    heights = np.array([end - start for start, end in spans.values()])
    result.max_height_ratio = max(
        height / np.median(np.delete(heights, i)) for i, height in enumerate(heights)
    )
    remnants = [d.si_extent(spacing) for d in fragments]
    result.internal_disc_levels = ",".join(
        name
        for name, (start, end) in spans.items()
        if any(start < a and b < end for a, b in remnants)
    )


def measure(mask: np.ndarray, spacing: Spacing, cfg: dict) -> Measurement:
    """Find the lowest eligible disc, then trace the lumbar chain without skipping bones."""
    bones = components(mask, 1, spacing, cfg["min_area_mm2"])
    discs = components(mask, 2, spacing, cfg["min_area_mm2"])
    links = links_between(bones, discs)
    if not links:
        return Measurement(failure="chain_broken")
    median = np.median([b.area for b in bones])
    minimum = cfg["sacrum_ratio"] * median
    anchor = next((i for i in reversed(links) if bones[i].area >= minimum), None)
    if anchor is None:
        return Measurement(failure="s1_not_sacrum_like")

    result = Measurement(
        below_s1=len(bones) - 1 - anchor,
        skipped_discs=sum(i > anchor for i in links),
        lowest_ratio=bones[max(links)].area / median,
    )
    result.levels["S1"] = bones[anchor]
    for step, level in enumerate(LEVELS[1:], 1):
        if anchor - step + 1 not in links:
            if level == "T12":
                break
            result.failure = "chain_broken"
            return result
        result.levels[level] = bones[anchor - step]

    l1 = anchor - 5
    # The upper disc can be visible even when T12 is outside the field of view.
    top = links.get(l1)
    if top is None:
        candidates = [
            d
            for d in discs
            if (bones[l1 - 1].center[1] if l1 else -np.inf)
            < d.center[1]
            < bones[l1].center[1]
            and len(boundary_pixels(bones[l1].pixels, d.pixels, fallback=False))
        ]
        if len(candidates) == 1:
            top = candidates[0]
    result.l1_fallback = top is None
    # A tilted or irregular bone can overlap a normal adjacent disc in SI.
    chain_discs = [links[i] for i in range(l1 + 1, anchor + 1)] + [top]
    fragments = [d for d in discs if all(d is not link for link in chain_discs)]
    check_lumbar_bones(result, fragments, spacing)
    for level, disc in (("S1", links[anchor]), ("L1", top)):
        edge = boundary_pixels(
            result.levels[level].pixels,
            disc.pixels if disc else None,
            fallback=level == "L1",
        )
        try:
            trimmed = trim_endplate(pixels_to_mm(edge, spacing))
            result.lines[level] = fit_line(trimmed)
        except ValueError:
            result.failure = "chain_broken"
            return result
        # Only the points in the final fit count. Pixel centres on the frame have margin zero.
        points = np.rint(trimmed / spacing).astype(int)
        result.fit_pixels[level] = points
        result.fit_margin_px[level] = int(
            np.minimum(points, np.array(mask.shape) - 1 - points).min()
        )
        if level == "L1":
            result.frame_only = bool(np.all(points[:, 1] == 0))
    result.ll = lordosis_deg(result.lines["L1"].tilt_deg, result.lines["S1"].tilt_deg)
    return result


def make_row(
    alias: str,
    idx: int,
    main: Measurement,
    prev: Measurement,
    following: Measurement,
    cfg: dict,
) -> dict:
    """Keep adjacent slice failures separate from numerical disagreements."""
    flags = {m.failure for m in (main, prev, following) if m.failure}
    border = {
        f"{level}_at_border": main.levels[level].at_border
        if level in main.levels
        else None
        for level in ("L1", "S1")
    }
    if any(margin <= cfg["border_margin_px"] for margin in main.fit_margin_px.values()):
        flags.add("truncated_at_border")
    if any(line.rms_mm > cfg["max_rms_mm"] for line in main.lines.values()):
        flags.add("high_residual")
    if any(abs(main.ll - n.ll) > cfg["max_delta_deg"] for n in (prev, following)):
        flags.add("slice_unstable")
    if main.ll < cfg["min_ll_deg"] or main.ll > cfg["max_ll_deg"]:
        flags.add("out_of_range")
    if main.max_height_ratio > cfg["max_height_ratio"] or main.internal_disc_levels:
        flags.add("merged_bone")
    row = {
        "alias": alias,
        "slice_idx": idx,
        "max_height_ratio": main.max_height_ratio,
        "internal_disc_levels": main.internal_disc_levels,
        "LL": main.ll,
        "included": not flags,
        "flags": "|".join(f for f in FLAGS if f in flags),
        **border,
        "bones_below_s1": main.below_s1,
        "skipped_discs": main.skipped_discs,
        "skipped_prev": prev.skipped_discs,
        "skipped_next": following.skipped_discs,
        "l1_fallback": main.l1_fallback,
        "lowest_ratio": main.lowest_ratio,
        "l1_frame_only": main.frame_only,
        "frame_prev": prev.frame_only,
        "frame_next": following.frame_only,
        "failure": main.failure,
        "LL_prev": prev.ll,
        "LL_next": following.ll,
        "failure_prev": prev.failure,
        "failure_next": following.failure,
    }
    for level in ("L1", "S1"):
        line = main.lines.get(level)
        row[f"{level}_fit_margin_px"] = main.fit_margin_px.get(level)
        row[f"{level}_tilt_deg"] = line.tilt_deg if line else np.nan
        row[f"{level}_rms_mm"] = line.rms_mm if line else np.nan
    return row


def measure_volume(
    alias: str, mask: np.ndarray, spacing: Spacing, cfg: dict
) -> tuple[dict, Measurement]:
    """Try ranked slices until the chain is complete, then check its neighbours."""
    indices = ranked_slices(mask, cfg["central_radius"])
    initial = indices[0]
    idx = initial
    main = measure(mask[:, :, idx], spacing, cfg)
    if "L1" not in main.levels:
        for candidate in indices[1:]:
            other = measure(mask[:, :, candidate], spacing, cfg)
            if "L1" in other.levels:
                idx, main = candidate, other
                break
    prev, following = [
        measure(mask[:, :, i], spacing, cfg)
        if 0 <= i < mask.shape[2]
        else Measurement(failure="chain_broken")
        for i in (idx - 1, idx + 1)
    ]
    row = make_row(alias, idx, main, prev, following, cfg)
    row["initial_slice_idx"] = initial
    return row, main


def process(alias: str, image_path: Path, mask_path: Path, cfg: dict) -> dict:
    """Load one aligned sagittal pair and render only the chosen MRI slice."""
    from lordosis.plotting import save_qc

    image, labels = nib.load(image_path), nib.load(mask_path)
    if (
        image.shape != labels.shape
        or not np.allclose(image.affine, labels.affine)
        or nib.aff2axcodes(labels.affine) != ("P", "I", "R")
        or labels.header.get_xyzt_units()[0] != "mm"
    ):
        raise ValueError(f"{alias} requires aligned PIR images with millimetre spacing")
    spacing = tuple(map(float, labels.header.get_zooms()[:2]))
    mask = np.asarray(labels.dataobj)
    row, main = measure_volume(alias, mask, spacing, cfg)
    idx = row["slice_idx"]
    save_qc(
        QC / f"{alias}.png",
        image.dataobj[:, :, idx],
        mask[:, :, idx],
        spacing,
        main,
        row,
    )
    return row


def main() -> None:
    """Generate private automatic labels and the QC contact sheet."""
    from lordosis.plotting import contact_sheet

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    manifest = pd.read_csv(CSV)
    QC.mkdir(parents=True, exist_ok=True)
    rows = []
    for scan in manifest[manifest.usable].itertuples():
        rows.append(process(scan.alias, scan.image_path, scan.mask_path, cfg))
    pd.DataFrame(rows).to_csv(LABELS, index=False)
    contact_sheet(QC, rows)
    AUDIT.write_text(
        json.dumps({"config": cfg, "aligned_pairs": len(rows)}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} rows, {sum(r['included'] for r in rows)} included")


if __name__ == "__main__":
    main()
