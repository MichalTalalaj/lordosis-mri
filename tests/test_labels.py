"""Synthetic checks of slice selection, anatomic ordering and exclusions."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from lordosis.geometry import LineFit
from lordosis.labels import (
    CONFIG,
    Measurement,
    components,
    make_row,
    measure,
    measure_volume,
    select_slice,
)
from lordosis.plotting import contact_sheet, schematic_mask

CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def stack() -> np.ndarray:
    """Six bones with five intervening discs and an optional superior disc."""
    mask = np.zeros((80, 170), np.uint8)
    for i in range(6):
        start = 10 + 25 * i
        mask[20:60, start : start + 20] = 1
        mask[20:60, start - 5 : start] = 2
    return mask


def test_slice_window_ties_and_no_canal() -> None:
    mask = np.zeros((10, 10, 11), np.uint8)
    mask[:, :, 1] = 3
    mask[:5, :, 2] = 1
    mask[:3, :, 5] = 1
    assert select_slice(mask, 3) == 2
    mask[0, 0, 8] = mask[0, 0, 4] = 3
    assert select_slice(mask, 3) == 4
    mask[1, 0, 8] = 3
    assert select_slice(mask, 3) == 8
    mask = np.zeros((10, 10, 8), np.uint8)
    assert select_slice(mask, 3) == 3


def test_area_and_diagonal_connectivity() -> None:
    mask = np.zeros((30, 30))
    mask[:4, :5] = mask[4:8, 5:10] = 1
    mask[20:23, 20:30] = 1
    parts = components(mask, 1, (0.5, 1), 20)
    assert len(parts) == 1 and parts[0].area == 20


def test_real_pipeline_on_synthetic_mask() -> None:
    result = measure(schematic_mask(), (0.5, 0.5), CFG)
    assert result.ll == pytest.approx(40, abs=1)
    assert list(result.levels) == ["S1", "L5", "L4", "L3", "L2", "L1", "T12"]
    assert not result.failure and not result.l1_fallback
    assert make_row("P001", 2, result, result, result, CFG)["included"]


def test_anchor_ignores_lower_fragment_and_accepts_partial_field() -> None:
    mask = stack()
    mask[20:40, 160:] = 1
    result = measure(mask, (0.5, 0.9), CFG)
    assert result.below_s1 == 1 and result.ll == 0
    assert not result.l1_fallback
    assert "T12" not in result.levels
    mask[:, :10] = 0
    result = measure(mask, (0.5, 0.9), CFG)
    assert result.l1_fallback and result.ll == 0 and not result.frame_only
    clipped = measure(mask[:, 15:], (0.5, 0.9), CFG)
    assert clipped.l1_fallback and clipped.frame_only


def test_broken_chain_or_absent_contact() -> None:
    mask = stack()
    mask[:, 55:60] = 0
    assert measure(mask, (1, 1), CFG).failure == "chain_broken"
    mask = stack()
    mask[:, 134] = 0
    assert measure(mask, (1, 1), CFG).failure == "chain_broken"


def test_fallback_restarts_neighbour_checks_at_first_complete_slice() -> None:
    volume = np.repeat(stack()[:, :, None], 11, axis=2)
    volume[:8, :, 5] = 3
    volume[:7, :, 4] = volume[:7, :, 8] = 3
    volume[:9, :, 1] = 3  # Outside the search window.
    volume[:, 55:60, 5] = 0
    row, result = measure_volume("P001", volume, (1, 1), CFG)
    assert row["initial_slice_idx"] == 5 and row["slice_idx"] == 4
    assert result.ll == row["LL_prev"] == 0
    assert row["failure_next"] == row["flags"] == "chain_broken"
    assert not row["included"]  # Do not keep searching for an unflagged slice.
    volume[:, 55:60, 4] = 0
    row, _ = measure_volume("P001", volume, (1, 1), CFG)
    assert row["slice_idx"] == 8 and row["included"]
    volume[:, 55:60, 2:9] = 0
    row, _ = measure_volume("P001", volume, (1, 1), CFG)
    assert row["slice_idx"] == 5 and row["flags"] == "chain_broken"


def test_fallback_does_not_bypass_slice_instability() -> None:
    volume = np.repeat(stack()[:, :, None], 9, axis=2)
    volume[:8, :, 4] = 3
    volume[:, 55:60, 4] = 0
    volume[:7, :, 6] = 3
    for x in range(20, 60):
        volume[x, 135 : 135 + (59 - x) // 5, 7] = 2
    row, _ = measure_volume("P001", volume, (1, 1), CFG)
    assert row["slice_idx"] == 6 and row["LL_next"] > CFG["max_delta_deg"]
    assert row["flags"] == "slice_unstable" and not row["included"]


@pytest.mark.parametrize("height,expected", [(30, ""), (31, "merged_bone")])
def test_height_relative_to_other_lumbar_bones(height: int, expected: str) -> None:
    mask = stack()
    mask[60, 60] = 1
    mask[61, 60 : 60 + height] = 1
    result = measure(mask, (0.5, 0.9), CFG)
    row = make_row("P001", 2, result, result, result, CFG)
    assert row["flags"] == expected


def test_internal_disc_alone_excludes_without_slice_switch() -> None:
    volume = np.repeat(stack()[:, :, None], 7, axis=2)
    volume[25:35, 40:45, 3] = 2
    row, _ = measure_volume("P001", volume, (0.5, 0.9), CFG)
    assert row["slice_idx"] == 3 and not row["included"]
    assert row["flags"] == "merged_bone" and row["internal_disc_levels"] == "L2"


@pytest.mark.parametrize(
    "level,extension",
    [
        ("L1", (19, slice(0, 10))),
        ("L1", (slice(0, 20), 20)),
        ("S1", (slice(60, None), 145)),
        ("S1", (30, slice(155, None))),
    ],
)
def test_border_contact_away_from_fit_is_allowed(level: str, extension: tuple) -> None:
    mask = stack()
    normal = measure(mask, (1, 1), CFG)
    mask[extension] = 1
    clipped = measure(mask, (1, 1), CFG)
    row = make_row("P001", 2, clipped, normal, normal, CFG)
    assert row["LL"] == normal.ll
    assert row["included"] and not row["flags"]
    assert row[f"{level}_at_border"]


@pytest.mark.parametrize("distance", [0, 1, 2, 3])
def test_border_distance_on_measurement_slice_only(distance: int) -> None:
    normal = measure(stack(), (0.5, 0.9), CFG)
    clipped = measure(stack()[:, 10 - distance :], (0.5, 0.9), CFG)
    row = make_row("P001", 2, clipped, normal, normal, CFG)
    assert row["L1_fit_margin_px"] == distance
    assert row["flags"] == ("truncated_at_border" if distance <= 2 else "")
    assert row["included"] == (distance > 2)
    assert make_row("P001", 2, normal, clipped, clipped, CFG)["included"]


@pytest.mark.parametrize("posterior", [False, True])
@pytest.mark.parametrize("width,margin", [(20, 2), (30, 3)])
def test_border_uses_only_trimmed_s1_points(
    posterior: bool, width: int, margin: int
) -> None:
    mask = stack()
    mask[:, 130:] = 0
    mask[:width, 130:135] = 2  # Diagonal contact adds one more point before trimming.
    mask[:40, 135:155] = 1
    if posterior:
        mask = mask[::-1]
    result = measure(mask, (0.5, 0.9), CFG)
    row = make_row("P001", 2, result, result, result, CFG)
    assert row["S1_fit_margin_px"] == margin
    assert row["flags"] == ("truncated_at_border" if margin <= 2 else "")


def test_only_target_bones_trigger_border_exclusion() -> None:
    mask = stack()
    mask[:20, 45] = 1  # L2
    mask[20:40, 160:] = 1  # separate fragment below S1
    mask[1:20, 20] = 1  # L1 stops one pixel short
    result = measure(mask, (1, 1), CFG)
    assert make_row("P001", 2, result, result, result, CFG)["included"]


def test_sacral_size_and_lowest_qualifying_disc() -> None:
    mask = stack()
    mask[:, 151:155] = 0
    assert measure(mask, (1, 1), CFG).ll == 0
    mask[:, 150:155] = 0
    result = measure(mask, (1, 1), CFG)
    assert result.skipped_discs == 1 and result.failure == "chain_broken"
    mask[:, :110] = 0
    mask[:, 145:] = 0
    assert measure(mask, (1, 1), CFG).failure == "s1_not_sacrum_like"


@pytest.mark.parametrize(
    "ll,rms,delta,flags",
    [
        (0, 1.5, 5, ""),
        (90, 1.5, 5, ""),
        (-0.01, 1.51, 5.01, "high_residual|slice_unstable|out_of_range"),
        (90.1, 1, 0, "out_of_range"),
        (45, 1, 5.01, "slice_unstable"),
    ],
)
def test_thresholds(ll: float, rms: float, delta: float, flags: str) -> None:
    line = LineFit(np.zeros(2), np.array([1.0, 0.0]), rms)
    main = Measurement(lines={"L1": line}, ll=ll)
    other = Measurement(ll=ll - delta)
    for pair in ((main, other), (other, main)):
        row = make_row("P001", 2, main, *pair, CFG)
        assert row["flags"] == flags and row["included"] == (not flags)


def test_missing_neighbour_and_gallery(tmp_path: Path) -> None:
    main = Measurement(ll=42)
    valid = make_row("P001", 2, main, main, main, CFG)
    failed = make_row("P002", 2, main, Measurement(failure="chain_broken"), main, CFG)
    assert failed["flags"] == "chain_broken" and not failed["included"]
    contact_sheet(tmp_path, [valid, failed])
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert html.index("P002.png") < html.index("P001.png")
    assert 'data-ll="42"' in html
