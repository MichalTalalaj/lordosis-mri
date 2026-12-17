"""Known-angle masks with AP on axis zero and SI on axis one."""

import json
from collections.abc import Callable

import numpy as np
import pytest
from scipy.ndimage import rotate

from lordosis.geometry import (
    Spacing,
    boundary_pixels,
    fit_endplate,
    fit_line,
    lordosis_deg,
    pixels_to_mm,
    trim_endplate,
)


def synthetic(spacing: Spacing, tilts: tuple[float, float], noisy: bool) -> np.ndarray:
    """Draw two separate bones and the discs above them in one image."""
    ap, si = np.indices((400, 400))
    x = (ap - 200) * spacing[0]
    rng = np.random.default_rng(42)
    mask = np.zeros(ap.shape, dtype=np.uint8)
    for index, (angle, center) in enumerate(zip(tilts, (120, 280))):
        top = -x * np.tan(np.radians(angle))
        if noisy:
            top += rng.uniform(-1.2, 1.2, len(ap))[:, None]
        depth = (si - center) * spacing[1] - top
        inside = abs(x) <= 30
        mask[inside & (depth >= 0) & (depth < 12)] = 2 * index + 1
        mask[inside & (depth < 0) & (depth >= -5)] = 2 * index + 2
    return mask


def measure(mask: np.ndarray, spacing: Spacing) -> list[float]:
    """Recover both tilts and the signed angle from rasterized contacts."""
    angles = []
    for label in (1, 3):
        pixels = boundary_pixels(mask == label, mask == label + 1, fallback=False)
        angles.append(fit_endplate(pixels, spacing).tilt_deg)
    return [*angles, lordosis_deg(*angles)]


@pytest.mark.parametrize(
    "name,spacing,tilts,rotation,noisy",
    [
        ("Reference", (0.5, 0.5), (-5, 40), 0, False),
        ("Unequal spacing", (0.5, 0.9), (-5, 40), 0, False),
        ("Kyphosis", (0.5, 0.5), (20, -10), 0, False),
        ("Jagged edges", (0.5, 0.5), (-5, 40), 0, True),
        ("Rotation", (0.5, 0.5), (-5, 40), 15, False),
        ("Rotation", (0.5, 0.5), (-5, 40), -15, False),
    ],
)
def test_angles(
    name: str,
    spacing: Spacing,
    tilts: tuple[float, float],
    rotation: int,
    noisy: bool,
    record_property: Callable[[str, str], None],
) -> None:
    mask = synthetic(spacing, tilts, noisy)
    baseline = measure(mask, spacing)
    if rotation:
        mask = rotate(mask, rotation, reshape=False, order=0)
        name += f" {rotation:+}°"
    actual = measure(mask, spacing)
    expected = [tilts[0] - rotation, tilts[1] - rotation, tilts[1] - tilts[0]]
    tolerance = 2 if noisy else 1
    change = abs(actual[2] - baseline[2])
    record_property(
        "geometry",
        json.dumps(
            {
                "name": name,
                "spacing": spacing,
                "actual": actual,
                "expected": expected,
                "tolerance": tolerance,
                "change": change,
                "rotation": rotation,
            }
        ),
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
    if rotation:
        assert change <= 1
    if name == "Kyphosis":
        assert actual[2] < 0


def test_contact_radius_and_superior_fallback() -> None:
    bone = np.zeros((10, 12), bool)
    bone[2:8, 5:10] = True
    bone[2, 4] = True
    disc = np.zeros_like(bone)
    disc[5, 3] = True
    assert boundary_pixels(bone, disc, fallback=False).shape == (0, 2)
    np.testing.assert_array_equal(
        boundary_pixels(bone, disc, k=2), [[i, 5] for i in range(3, 8)]
    )
    expected = [[2, 4]] + [[i, 5] for i in range(3, 8)]
    np.testing.assert_array_equal(boundary_pixels(bone, disc), expected)
    np.testing.assert_array_equal(boundary_pixels(bone), expected)


def test_physical_extent_and_orthogonal_residual() -> None:
    pixels = np.column_stack((np.arange(11), np.arange(11)))
    mm = pixels_to_mm(pixels, (0.5, 0.9))
    np.testing.assert_allclose(mm[-1], [5, 9])
    np.testing.assert_allclose(
        trim_endplate(np.column_stack((np.arange(11), np.zeros(11)))),
        np.column_stack((np.arange(1, 10), np.zeros(9))),
    )
    line = fit_line(np.array([[0, 1], [1, 0], [4, 5], [5, 4]]))
    assert line.tilt_deg == pytest.approx(-45)
    assert line.rms_mm == pytest.approx(1 / np.sqrt(2))


def test_invalid_geometry() -> None:
    with pytest.raises(ValueError):
        pixels_to_mm(np.ones((3, 2)), (1, 0))
    with pytest.raises(ValueError):
        fit_line(np.zeros((3, 2)))
