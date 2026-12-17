"""Sagittal geometry in (anterior to posterior, superior to inferior) order."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

Spacing = tuple[float, float]


def pixels_to_mm(pixels: np.ndarray, spacing: Spacing) -> np.ndarray:
    """Scale AP and SI indices by their respective header spacings."""
    scale = np.asarray(spacing, dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected positive finite AP and SI spacings")
    return np.asarray(pixels) * scale


def boundary_pixels(
    a: np.ndarray, b: np.ndarray | None = None, k: int = 1, *, fallback: bool = True
) -> np.ndarray:
    """Return A's edge within k eight-neighbour steps of B, in pixels.

    If requested and contact is absent, take the most superior A pixel
    at each occupied AP index. Disable fallback for mandatory contact.
    """
    a = np.asarray(a, dtype=bool)
    if a.ndim != 2 or (b is not None and b.shape != a.shape) or k < 1:
        raise ValueError("Expected matching 2D masks and positive dilation radius")
    if b is not None:
        square = np.ones((3, 3), dtype=bool)
        edge = a & ~ndimage.binary_erosion(a, square)
        contact = np.argwhere(edge & ndimage.binary_dilation(b, square, iterations=k))
        if len(contact):
            return contact
    if not fallback:
        return np.empty((0, 2), dtype=int)
    ap = np.flatnonzero(a.any(axis=1))
    return np.column_stack((ap, a[ap].argmax(axis=1)))


@dataclass(frozen=True)
class LineFit:
    """A line through the centroid with a posterior-pointing unit vector."""

    center_mm: np.ndarray
    direction: np.ndarray
    rms_mm: float

    @property
    def tilt_deg(self) -> float:
        """Positive when the anterior end is inferior."""
        ap, si = self.direction
        return float(np.degrees(np.arctan2(-si, ap)))


def fit_line(points_mm: np.ndarray) -> LineFit:
    """Minimize squared perpendicular distances by principal component analysis."""
    points = np.asarray(points_mm, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("Need at least two finite AP/SI points")
    center = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
    if np.isclose(singular[0], singular[1]):
        raise ValueError("No unique principal axis")
    direction = axes[0] if axes[0, 0] >= 0 else -axes[0]
    return LineFit(center, direction, float(singular[1] / np.sqrt(len(points))))


def trim_endplate(points_mm: np.ndarray) -> np.ndarray:
    """Keep the central 80% of physical extent along the preliminary fit."""
    line = fit_line(points_mm)
    distance = (points_mm - line.center_mm) @ line.direction
    margin = 0.1 * np.ptp(distance)
    return points_mm[
        (distance >= distance.min() + margin) & (distance <= distance.max() - margin)
    ]


def fit_endplate(pixels: np.ndarray, spacing: Spacing) -> LineFit:
    """Convert the boundary to mm, trim its ends and refit."""
    return fit_line(trim_endplate(pixels_to_mm(pixels, spacing)))


def lordosis_deg(l1_tilt_deg: float, s1_tilt_deg: float) -> float:
    """Signed difference of superior endplate tilts."""
    return s1_tilt_deg - l1_tilt_deg
