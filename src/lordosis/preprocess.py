"""Centred sagittal images. Input axes are AP, SI and output axes are SI, AP."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import affine_transform

from lordosis.splits import CACHE

SLICES = CACHE / "slices"
FOV = 280
STEP = 0.8
SHIFT = 0.03
ZOOM = 0.05
INTENSITY = 0.1


def resample(
    plane: np.ndarray,
    spacing: tuple[float, float],
    fov: float = FOV,
    *,
    mask: bool = False,
) -> np.ndarray:
    """Combine isotropic sampling and symmetric pad/crop in one interpolation."""
    n = round(fov / STEP)
    if n <= 0 or not np.isclose(n * STEP, fov):
        raise ValueError("Field must be a positive multiple of pixel spacing")
    ratio = STEP / np.asarray(spacing)
    offset = (np.array(plane.shape) - 1 - ratio * (n - 1)) / 2
    return affine_transform(
        plane,
        np.diag(ratio),
        offset,
        output_shape=(n, n),
        output=np.float32,
        order=0 if mask else 1,
    ).T.copy()


def preprocess(
    plane: np.ndarray, spacing: tuple[float, float], fov: float = FOV
) -> np.ndarray:
    """Clip and scale independently after resampling."""
    image = resample(plane, spacing, fov)
    low, high = np.percentile(image, [0.5, 99.5])
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("Invalid slice intensity range")
    return np.clip((image - low) / (high - low), 0, 1).astype(np.float16)


@dataclass(frozen=True)
class Light:
    """Forward zoom around centre followed by AP and SI shifts in frame units."""

    scale: float
    dx: float
    dy: float
    brightness: float
    contrast: float
    gamma: float

    @classmethod
    def draw(cls, rng: np.random.Generator) -> "Light":
        """Sample independent uniform perturbations."""
        return cls(
            rng.uniform(1 - ZOOM, 1 + ZOOM),
            *rng.uniform(-SHIFT, SHIFT, 2),
            *rng.uniform(1 - INTENSITY, 1 + INTENSITY, 3),
        )

    def apply(self, image: np.ndarray, *, mask: bool = False) -> np.ndarray:
        """Use nearest neighbours for QC masks with identical spatial mapping."""
        centre = (np.array(image.shape) - 1) / 2
        shift = np.array([self.dy, self.dx]) * image.shape
        out = affine_transform(
            image.astype(np.float32, copy=False),
            np.eye(2) / self.scale,
            centre - (centre + shift) / self.scale,
            order=0 if mask else 1,
            mode="grid-constant",
        )
        if mask:
            return out
        mean = out.mean()
        out -= mean
        out *= self.contrast
        out += mean
        out *= self.brightness
        np.clip(out, 0, 1, out=out)
        return out**self.gamma
