"""Preprocessing checks on artificial slices only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from lordosis.data import LordosisDataset
from lordosis.preprocess import Light, preprocess, resample


def test_endplate_angle(record_property) -> None:
    """Recover both tilts from the transformed intensities in physical orientation."""
    ap, si = np.ogrid[-200:201, -175:176]
    x, y = ap * 0.6, si * 0.9
    angles = [-15, 32]
    image = sum(
        np.exp(-(((y - offset + x * np.tan(np.deg2rad(angle))) / 1.6) ** 2))
        for offset, angle in zip([-55, 55], angles, strict=True)
    ) * (abs(x) < 45)
    cached = preprocess(image, (0.6, 0.9))
    assert cached.dtype == np.float16 and cached.shape == (350, 350)
    rng = np.random.default_rng(42)
    errors = []
    for _ in range(20):
        moved = Light.draw(rng).apply(cached)
        estimated = []
        for half in np.split(moved, 2):
            rows, cols = np.where(half > 0.45)
            estimated.append(-np.rad2deg(np.arctan(np.polyfit(cols, rows, 1)[0])))
        errors.append(abs(np.diff(estimated).item() - np.diff(angles).item()))
    record_property("max_error_deg", max(errors))
    assert max(errors) <= 1


def test_paired_mapping() -> None:
    """AP shifts right and superior shifts up, including symmetric padding."""
    x = np.zeros((101, 121))
    x[60, 60] = 1
    aug = Light(1, 0.03, -0.02, 1, 1, 1)
    for mask in (False, True):
        out = aug.apply(resample(x, (0.8, 0.8), 80.8, mask=mask), mask=mask)
        assert np.unravel_index(out.argmax(), out.shape) == (48, 63)


@pytest.mark.parametrize(
    ("role", "alias", "size"),
    [("train", "a", 448), ("val", "b", 518), ("test", "c", 448)],
)
def test_roles(tmp_path: Path, role: str, alias: str, size: int) -> None:
    """Held-out roles must match unaugmented output exactly."""
    rows = pd.DataFrame(
        {
            "alias": list("abc"),
            "fold": ["1", "0", "-"],
            "split": ["train", "train", "test"],
            "LL": [30.0] * 3,
        }
    )
    np.save(tmp_path / f"{alias}.npy", np.eye(100, dtype=np.float16))
    opts = {"role": role, "fold": 0, "size": size, "folder": tmp_path}
    ds = LordosisDataset(rows, **opts)
    torch.manual_seed(42)
    image, ll, name = ds[0]
    assert len(ds) == 1 and (ll, name) == (30.0, alias)
    assert image.shape == (3, size, size) and image.dtype == torch.float32
    plain = LordosisDataset(rows, augment="none", **opts)[0][0]
    assert torch.equal(image, plain) == (role != "train")
    rgb = (
        image * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        + torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    )
    torch.testing.assert_close(rgb, rgb[:1].expand_as(rgb))
