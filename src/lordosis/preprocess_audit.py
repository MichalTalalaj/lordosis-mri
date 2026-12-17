"""Audit development visibility in physical coordinates before interpolation."""

import argparse
import json
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

from lordosis.config import PROJECT_ROOT
from lordosis.labels import CONFIG, measure
from lordosis.plotting import augmentation_grid
from lordosis.preprocess import (
    FOV,
    INTENSITY,
    SHIFT,
    SLICES,
    STEP,
    ZOOM,
    Light,
    preprocess,
    resample,
)
from lordosis.splits import CACHE, FROZEN, verify


def development() -> pd.DataFrame:
    """Select development records before opening any volumes."""
    groups = pd.read_csv(
        CACHE / "dataset_final.csv", usecols=["alias", "subject_group"]
    )
    splits = pd.read_csv(FROZEN, dtype=str)
    train = splits[splits.split == "train"]
    verify(groups, splits, tuple(train.alias))
    aliases = set(train.alias)
    rows = pd.read_csv(
        CACHE / "dataset_final.csv",
        usecols=[
            "alias",
            "subject_group",
            "image_path",
            "mask_path",
            "slice_idx",
            "LL",
        ],
        skiprows=[i for i, alias in enumerate(groups.alias, 1) if alias not in aliases],
    )
    if set(rows.alias) != aliases:
        raise ValueError("Development coverage mismatch")
    return rows.merge(train, on=["alias", "subject_group"], validate="one_to_one")


CSV = CACHE / "visibility.csv"
SETTINGS = CACHE / "visibility_settings.json"
GRID = CACHE / "augmentation.npz"


def audit(fov: float) -> None:
    """Cache development images and check paired transforms against original points."""
    rows = development()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = 42
    rng = np.random.default_rng(seed)
    draws = 20
    SLICES.mkdir(exist_ok=True)
    records = []
    samples = {}
    for row in rows.itertuples():
        image = nib.load(row.image_path)
        mask = nib.load(row.mask_path)
        if image.shape != mask.shape or not np.allclose(image.affine, mask.affine):
            raise ValueError(f"{row.alias} alignment mismatch")
        idx = int(row.slice_idx)
        spacing = tuple(map(float, image.header.get_zooms()[:2]))
        plane = np.asarray(mask.dataobj[:, :, idx])
        result = measure(plane, spacing, cfg)
        if not np.isclose(result.ll, row.LL):
            raise ValueError(f"{row.alias} level mismatch")
        points = np.vstack(
            [np.argwhere(result.levels["L1"].pixels), result.fit_pixels["S1"]]
        )
        mm = (points - (np.array(plane.shape) - 1) / 2) * spacing
        radius = np.abs(mm).max()
        path = SLICES / f"{row.alias}.npy"
        np.save(path, preprocess(np.asarray(image.dataobj[:, :, idx]), spacing, fov))
        x = np.load(path)
        if (
            x.dtype != np.float16
            or x.shape != (round(fov / STEP),) * 2
            or not 0 <= x.min() < x.max() <= 1
        ):
            raise ValueError(f"{row.alias} invalid cache")
        x = x.astype(np.float32)
        y = resample(plane, spacing, fov, mask=True)
        for i in range(draws):
            aug = Light.draw(rng)
            moved = aug.apply(x)
            labels = aug.apply(y, mask=True)
            if (
                moved.shape != labels.shape
                or not np.isfinite(moved).all()
                or not labels.any()
            ):
                raise ValueError(f"{row.alias} invalid pair")
            if i == 0 and row.fold != "0" and len(samples) < 16:
                samples[row.alias] = moved
            transformed = mm * aug.scale + fov * np.array([aug.dx, aug.dy])
            margin = fov / 2 - max(radius, np.abs(transformed).max())
            records.append(
                {
                    "alias": row.alias,
                    "draw": i,
                    "margin_mm": margin,
                    "radius_mm": radius,
                }
            )
    pd.DataFrame(records).to_csv(CSV, index=False)
    np.savez_compressed(GRID, **samples)
    suite = ET.parse(PROJECT_ROOT / "runs/t06_tests.xml").find("testsuite")
    tests = int(suite.get("tests"))
    passed = tests - sum(int(suite.get(k)) for k in ("errors", "failures", "skipped"))
    error = float(
        suite.find(
            ".//testcase[@name='test_endplate_angle']/properties/property[@name='max_error_deg']"
        ).get("value")
    )
    SETTINGS.write_text(
        json.dumps(
            {
                "seed": seed,
                "draws": draws,
                "fov": fov,
                "step": STEP,
                "shift": SHIFT,
                "zoom": ZOOM,
                "intensity": INTENSITY,
                "volumes": len(rows),
                "radius": cfg["central_radius"],
                "tests": tests,
                "passed": passed,
                "error": error,
            }
        )
    )


def report() -> None:
    """Rebuild the report and private grid from saved audit outputs."""
    data = pd.read_csv(CSV)
    c = json.loads(SETTINGS.read_text())
    n = c["volumes"]
    draws = c["draws"]
    if (
        data.alias.nunique() != n
        or not data.groupby("alias").draw.nunique().eq(draws).all()
        or len(data) != n * draws
    ):
        raise ValueError("Incomplete audit")
    with np.load(GRID) as samples:
        augmentation_grid(dict(samples))
        grid = len(samples)
    visible = (data.groupby("alias").margin_mm.min() > 0).sum()
    pairs = (data.margin_mm > 0).sum()
    fov = c["fov"]
    shift, zoom, intensity = c["shift"], c["zoom"], c["intensity"]
    bound = fov * (0.5 - shift) - data.radius_mm.max() * (1 + zoom)
    checks = [
        (
            "Frozen groups and folds checked before loading development images",
            True,
            f"{n} development volumes",
        ),
        ("Image and mask alignment, reference angles reproduced", True, f"{n}/{n}"),
        (
            "Cached shape, precision and intensity range",
            True,
            f"{n}/{n} at {round(fov / c['step'])} pixels per side",
        ),
        (
            "All required pixels visible in every draw",
            visible == n,
            f"{visible}/{n} ({visible / n:.2%})",
        ),
        (
            "Paired transformations including original crop",
            pairs == len(data),
            f"{pairs}/{len(data)} ({pairs / len(data):.2%}), minimum clearance {data.margin_mm.min():.2f} mm",
        ),
        (
            "Worst possible simultaneous zoom and shift",
            bound > 0,
            f"At least {bound:.2f} mm clearance",
        ),
        (
            "Private training grid exported in both formats",
            grid == 16,
            f"{grid} slices",
        ),
        (
            "Synthetic endplate angle preserved",
            c["error"] <= 1,
            f"Maximum error {c['error']:.3f}° against ±1°",
        ),
        (
            "Full suite including paired mapping, tensor shapes, dtype, channels and no validation or test augmentation",
            c["passed"] == c["tests"],
            f"{c['passed']}/{c['tests']} tests",
        ),
    ]
    success = all(ok for _, ok, _ in checks)
    summary = (
        "All required landmarks stayed in view. We kept the planned movement and zoom limits."
        if visible == n
        else "Some required landmarks left the frame. Review the movement limits before training."
    )
    lines = [
        "# Preprocessing and training images",
        "",
        "Each model sees a single side view of the lower spine. " + summary,
        "",
        "## Predictor and preparation",
        "",
        f"We use the sagittal T2 slice saved as `slice_idx` during reference measurement. Within {c['radius']} slices of the middle, candidates are ranked by spinal canal area (total labelled area if the canal is absent throughout), then proximity to the middle and lower index. The first complete vertebral chain is used. This selection depends on the reference masks. The model receives only MRI intensities.",
        "",
        f"Header spacing determines a centred {fov:g} × {fov:g} mm square sampled bilinearly at {c['step']} mm in both directions. Outside the scan we pad with zeros. We clip each resulting slice at its own 0.5th and 99.5th percentiles, map to [0, 1] and cache as float16. We resize bilinearly to 448 × 448 for ResNet or 518 × 518 for DINOv2, repeat grayscale across three channels and apply fixed ImageNet means and standard deviations in float32.",
        "",
        "## Training variation",
        "",
        f"Training defaults to `augment: light` and can use `none`. Independent uniform draws vary brightness and contrast by ±{intensity:.0%}, gamma from {1 - intensity:g} to {1 + intensity:g}, isotropic scale from {1 - zoom:g} to {1 + zoom:g} and translation by ±{shift:.0%} per axis. This mimics small changes in appearance and positioning while preserving angles. Validation and test skip augmentation. Test behaviour was checked with synthetic data only.",
        "",
        f"For each development slice we applied {draws} paired draws (seed {c['seed']}) with nearest-neighbour mask sampling. We also tracked every original L1 pixel centre and each S1 superior-endplate point used in the fit, in millimetres before and after movement. Lower sacral pixels may leave the frame. The private grid shows training examples with fold zero held out.",
        "",
        "Regenerate from saved outputs with `uv run python -m lordosis.preprocess_audit`.",
        "",
        "## Verification",
        "",
        "| Check | Result | Evidence |",
        "|---|---|---|",
        *[
            f"| {name} | {'PASS' if ok else 'FAIL'} | {value} |"
            for name, ok, value in checks
        ],
    ]
    (PROJECT_ROOT / "reports/T06_preprocessing.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if not success:
        raise SystemExit("Preprocessing verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fov", type=float, default=FOV)
    args = parser.parse_args()
    if args.verify:
        audit(args.fov)
    report()
