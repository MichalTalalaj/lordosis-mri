"""Regression summaries in degrees and patient-cluster percentile intervals."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

SEED = 42
RESAMPLES = 2000
CONFIDENCE = 0.95
NAMES = ("mae", "rmse", "bias", "sd", "loa_low", "loa_high", "pearson_r")


def _angles(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    values = tuple(np.asarray(x, dtype=float) for x in arrays)
    if (
        values[0].ndim != 1
        or len(values[0]) < 2
        or any(x.shape != values[0].shape or not np.isfinite(x).all() for x in values)
    ):
        raise ValueError("Expected matched finite angle vectors of length at least two")
    return values


def _scores(ref: np.ndarray, pred: np.ndarray) -> tuple[float, ...]:
    diff = pred - ref
    bias, sd = diff.mean(), diff.std(ddof=1) if len(diff) > 1 else np.nan
    r = np.nan
    if np.ptp(ref) and np.ptp(pred):
        x, y = ref - ref.mean(), pred - pred.mean()
        r = np.clip((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)
    return (
        abs(diff).mean(),
        np.sqrt(np.mean(diff**2)),
        bias,
        sd,
        bias - 1.96 * sd,
        bias + 1.96 * sd,
        r,
    )


def metrics(ref: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Return point estimates with sample SD and signed prediction errors."""
    return dict(zip(NAMES, _scores(*_angles(ref, pred)), strict=True))


def _draws(
    groups: np.ndarray, n: int, resamples: int, seed: int
) -> Iterator[np.ndarray]:
    groups = np.asarray(groups)
    if groups.shape != (n,) or pd.isna(groups).any() or resamples < 1:
        raise ValueError("Invalid group vector or draw count")
    ids, labels = pd.factorize(groups, sort=True)
    if len(labels) < 2:
        raise ValueError("Need at least two independent groups")
    blocks = [np.flatnonzero(ids == i) for i in range(len(labels))]
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield np.concatenate(
            [blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]
        )


def _interval(value: float, draws: np.ndarray) -> dict:
    valid = draws[np.isfinite(draws)]
    tail = (1 - CONFIDENCE) / 2
    defined = np.isfinite(value)
    return {
        "value": float(value) if defined else None,
        "ci": np.quantile(valid, [tail, 1 - tail]).tolist()
        if defined and len(valid)
        else None,
        "valid_draws": len(valid),
    }


def bootstrap(
    ref: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Resample whole groups, retaining all observations and duplicate draws."""
    ref, pred = _angles(ref, pred)
    draws = np.array(
        [_scores(ref[i], pred[i]) for i in _draws(groups, len(ref), resamples, seed)]
    )
    return {
        name: _interval(value, draws[:, j])
        for j, (name, value) in enumerate(metrics(ref, pred).items())
    }


def paired_mae(
    ref: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Estimate MAE(A) minus MAE(B) on the same ordered observations."""
    ref, a, b = _angles(ref, a, b)
    delta = abs(a - ref) - abs(b - ref)
    return _interval(
        delta.mean(),
        np.array([delta[i].mean() for i in _draws(groups, len(ref), resamples, seed)]),
    )
