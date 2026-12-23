"""Proper scoring for quantile forecasts."""

from __future__ import annotations

import numpy as np

QUANTILES = np.array([0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99])
MEDIAN = 11


def wis(q: np.ndarray, y: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    """Weighted interval score. Lower is better.

    `q` has shape (..., Q) and `y` has shape (...). With symmetric levels, WIS equals twice the
    mean pinball loss, which is the form the CDC hubs report (Bracher et al. 2021).
    """
    err = np.asarray(y)[..., None] - q
    return 2 * np.where(err >= 0, levels * err, (levels - 1) * err).mean(-1)


def interval(q: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper ends of the central prediction interval, for example level=0.95."""
    lo = int(np.argmin(np.abs(QUANTILES - (1 - level) / 2)))
    if not np.isclose(QUANTILES[lo], (1 - level) / 2):
        raise ValueError(f"no quantiles for a {level:.0%} interval")
    return q[..., lo], q[..., len(QUANTILES) - 1 - lo]


def covered(q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    lo, hi = interval(q, level)
    return (y >= lo) & (y <= hi)
