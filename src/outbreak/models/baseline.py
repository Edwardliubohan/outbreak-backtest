"""The flat baseline every model has to beat. Same idea as the CDC hub baselines."""

from __future__ import annotations

import numpy as np

from ..scoring import QUANTILES


def forecast(y: np.ndarray, horizons: int = 4, samples: int = 4000, seed: int = 0) -> np.ndarray:
    """Median stays at the last value. Spread comes from past weekly changes, made symmetric."""
    rng = np.random.default_rng(seed)
    out = np.empty((y.shape[1], horizons, len(QUANTILES)))
    for j in range(y.shape[1]):
        v = y[:, j]
        d = np.diff(v)
        d = d[np.isfinite(d)]
        d = np.concatenate([d, -d]) if len(d) else np.zeros(1)
        last = v[np.isfinite(v)][-1] if np.isfinite(v).any() else 0.0
        path = np.zeros(samples)
        for h in range(horizons):
            path = path + rng.choice(d, samples)
            q = np.quantile(path, QUANTILES)
            out[j, h] = np.maximum(last + q - np.quantile(path, 0.5), 0)
    return out
