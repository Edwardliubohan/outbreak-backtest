"""Gradient boosted quantile regression, pooled over places and pathogens.

This follows the idea behind UMass Flusion (Ray et al. 2025). One set of trees learns "what
happens next" from every location and every disease at once, on a scale where a small state and a
large one look alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import FIPS, HORIZONS, POP
from ..scoring import QUANTILES

US = FIPS.index("US")
MIN_HISTORY = 8


@dataclass(frozen=True)
class GBQRParams:
    rounds: int = 80
    learning_rate: float = 0.06
    leaves: int = 12
    min_leaf: int = 150
    bagging: float = 0.7
    columns: float = 0.7
    max_weeks: int = 230


@dataclass(frozen=True)
class Series:
    """Backfill-corrected counts for one disease as known on the forecast date."""

    name: str
    y: pd.DataFrame
    aux: pd.DataFrame | None = None
    pop: np.ndarray = field(default_factory=lambda: POP)
    nation: int = US  # which column holds the national total


def to_scale(y: np.ndarray, pop: np.ndarray = POP) -> tuple[np.ndarray, np.ndarray]:
    """Fourth root of the rate per 100k, divided by each location's own 95th percentile."""
    z = (np.maximum(y, 0) / pop * 1e5 + 0.01) ** 0.25
    s = np.nanquantile(z, 0.95, axis=0)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    return z / s, s


def from_scale(z: np.ndarray, s: np.ndarray, pop: np.ndarray) -> np.ndarray:
    return np.maximum((np.maximum(z * s, 0)) ** 4 - 0.01, 0) * pop / 1e5


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[k:] = a[: len(a) - k]
    return out


def _rolling(a: np.ndarray, k: int, how: str) -> np.ndarray:
    return getattr(pd.DataFrame(a).rolling(k, min_periods=2), how)().to_numpy()


def features(s: Series, code: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Feature cube (time, location, feature), scaled series and the scale itself."""
    z, scale = to_scale(s.y.to_numpy(), s.pop)
    T, L = z.shape
    weeks = s.y.index
    # Weeks since the first week of August, so a winter season never wraps around.
    start = pd.to_datetime([f"{d.year - (d.month < 8)}-08-01" for d in weeks])
    season_week = np.asarray((weeks - start).days // 7, float)
    christmas = season_week - 21
    d1, d2, d4 = z - _shift(z, 1), z - _shift(z, 2), z - _shift(z, 4)

    def across(v: np.ndarray) -> np.ndarray:
        return np.repeat(v[:, None], L, 1)

    cols = [
        z, _shift(z, 1), _shift(z, 2), _shift(z, 3),
        d1, d2, d4, d1 - _shift(d1, 1),
        _rolling(z, 4, "mean"), _rolling(z, 8, "mean"), _rolling(z, 20, "max"),
        _rolling(d1, 6, "std"),
        across(z[:, s.nation]), across(d1[:, s.nation]), across(d2[:, s.nation]),
        across(pd.DataFrame(d1).mean(axis=1).to_numpy()),
        across(season_week), across(christmas),
        np.repeat(np.log(s.pop)[None], T, 0), np.repeat(scale[None], T, 0),
        np.full((T, L), float(code)),
    ]  # fmt: skip
    if s.aux is not None:
        a, _ = to_scale(s.aux.reindex(weeks).to_numpy(), s.pop)
        cols += [a, a - _shift(a, 1), a - _shift(a, 2), z - a]
    else:
        cols += [np.full((T, L), np.nan)] * 4
    return np.stack(cols, -1), z, scale


def fit_predict(
    series: dict[str, Series],
    targets: list[str],
    p: GBQRParams = GBQRParams(),
    seed: int = 0,
    threads: int = 1,
) -> dict[str, np.ndarray]:
    """Train on every series, then forecast each target from its latest week."""
    X, Y, ahead = [], [], {}
    for code, (name, s) in enumerate(sorted(series.items())):
        f, z, scale = features(s, code)
        T = len(z)
        lo = max(MIN_HISTORY, T - p.max_weeks)
        for h in range(1, HORIZONS + 1):
            x = f[lo : T - h].reshape(-1, f.shape[-1])
            dy = (z[lo + h :] - z[lo : T - h]).ravel()
            ok = np.isfinite(dy)
            X.append(np.column_stack([x[ok], np.full(ok.sum(), h)]))
            Y.append(dy[ok])
        ahead[name] = (f[-1], z[-1], scale)
    data = lgb.Dataset(np.concatenate(X), np.concatenate(Y), free_raw_data=False)
    base = dict(
        objective="quantile", learning_rate=p.learning_rate, num_leaves=p.leaves,
        min_data_in_leaf=p.min_leaf, bagging_fraction=p.bagging, bagging_freq=1,
        feature_fraction=p.columns, verbosity=-1, num_threads=threads, seed=seed,
        deterministic=True, force_row_wise=True, max_bin=127,
    )  # fmt: skip
    data.params = {"max_bin": 127, "verbosity": -1, "num_threads": threads}
    preds = {t: np.empty((len(series[t].pop), HORIZONS, len(QUANTILES))) for t in targets}
    for qi, q in enumerate(QUANTILES):
        m = lgb.train(base | {"alpha": float(q)}, data, num_boost_round=p.rounds)
        for t in targets:
            f, z, scale = ahead[t]
            for h in range(HORIZONS):
                x = np.column_stack([f, np.full(len(f), h + 1)])
                preds[t][:, h, qi] = from_scale(z + m.predict(x), scale, series[t].pop)
    return {t: np.sort(v, -1) for t, v in preds.items()}
