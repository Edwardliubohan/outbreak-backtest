"""Semi-mechanistic renewal model, fitted with a particle filter.

The renewal equation says new infections equal R(t) times past infections weighted by the
generation interval. With weekly data and a generation interval of about three days, almost all
of that weighting falls inside one week, so what the data identify is the weekly growth rate g.
We therefore filter g directly and convert it to R afterwards (Wallinga and Lipsitch 2007).

    g[t+1] = phi * g[t] + (1 - phi) * drift[t+1] + sigma * noise      (Student t, 5 df)
    log m[t+1] = log m[t] + g[t+1]
    y[t] ~ NegativeBinomial(mean = m[t], size = k)

`drift` carries what we know about where growth should head. For seasonal pathogens it is the
typical growth at that time of year, learned only from past seasons, minus a depletion term that
grows with how much of a usual season has already happened.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from ..scoring import QUANTILES


@dataclass(frozen=True)
class RenewalParams:
    phi: float = 0.75
    sigma: float = 0.16
    size: float = 40.0
    season: float = 0.6  # weight on the seasonal drift, 0 turns it off
    lead: float = 0.0  # weight on growth in the leading signal
    deplete: float = 0.0  # pull on growth as a season uses up its usual share of infections
    pool: float = 0.15  # how fast noise shrinks as population grows
    particles: int = 1500
    history: int = 26


def reproduction_number(g: np.ndarray, gi_mean: float, gi_sd: float) -> np.ndarray:
    """R from weekly log growth, for a gamma generation interval given in days."""
    r = np.asarray(g) / 7
    theta = gi_sd**2 / gi_mean
    shape = gi_mean / theta
    return np.maximum(1 + r * theta, 1e-9) ** shape


def _nb_loglik(y: np.ndarray, m: np.ndarray, k: np.ndarray) -> np.ndarray:
    return (
        gammaln(y + k)
        - gammaln(k)
        - gammaln(y + 1)
        + k * np.log(k / (k + m))
        + y * np.log(m / (k + m))
    )


def _resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling, one row per location."""
    n = w.shape[1]
    u = (rng.random((w.shape[0], 1)) + np.arange(n)) / n
    c = np.cumsum(w, 1)
    c[:, -1] = 1.0
    # Offset each row so a single sorted search handles every location at once.
    rows = np.arange(w.shape[0])[:, None]
    idx = np.searchsorted((c + rows).ravel(), (u + rows).ravel()).reshape(w.shape)
    return np.minimum(idx - rows * n, n - 1)


def forecast(
    y: np.ndarray,
    drift: np.ndarray,
    pop: np.ndarray,
    horizons: int = 4,
    p: RenewalParams = RenewalParams(),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter and project.

    `y` is (time, location) with NaN for missing weeks. `drift` is (time + horizons, location).
    Returns forecast quantiles (location, horizon, quantile) and filtered weekly growth
    (time, location).
    """
    # Big places average over many local outbreaks, so both kinds of noise are smaller there.
    rel = (np.asarray(pop, float) / 5e6)[:, None] ** -p.pool
    sigma, size = p.sigma * rel, p.size / rel**2
    rng = np.random.default_rng(seed)
    y, drift = y[-p.history :], drift[-(p.history + horizons) :]
    T, L = y.shape
    n = p.particles
    seen = np.isfinite(y[:3])
    first = np.where(seen, y[:3], 0).sum(0) / np.maximum(seen.sum(0), 1)
    logm = np.log(first + 0.5)[:, None] + 0.3 * rng.standard_normal((L, n))
    g = 0.3 * rng.standard_normal((L, n))
    growth = np.zeros((T, L))

    def step(logm, g, d):
        noise = rng.standard_t(5, (L, n)) * np.sqrt(3 / 5)
        g = p.phi * g + (1 - p.phi) * d[:, None] + sigma * noise
        g = np.clip(g, -2.5, 2.5)
        return np.clip(logm + g, -4, 14), g

    for t in range(T):
        if t:
            logm, g = step(logm, g, drift[t])
        seen = ~np.isnan(y[t])
        ll = np.zeros((L, n))
        ll[seen] = _nb_loglik(np.round(y[t, seen])[:, None], np.exp(logm[seen]), size[seen])
        w = np.exp(ll - ll.max(1, keepdims=True))
        idx = _resample(w / w.sum(1, keepdims=True), rng)
        logm = np.take_along_axis(logm, idx, 1)
        g = np.take_along_axis(g, idx, 1)
        growth[t] = g.mean(1)

    out = np.empty((L, horizons, len(QUANTILES)))
    for h in range(horizons):
        logm, g = step(logm, g, drift[T + h])
        lam = np.exp(logm) * rng.gamma(size, 1 / size, (L, n))
        out[:, h] = np.quantile(rng.poisson(lam), QUANTILES, axis=1).T
    return out, growth
