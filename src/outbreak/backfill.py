"""Backfill correction.

The newest weeks are always incomplete when they are first published, and they get revised for a
month or more. We measure how much past vintages grew after release and scale the newest weeks
by the typical growth. Only vintages that were already old by the forecast date are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import WEEK, Arena, Snapshot

LAGS = 4
MATURE = 5  # weeks before a reported value is treated as settled
WINDOW = 20  # how many past vintages to learn from
SHRINK = 8.0  # pull each location toward the pooled ratio with this many pseudo-observations


def log_ratios(arena: Arena, snap: Snapshot) -> np.ndarray:
    """(vintage, lag, location) log of settled over first-seen values, using only the past."""
    now, last = snap.y, snap.y.index[-1]
    out = []
    for v in reversed(arena.vintages[arena.vintages < snap.as_of]):
        old = arena.at_vintage(v).y
        end = old.index[-1]
        if end > last - MATURE * WEEK:
            continue
        r = np.full((LAGS, now.shape[1]), np.nan)
        for k in range(LAGS):
            w = end - k * WEEK
            if w in now.index and w in old.index:
                new, first = (d.loc[w].clip(lower=0).to_numpy() for d in (now, old))
                r[k] = np.log((new + 1) / (first + 1))
        out.append(r)
        if len(out) == WINDOW:
            break
    return np.array(out) if out else np.empty((0, LAGS, now.shape[1]))


def correct(arena: Arena, snap: Snapshot, minimum: int = 6) -> pd.DataFrame:
    """Snapshot values with the last few weeks scaled up to where they usually settle."""
    r = log_ratios(arena, snap)
    y = snap.y.clip(lower=0)  # agencies sometimes publish negative corrections
    if len(r) < minimum:
        return y
    for k in range(min(LAGS, len(y))):
        v = r[:, k]
        pooled = np.nanmedian(v)
        n = np.isfinite(v).sum(0)
        own = np.where(n > 0, np.nanmedian(np.where(n > 0, v, 0.0), axis=0), pooled)
        f = (n * own + SHRINK * pooled) / (n + SHRINK)
        y.iloc[-1 - k] *= np.exp(np.clip(f, -0.3, 0.5))
    return y
