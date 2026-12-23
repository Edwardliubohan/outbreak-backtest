"""Online ensemble. Weights and interval widths are learned only from forecasts already resolved.

Steps for each reference date
1. Score each component on past forecasts whose outcomes were visible in today's vintage.
2. Turn those scores into weights and average the quantiles.
3. Stretch or shrink the intervals around the median so past coverage would have been right
   (an adaptive conformal update in the spirit of Gibbs and Candes 2021).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import HORIZONS, WEEK
from .scoring import MEDIAN, QUANTILES, covered, wis

LEVELS = (0.5, 0.8, 0.95)


@dataclass(frozen=True)
class EnsembleParams:
    memory: float = 0.85  # weekly decay on past scores
    sharpness: float = 0.0  # 0 gives equal weights, larger chases the recent winner
    prior: float = 4.0  # weeks of pretend evidence for equal weights
    eta: float = 0.06  # conformal step size, 0 turns calibration off


def stretch(q: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Scale spread about the median on a square root scale. `c` broadcasts over horizons."""
    r = np.sqrt(np.maximum(q, 0))
    mid = r[..., MEDIAN : MEDIAN + 1]
    return np.sort(np.maximum(mid + c * (r - mid), 0) ** 2, -1)


def run(
    refs: list[pd.Timestamp],
    known: dict[pd.Timestamp, pd.DataFrame],
    parts: dict[str, dict[pd.Timestamp, np.ndarray]],
    p: EnsembleParams = EnsembleParams(),
) -> tuple[dict[pd.Timestamp, np.ndarray], pd.DataFrame]:
    names = list(parts)
    tails = np.minimum(QUANTILES, 1 - QUANTILES)
    # One width factor per horizon and per nominal level, spread over the quantiles.
    knots = np.array([(1 - lv) / 2 for lv in LEVELS])
    c = np.ones((HORIZONS, len(LEVELS)))
    out: dict[pd.Timestamp, np.ndarray] = {}
    log, learned = [], set()

    def widths() -> np.ndarray:
        # np.interp needs increasing x, and tail probability falls as the level rises.
        w = np.stack([np.interp(tails, knots[::-1], c[h][::-1]) for h in range(HORIZONS)])
        return w[None]

    for ref in refs:
        now = known[ref]  # backfill-corrected values as of this date
        loss = np.zeros((len(names), HORIZONS))
        for past in out:
            for h in range(HORIZONS):
                week = past + h * WEEK
                if week not in now.index:
                    continue
                y = now.loc[week].to_numpy()
                ok = np.isfinite(y)
                decay = p.memory ** ((ref - past).days / 7)
                scores = [wis(parts[m][past][ok, h], y[ok]) for m in names]
                pooled = np.nanmean(scores)
                if pooled > 0:
                    loss[:, h] += decay * np.array([np.nanmean(s) for s in scores]) / pooled
                if (past, h) not in learned:
                    learned.add((past, h))
                    for j, lv in enumerate(LEVELS):
                        hit = np.mean(covered(out[past][ok, h], y[ok], lv))
                        c[h, j] = np.clip(c[h, j] * np.exp(p.eta * (lv - hit) / (1 - lv) ** 0.5),
                                          0.5, 3.0)  # fmt: skip
        weight = np.exp(-p.sharpness * loss / p.prior)
        weight /= weight.sum(0)
        q = sum(weight[i][None, :, None] * parts[m][ref] for i, m in enumerate(names))
        out[ref] = stretch(q, widths())
        for h in range(HORIZONS):
            log.append({"ref": ref, "horizon": h, "width_95": c[h, -1],
                        **{f"w_{m}": weight[i, h] for i, m in enumerate(names)}})  # fmt: skip
    return out, pd.DataFrame(log)
