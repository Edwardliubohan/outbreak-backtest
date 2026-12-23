"""A forecast of COVID-19 admissions for every hospital referral region.

Same two models as the state backtests, a renewal model and boosted trees, averaged. What is new
is that each region also sees its neighbours, because waves travel by road before they show up in
state totals.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import backtest
from ..data import HORIZONS, WEEK
from ..models import baseline, gbqr, renewal
from ..models.renewal import RenewalParams
from .network import Network, miles

NATION = "US"


@dataclass(frozen=True)
class RegionalParams:
    renewal: RenewalParams = RenewalParams(
        phi=0.55, sigma=0.09, size=150.0, season=0.0, lead=0.6, pool=0.15
    )
    trees: gbqr.GBQRParams = field(default_factory=gbqr.GBQRParams)
    reach: float = 100.0  # miles over which a neighbour's influence falls to about a third


@dataclass(frozen=True)
class Regions:
    """Fixed facts about the regions, worked out once."""

    names: list[str]
    pop: np.ndarray
    near: np.ndarray  # row-normalised weights, zero on the diagonal


def describe(net: Network, column: str = "region", reach: float = 100.0) -> Regions:
    pop = net.population(column)
    beds = net.panel["beds"].median().fillna(0) + 1
    s = net.sites
    centre = pd.DataFrame(
        {
            k: (s[k] * beds).groupby(s[column]).sum() / beds.groupby(s[column]).sum()
            for k in ("lat", "lon")
        }
    ).loc[pop.index]
    w = np.exp(-miles(centre) / reach) * pop.to_numpy()
    np.fill_diagonal(w, 0)
    return Regions(list(pop.index), pop.to_numpy(), w / np.maximum(w.sum(1, keepdims=True), 1e-12))


def neighbours(y: pd.DataFrame, reg: Regions) -> pd.DataFrame:
    """What admissions would be if a region had the rate of the places around it."""
    rate = y.fillna(0).to_numpy() / reg.pop
    return pd.DataFrame(rate @ reg.near.T * reg.pop, y.index, y.columns)


def components(
    y: pd.DataFrame, reg: Regions, p: RegionalParams, seed: int = 0, trees: bool = True
) -> dict[str, np.ndarray]:
    """Forecast quantiles (region, horizon, quantile) from each model. `y` ends on the last
    reported week, and horizon 0 is the week after it."""
    y = y[reg.names]
    aux = neighbours(y, reg)
    drift = np.zeros((len(y) + HORIZONS, len(reg.names)))
    if p.renewal.lead:
        drift = p.renewal.lead * backtest.lead_drift(aux, y.index)
    v = y.to_numpy()
    out = {
        "renewal": renewal.forecast(v, drift, reg.pop, HORIZONS, p.renewal, seed)[0],
        "flat": baseline.forecast(v, HORIZONS, seed=seed),
    }
    if trees:
        nation = len(reg.names)
        both = y.assign(**{NATION: y.sum(axis=1)})
        near = aux.assign(**{NATION: both[NATION]})
        pop = np.append(reg.pop, reg.pop.sum())
        s = gbqr.Series("covid", both, near, pop, nation)
        out["gbqr"] = gbqr.fit_predict({"covid": s}, ["covid"], p.trees, seed)["covid"][:nation]
    return out


def share_down(
    top: np.ndarray, y: pd.DataFrame, reg: Regions, parents: list[str], parent: dict[str, str]
) -> np.ndarray:
    """What the paper did. Forecast the state, then give each region its recent share of it."""
    recent = y[reg.names].iloc[-4:].sum()
    of = pd.Series(parent)[reg.names]
    share = (recent / recent.groupby(of).transform("sum").clip(lower=1)).to_numpy()
    rows = [parents.index(s) for s in of]
    return top[rows] * share[:, None, None]


def next_week(y: pd.DataFrame) -> pd.Timestamp:
    return y.index[-1] + WEEK
