"""The engine on today's data.

State forecasts come from the same tested models as the backtests, run on this week's CDC hub files.
CDC's public bed counts turn them into a national picture that needs no hospital to sign up.
Connected hospitals then get their own forecast and a joint plan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import backfill, backtest
from ..config import ARENAS, CONFIG
from ..data import FIPS, HORIZONS, LOCATIONS, POP, WEEK, load_arena
from ..models import gbqr, renewal
from . import demand, plan
from .connect import BadReport, Store, state_beds
from .network import Network

VIRUSES = ("flu", "covid", "rsv")
QUIET = 3  # weeks without a report before a hospital is left out of the plan
SHARING = plan.PlanParams(lend_staff=True)  # connected hospitals can agree to share nurses
STATES = [p.upper() for p in LOCATIONS.postal]


def state_admissions(trees: bool = True) -> dict[str, object]:
    """Four week forecasts of admissions by state, for each virus and for all three together."""
    ys, arenas = {}, {n: load_arena(n, live=True) for n in VIRUSES}
    for n, a in arenas.items():
        ys[n] = backfill.correct(a, a.at_vintage(a.vintages[-1]))
    last = {n: y.index[-1] for n, y in ys.items()}
    week = min(last.values())
    ys = {n: y.loc[:week] for n, y in ys.items()}
    seed = week.toordinal()
    parts = {n: [_renewal(n, y, seed)] for n, y in ys.items()}
    if trees:
        got = gbqr.fit_predict(
            {n: gbqr.Series(n, y) for n, y in ys.items()}, list(VIRUSES), CONFIG.gbqr, seed, 4
        )
        for n in VIRUSES:
            parts[n].append(got[n])
    q = {n: np.mean(p, axis=0) for n, p in parts.items()}
    # Adding quantiles assumes the three viruses surprise us together, which errs on the wide side.
    q["all"] = sum(q[n] for n in VIRUSES)
    return {"week": week, "q": q, "y": ys}


def _renewal(name: str, y: pd.DataFrame, seed: int) -> np.ndarray:
    p = ARENAS[name].renewal
    drift = p.season * backtest.seasonal_drift(y)
    if p.deplete:
        drift = drift - p.deplete * backtest.season_used(y)
    return renewal.forecast(y.to_numpy(), drift, POP, HORIZONS, p, seed=seed)[0]


def states(fc: dict, ahead: int = 2) -> dict[str, object]:
    """Beds each state is likely to need, from public data only."""
    net = state_beds()
    net = net.asof(fc["week"])
    behind = (fc["week"] - net.weeks[-1]) // WEEK
    names = list(net.sites.index)
    rows = [STATES.index(s) for s in names]
    d = demand.predict(net, fc["q"]["all"][rows], names, ahead + behind)
    return {"network": net, "demand": d}


def current(net: Network, week: pd.Timestamp | None = None) -> tuple[Network, list[str]]:
    """Bring every hospital to the same week, and set aside the ones with nothing recent."""
    end = max(net.weeks[-1], week or net.weeks[-1])
    weeks = pd.date_range(net.weeks[0], end, freq=WEEK)
    net = Network(net.sites, {k: v.reindex(weeks) for k, v in net.panel.items()})
    recent = pd.DataFrame(
        {k: net.panel[k].iloc[-QUIET - 1 :].notna().any()
         for k in ("beds", "occupied", "icu_beds", "icu_occupied")}
    ).all(axis=1)  # fmt: skip
    silent = list(net.sites["name"].fillna(net.sites.index.to_series())[~recent])
    if not recent.any():
        raise BadReport(f"no hospital has reported in the {QUIET} weeks before {end:%Y-%m-%d}")
    return net.where(recent), silent


def hospitals(
    store: Store, fc: dict | None = None, beds: Network | None = None, ahead: int = 2,
    p: plan.PlanParams = SHARING,
) -> dict[str, object]:  # fmt: skip
    """A joint plan for every connected hospital.

    A handful of hospitals is too few to learn length of stay from, so the epidemic part borrows it
    from the whole country. Each hospital keeps its own share of its state's patients.

    A hospital that has gone quiet is left out and named in `silent`. Planning around its old
    numbers could send patients to a full building.
    """
    net, silent = current(store.network(), fc["week"] if fc else None)
    if fc is None:
        d = demand.predict(net, None, [], ahead)
    else:
        beds = beds or state_beds()
        names = [s for s in beds.sites.index if s in set(net.sites.state)]
        by_state = Network(net.sites.assign(region=net.sites.state), net.panel)
        lead = max(0, (net.weeks[-1] - fc["week"]) // WEEK)
        q = fc["q"]["all"][[STATES.index(s) for s in names]][:, lead:]
        ahead = min(ahead, q.shape[1])
        d = demand.predict(by_state, q, names, ahead, base=beds.asof(net.weeks[-1]))
    return {"network": net, "demand": d, "silent": silent, **plan.make(d, net.sites, p)}


assert len(STATES) == len(FIPS)
