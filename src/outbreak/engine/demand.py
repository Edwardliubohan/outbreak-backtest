"""From admissions to beds.

The paper's IHOV model asks for I*h + O*(1 - V) - T beds, the infected times a hospital rate, plus
patients already there, minus beds. It has no length of stay, so everyone infected needs a bed on
the same day. Here patients arrive and leave:

    patients[t] = stay * patients[t-1] + arrive * admissions[t]

`stay` and `arrive` are refitted every week on the last few months, since stays got shorter with
Omicron. The change in infected patients then moves the hospital's total load, but by less than one
for one, because other care gets postponed. That rate is learned from recent weeks too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..scoring import MEDIAN, QUANTILES
from .network import Network

LEVELS = np.arange(0.05, 0.96, 0.05).round(2)  # equally likely scenarios for the planner


@dataclass(frozen=True)
class DemandParams:
    window: int = 16  # weeks used to fit length of stay
    noise: int = 26  # weeks of history used for hospital level noise
    chance: float = 0.15  # day to day luck, as a share of the patient count
    draws: int = 400


@dataclass(frozen=True)
class Demand:
    """Patients expected at each hospital in the target week, as (hospital, level) quantiles."""

    week: pd.Timestamp
    sites: pd.Index
    ward: np.ndarray
    icu: np.ndarray
    ward_beds: np.ndarray
    icu_beds: np.ndarray


def flow(patients: pd.DataFrame, admissions: pd.DataFrame, window: int) -> tuple[float, float]:
    """Weekly staying rate and beds used per admission, pooled over regions."""
    now, before = patients.iloc[1:].iloc[-window:], patients.shift(1).iloc[1:].iloc[-window:]
    a = admissions.reindex(now.index).to_numpy().ravel()
    x = np.column_stack([before.to_numpy().ravel(), a])
    y = now.to_numpy().ravel()
    ok = np.isfinite(x).all(1) & np.isfinite(y)
    w = 1 / np.sqrt(y[ok] + 5)
    stay, arrive = np.linalg.lstsq(x[ok] * w[:, None], y[ok] * w, rcond=None)[0]
    return float(np.clip(stay, 0, 0.95)), float(np.clip(arrive, 0, 2))


def portion(sick: pd.DataFrame, region_of: pd.Series, weeks: int = 4) -> pd.DataFrame:
    """Each hospital's recent share of its region's infected patients."""
    s = sick.fillna(0).rolling(weeks, min_periods=1).mean()
    total = s.T.groupby(region_of).transform("sum").T
    return s / total.clip(lower=0.5)


def crowding(
    used: pd.DataFrame, sick: pd.DataFrame, region_of: pd.Series, ahead: int, window: int
) -> np.ndarray:
    """How a hospital's total load has been moving, pooled over hospitals. Returns two numbers.

    The first is how many beds one more infected patient really adds. It is well below one, since
    hospitals postpone other care when a wave arrives. It is measured against the hospital's share
    of the change in its region, which is all a forecast can know. The second is how fast an
    unusual week drifts back to the two month average.
    """
    used, sick = used.iloc[-window - ahead - 8 :], sick.iloc[-window - ahead - 8 :]
    change = (sick.shift(-ahead) - sick).fillna(0).T.groupby(region_of).transform("sum").T
    wave = portion(sick, region_of) * change
    calm = used.rolling(8, min_periods=4).mean()
    y = (used.shift(-ahead) - used).iloc[-window - ahead : -ahead].to_numpy().ravel()
    x = np.column_stack(
        [v.iloc[-window - ahead : -ahead].to_numpy().ravel() for v in (wave, calm - used)]
    )
    w = 1 / np.sqrt(used.iloc[-window - ahead : -ahead].to_numpy().ravel() + 5)
    ok = np.isfinite(x).all(1) & np.isfinite(y) & np.isfinite(w)
    if ok.sum() < 200:
        return np.array([0.5, 0.3])
    return np.clip(np.linalg.lstsq(x[ok] * w[ok, None], y[ok] * w[ok], rcond=None)[0], 0, 1)


def infected(net: Network, region_q: np.ndarray, regions: list[str], ahead: int, window: int = 16):
    """Infected patients in hospital per region, now and `ahead` weeks out, as medians."""
    sick, new = net.by("sick")[regions], net.by("admissions")[regions]
    stay, arrive = flow(sick, new, window)
    now = then = sick.iloc[-1].fillna(0).to_numpy()
    for h in range(ahead):
        then = stay * then + arrive * region_q[:, h, MEDIAN]
    return now, then


def predict(
    net: Network,
    region_q: np.ndarray | None,
    regions: list[str],
    ahead: int = 2,
    p: DemandParams = DemandParams(),
    seed: int = 0,
    base: Network | None = None,
) -> Demand:
    """Demand `ahead` weeks after the last report. `region_q` is (region, horizon, quantile).

    With `region_q` set to None the epidemic is ignored and only ordinary week to week change is
    left. That is the planner's control group.

    `base` is a complete picture of the regions, for when `net` holds only some of their hospitals.
    Length of stay and regional totals then come from it.
    """
    whole = base or net
    rng = np.random.default_rng(seed)
    v = {k: d.ffill(limit=3) for k, d in net.panel.items()}
    region_of = net.sites.region
    out = {}
    if region_q is not None:
        which = pd.Index(regions).get_indexer(region_of)
        # One uniform draw per region keeps its hospitals moving together.
        u = rng.random((len(regions), p.draws))
        arrivals = np.stack([[np.interp(u[r], QUANTILES, region_q[r, h]) for h in range(ahead)]
                          for r in range(len(regions))])  # fmt: skip

    for name, sick, used in (("all", "sick", "occupied"), ("icu", "sick_icu", "icu_occupied")):
        now = v[used].iloc[-1].to_numpy()
        adds, settle = crowding(v[used], v[sick], region_of, ahead, p.window)
        load = now + settle * (v[used].iloc[-8:].mean().to_numpy() - now)
        load = np.repeat(load[:, None], p.draws, 1)
        if region_q is not None:
            stay, arrive = flow(whole.by(sick), whole.by("admissions"), p.window)
            before = whole.by(sick)[regions].iloc[-1].fillna(0).to_numpy()[:, None]
            patients = np.repeat(before, p.draws, 1)
            for h in range(ahead):
                patients = stay * patients + arrive * arrivals[:, h]
            if base is None:
                share = portion(v[sick].iloc[-4:], region_of).iloc[-1].to_numpy()[:, None]
            else:
                own = v[sick].iloc[-4:].fillna(0).mean().to_numpy()
                total = whole.by(sick)[regions].iloc[-4:].mean().to_numpy()[which]
                share = np.clip(own / np.maximum(total, 0.5), 0, 1)[:, None]
            load = load + adds * share * (patients - before)[which]
        change = (v[used] - v[used].shift(ahead)).iloc[-p.noise :]
        spread = (0.7413 * (change.quantile(0.75) - change.quantile(0.25))).fillna(0).to_numpy()
        # Small hospitals often show no change for months, then two beds fill at once. Counting
        # noise keeps their ranges from collapsing to a point.
        spread = np.sqrt(spread**2 + p.chance * np.nan_to_num(now))
        out[name] = np.maximum(load + spread[:, None] * rng.standard_normal(load.shape), 0)
    beds, icu_beds = (v[k].iloc[-1].to_numpy() for k in ("beds", "icu_beds"))
    return Demand(
        net.weeks[-1] + ahead * pd.Timedelta(days=7),
        net.sites.index,
        np.quantile(np.maximum(out["all"] - out["icu"], 0), LEVELS, axis=1).T,
        np.quantile(out["icu"], LEVELS, axis=1).T,
        np.maximum(beds - icu_beds, 0),
        icu_beds,
    )


def ihov(infected: float, hospital_rate: float, occupied: float, vacate: float, beds: float):
    """The shortage formula the paper describes for equation 18. Positive means beds are missing."""
    return infected * hospital_rate + occupied * (1 - vacate) - beds
