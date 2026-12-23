"""Replay the pandemic one week at a time and check whether the forecasts and plans help.

Each week the engine sees reports up to that week only. The numbers themselves are the final
revised ones, since hospital files were not archived for every release. `revisions` measures how
much that matters, using the releases that were.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import ensemble
from ..data import CACHE, HORIZONS, ROOT, WEEK
from ..scoring import MEDIAN, covered, wis
from . import demand, plan, regional
from .network import ACUTE, Network, pandemic

SPLITS = {"dev": ("2020-11-05", "2021-06-24"), "test": ("2021-07-01", "2022-12-29")}
AHEAD = 2  # plan for the second week out. The first is half gone by the time reports are in.


@dataclass(frozen=True)
class EngineConfig:
    regional: regional.RegionalParams = field(default_factory=regional.RegionalParams)
    demand: demand.DemandParams = field(default_factory=demand.DemandParams)
    plan: plan.PlanParams = field(default_factory=plan.PlanParams)

    def tag(self) -> str:
        return hashlib.sha256(repr(self.regional).encode()).hexdigest()[:10]


@lru_cache(maxsize=1)
def network() -> Network:
    return pandemic()


@lru_cache(maxsize=2)
def table(column: str) -> tuple[pd.DataFrame, regional.Regions]:
    """Admissions and region facts. Beds barely move, so a fixed size per region leaks nothing
    a planner would not have known."""
    net = network()
    reach = EngineConfig().regional.reach
    return net.by("admissions", column), regional.describe(net, column, reach)


def origins(split: str) -> list[pd.Timestamp]:
    """Last reported week for each forecast date in the split."""
    lo, hi = SPLITS[split]
    return list(pd.date_range(lo, hi, freq="W-THU"))


def _slot(cfg: EngineConfig, column: str, t: pd.Timestamp):
    return CACHE / "engine" / cfg.tag() / f"{column}_{t:%Y%m%d}.npz"


def _forecast_job(args) -> None:
    cfg, column, t = args
    y, reg = table(column)
    parts = regional.components(y.loc[:t], reg, cfg.regional, seed=t.toordinal())
    f = _slot(cfg, column, t)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **{k: v.astype("float32") for k, v in parts.items()})


def forecasts(cfg: EngineConfig, split: str, column: str = "region", workers: int | None = None):
    """Quantiles for every model and week, keyed by model then last reported week."""
    weeks = origins(split)
    jobs = [(cfg, column, t) for t in weeks if not _slot(cfg, column, t).exists()]
    if jobs:
        with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 4) - 2)) as ex:
            for i, _ in enumerate(ex.map(_forecast_job, jobs), 1):
                if i % 20 == 0:
                    print(f"{column} {split} {i}/{len(jobs)}", flush=True)
    y, reg = table(column)
    parts: dict[str, dict] = {}
    for t in weeks:
        with np.load(_slot(cfg, column, t)) as z:
            for k in z.files:
                parts.setdefault(k, {})[t + WEEK] = z[k].astype(float)
    known = {t + WEEK: y.loc[:t, reg.names] for t in weeks}
    mix = {k: parts[k] for k in ("renewal", "gbqr")}
    best, _ = ensemble.run(list(known), known, mix)
    parts = {"ensemble": best, **parts}
    return {m: {ref - WEEK: q for ref, q in d.items()} for m, d in parts.items()}


def with_shared_states(cfg: EngineConfig, split: str, workers: int | None = None):
    """Regional forecasts plus the paper's approach, a state forecast split by recent share."""
    out = forecasts(cfg, split, "region", workers)
    top = forecasts(cfg, split, "home", workers)["ensemble"]
    y, reg = table("region")
    parents = table("home")[1].names
    parent = {r: r.split()[0] for r in reg.names}
    out["state share"] = {
        t: regional.share_down(top[t], y.loc[:t], reg, parents, parent) for t in top
    }
    return out


def score(models: dict, column: str = "region") -> pd.DataFrame:
    y, reg = table(column)
    rows = []
    for m, by in models.items():
        for t, q in by.items():
            for h in range(HORIZONS):
                week = t + (h + 1) * WEEK
                if week not in y.index:
                    continue
                v = y.loc[week, reg.names].to_numpy()
                rows.append(pd.DataFrame({
                    "model": m, "ref": t, "location": reg.names, "horizon": h, "y": v,
                    "median": q[:, h, MEDIAN], "wis": wis(q[:, h], v),
                    "log_wis": wis(np.log1p(np.maximum(q[:, h], 0)), np.log1p(v)),
                    "ae": np.abs(q[:, h, MEDIAN] - v),
                    "in50": covered(q[:, h], v, 0.5), "in95": covered(q[:, h], v, 0.95),
                }))  # fmt: skip
    d = pd.concat(rows, ignore_index=True)
    return d[d.wis.notna()]


def _plan_job(args) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    cfg, t, q, names = args
    full = network()
    seen = full.asof(t)
    d = demand.predict(seen, q, names, AHEAD, cfg.demand, seed=t.toordinal())
    now = demand.predict(seen, None, names, AHEAD, cfg.demand, seed=t.toordinal())
    if d.week not in full.weeks:
        return [], pd.DataFrame(), pd.DataFrame()
    real = {k: v.loc[d.week].to_numpy() for k, v in full.panel.items()}
    # A few hospitals report more ICU patients than patients. Their ward load is taken as zero.
    truth = {
        "ward": (
            np.maximum(real["occupied"] - real["icu_occupied"], 0),
            real["beds"] - real["icu_beds"],
        ),
        "icu": (real["icu_occupied"], real["icu_beds"]),
    }
    adult = full.sites.kind.isin(ACUTE).to_numpy()
    rows, acc = [], []
    for kind, (load, beds) in truth.items():
        fc, st = getattr(d, kind), getattr(now, kind)
        staffed = getattr(d, f"{kind}_beds")
        ok = adult & np.isfinite(load) & np.isfinite(beds) & (beds > 0) & np.isfinite(fc).all(1)
        ok &= np.isfinite(st).all(1) & np.isfinite(staffed) & (staffed > 0)
        sites = full.sites[ok]
        load, beds, fc, st, staffed = load[ok], beds[ok], fc[ok], st[ok], staffed[ok]
        exact = np.repeat(load[:, None], fc.shape[1], 1)
        none = pd.DataFrame(columns=["sender", "receiver", "amount", "miles", "how"])
        arms = {
            "no transfers": none,
            "plan without forecast": plan.solve(st, staffed, sites, cfg.plan),
            "plan on forecast": plan.solve(fc, staffed, sites, cfg.plan),
            "perfect foresight": plan.solve(exact, beds, sites, cfg.plan),
        }
        for arm, m in arms.items():
            after, room = plan.apply(load, beds, m) if len(m) else (load, beds)
            over = plan.overload(after, room, cfg.plan.safe)
            rows.append({
                "week": d.week, "bed": kind, "arm": arm, "overload": over.sum(),
                "moved": float(m.amount.sum()) if len(m) else 0.0,
                "miles": float((m.amount * m.miles).sum()) if len(m) else 0.0,
                "hospitals_over": int((over > 0.5).sum()), "hospitals": len(sites),
            })  # fmt: skip
        mid = fc.shape[1] // 2
        acc.append(pd.DataFrame({
            "week": d.week, "bed": kind, "site": sites.index, "load": load, "beds": beds,
            "forecast": fc[:, mid], "steady": st[:, mid],
            "chance_steady": (st > cfg.plan.safe * staffed[:, None]).mean(1),
            "in90": (load >= fc[:, 0]) & (load <= fc[:, -1]),
            "chance": (fc > cfg.plan.safe * staffed[:, None]).mean(1),
        }))  # fmt: skip
    region_of = full.sites.region
    gone = full.panel["icu_occupied"].loc[d.week].to_numpy()
    both = np.isfinite(d.icu[:, 0]) & np.isfinite(gone)
    mid = d.icu.shape[1] // 2
    sums = pd.DataFrame({"forecast": d.icu[:, mid], "steady": now.icu[:, mid], "real": gone})
    icu = sums[both].groupby(region_of.to_numpy()[both]).sum().reindex(names)
    first, then = demand.infected(seen, q, names, AHEAD, cfg.demand.window)
    real_sick = full.by("sick").loc[d.week, names].to_numpy()
    need = pd.concat([
        icu.assign(what="ICU patients"),
        pd.DataFrame({"forecast": then, "steady": first, "real": real_sick}, names)
        .assign(what="COVID-19 patients"),
    ]).rename_axis("region").reset_index().assign(week=d.week)  # fmt: skip
    return rows, pd.concat(acc), need


def plans(cfg: EngineConfig, models: dict, workers: int | None = None):
    """Weekly totals for each planning rule, hospital level checks, and regional need."""
    names = table("region")[1].names
    jobs = [(cfg, t, q, names) for t, q in models["ensemble"].items()]
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 4) - 2)) as ex:
        got = [g for g in ex.map(_plan_job, jobs) if g[0]]
    return pd.DataFrame([r for g in got for r in g[0]]), *(
        pd.concat([g[i] for g in got]) for i in (1, 2)
    )


def revisions() -> pd.DataFrame:
    """How far first reports were from the final file, for New England around the Omicron peak."""
    f = pd.read_parquet(ROOT / "data" / "hospitals" / "vintages_new_england.parquet")
    f = f.rename(columns={"covid": "sick"})
    f["hospital_pk"] = f.hospital_pk.astype(str)
    final = network().panel
    rows = []
    for day, g in f.groupby("published"):
        last = g.week.max()
        g = g[g.week == last].set_index("hospital_pk")
        for k in ("occupied", "icu_occupied", "sick", "admissions"):
            both = pd.DataFrame({"a": g[k], "b": final[k].loc[last].reindex(g.index)}).dropna()
            rows.append({
                "published": day, "week": last, "what": k, "first": both.a.sum(),
                "final": both.b.sum(), "error": (both.a - both.b).abs().sum() / both.b.sum(),
                "lag_days": (day - last).days,
            })  # fmt: skip
    return pd.DataFrame(rows)
