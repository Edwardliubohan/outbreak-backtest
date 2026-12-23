"""Rolling-origin backtest.

Stage one makes component forecasts for every reference date. Each date is independent, so this
runs in parallel. Stage two walks through the dates in order to build the online ensemble.
Stage three scores everything on the identical set of tasks.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import backfill, ensemble
from .config import ARENAS, CONFIG, ArenaConfig
from .data import (
    CACHE,
    FIPS,
    HORIZONS,
    HUBS,
    POP,
    WEEK,
    Arena,
    hub_forecast,
    load_arena,
    prefetch,
)
from .models import baseline, gbqr, renewal
from .scoring import MEDIAN, covered, wis

PARTS = ("renewal", "gbqr", "flat")


@lru_cache(maxsize=8)
def arena(name: str) -> Arena:
    return load_arena(name)


def reference_dates(cfg: ArenaConfig, split: str) -> list[pd.Timestamp]:
    """Saturdays in the split with a usable vintage and, if the hub was running, its ensemble."""
    lo, hi = cfg.splits[split]
    days = [d for d in pd.date_range(lo, hi, freq="W-SAT")]
    if cfg.official:
        prefetch(cfg.name, list(cfg.official), days)
        days = [d for d in days if hub_forecast(cfg.name, cfg.official[0], d) is not None] or days
    return [d for d in days if arena(cfg.name).snapshot(d) is not None]


def seasonal_drift(y: pd.DataFrame, horizons: int = HORIZONS) -> np.ndarray:
    """Typical weekly log growth for each week of the year, using only earlier years.

    For week w we look at growth in the same week one or more years before, plus one week either
    side, pooled over locations. Returns (time + horizons, location).
    """
    v = y.to_numpy()
    g = np.full(v.shape, np.nan)
    g[1:] = np.log((v[1:] + 1) / (v[:-1] + 1))
    pooled = pd.DataFrame(g).median(axis=1).to_numpy()
    T = len(v)
    out = np.zeros(T + horizons)
    for t in range(T + horizons):
        near = [t - 52 * k + d for k in range(1, 6) for d in (-1, 0, 1)]
        past = [pooled[i] for i in near if 0 < i < T and np.isfinite(pooled[i])]
        if past:
            out[t] = np.mean(past) * len(past) / (len(past) + 3)  # shrink when evidence is thin
    return np.repeat(out[:, None], v.shape[1], 1)


def season_used(y: pd.DataFrame, horizons: int = HORIZONS, window: int = 20) -> np.ndarray:
    """Admissions over the last 20 weeks as a share of the largest earlier 20-week total.

    This stands in for susceptible depletion, which admissions alone cannot identify. The earlier
    total stops half a year before each week, so the current wave never sets its own yardstick.
    Zero where there is no past season to compare with.
    """
    v = y.ffill(limit=4).fillna(0.0)
    total = v.rolling(window, min_periods=1).sum()
    usual = total.cummax().shift(26)
    usual[usual.index < usual.index[0] + 60 * WEEK] = np.nan
    share = (total / usual.where(usual > 5)).clip(upper=2.0).fillna(0.0).to_numpy()
    return np.concatenate([share, np.repeat(share[-1:], horizons, 0)])


def lead_drift(aux: pd.DataFrame, weeks: pd.DatetimeIndex, horizons: int = HORIZONS) -> np.ndarray:
    """Growth in the leading signal one week earlier, fading out past the end of the data."""
    a = aux.reindex(weeks).clip(lower=0).to_numpy()
    g = np.zeros((len(weeks) + horizons, a.shape[1]))
    step = np.log((a[1:] + 5) / (a[:-1] + 5))
    g[2 : len(weeks) + 1] = np.where(np.isfinite(step), step, 0.0)
    for h in range(1, horizons):
        g[len(weeks) + h] = g[len(weeks) + h - 1] * 0.7
    return g


def corrected(name: str, ref: pd.Timestamp) -> pd.DataFrame:
    a = arena(name)
    return backfill.correct(a, a.snapshot(ref))


def run_renewal(cfg: ArenaConfig, ref: pd.Timestamp, y: pd.DataFrame) -> np.ndarray:
    return renewal_with_growth(cfg, ref, y)[0]


def renewal_with_growth(cfg: ArenaConfig, ref: pd.Timestamp, y: pd.DataFrame):
    """Renewal forecast plus the filtered growth rate behind it."""
    p = cfg.renewal
    drift = p.season * seasonal_drift(y)
    if p.deplete:
        drift = drift - p.deplete * season_used(y)
    aux = arena(cfg.name).snapshot(ref).aux
    if aux is not None and p.lead:
        drift = drift + p.lead * lead_drift(aux, y.index)
    return renewal.forecast(y.to_numpy(), drift, POP, HORIZONS, p, seed=ref.toordinal())


def _job(args: tuple[pd.Timestamp, tuple[str, ...]]) -> None:
    """All component forecasts for one date. Arenas in `names` share one boosted model."""
    ref, names = args
    ys = {n: corrected(n, ref) for n in names}
    done = {n: _slot(n, ref) for n in names}
    series = {n: gbqr.Series(n, y, arena(n).snapshot(ref).aux) for n, y in ys.items()}
    trees = gbqr.fit_predict(series, list(names), CONFIG.gbqr, seed=ref.toordinal())
    for n in names:
        parts = {
            "renewal": run_renewal(ARENAS[n], ref, ys[n]),
            "gbqr": trees[n],
            "flat": baseline.forecast(ys[n].to_numpy(), HORIZONS, seed=ref.toordinal()),
        }
        done[n].parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(done[n], **{k: v.astype("float32") for k, v in parts.items()})


def _slot(name: str, ref: pd.Timestamp) -> Path:
    return CACHE / "components" / CONFIG.tag(name) / f"{name}_{ref:%Y%m%d}.npz"


def components(split: str, names: list[str], workers: int | None = None) -> None:
    """Fill the component cache for one split."""
    dates: dict[pd.Timestamp, list[str]] = {}
    for n in names:
        for d in reference_dates(ARENAS[n], split):
            dates.setdefault(d, []).append(n)
    jobs = []
    for d, wanted in sorted(dates.items()):
        for group in (tuple(HUBS), ("covid-deaths",), ("covid-admissions",)):
            want = [n for n in group if n in wanted]
            if want and not all(_slot(n, d).exists() for n in want):
                # Train on every disease with a usable vintage, even ones not being scored.
                usable = tuple(n for n in group if arena(n).snapshot(d) is not None)
                jobs.append((d, usable))
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2)) as ex:
        for i, _ in enumerate(ex.map(_job, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{split} components {i}/{len(jobs)}", flush=True)


def forecasts(name: str, split: str) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    """Every model's forecasts for one arena and split, keyed by model then date."""
    cfg = ARENAS[name]
    refs = reference_dates(cfg, split)
    parts: dict[str, dict] = {m: {} for m in PARTS}
    for r in refs:
        with np.load(_slot(name, r)) as z:
            for m in PARTS:
                parts[m][r] = z[m].astype(float)
    known = {r: corrected(name, r) for r in refs}
    mix = {m: parts[m] for m in ("renewal", "gbqr")}
    ens, log = ensemble.run(refs, known, mix, CONFIG.ensemble)
    out = {"ensemble": ens, **parts}
    for m in cfg.official + cfg.rivals:
        got = {r: hub_forecast(name, m, r) for r in refs}
        out[m] = {r: q for r, q in got.items() if q is not None}
    out["_log"] = log
    return out


def score(name: str, models: dict[str, dict[pd.Timestamp, np.ndarray]]) -> pd.DataFrame:
    """One row per model, date, location and horizon."""
    truth = arena(name).truth
    rows = []
    for m, by_ref in models.items():
        if m.startswith("_"):
            continue
        for ref, q in by_ref.items():
            for h in range(HORIZONS):
                week = ref + h * WEEK
                if week not in truth.index:
                    continue
                y = truth.loc[week].to_numpy()
                lw = wis(np.log1p(np.maximum(q[:, h], 0)), np.log1p(np.maximum(y, 0)))
                rows.append(pd.DataFrame({
                    "model": m, "ref": ref, "location": FIPS, "horizon": h, "y": y,
                    "median": q[:, h, MEDIAN], "wis": wis(q[:, h], y), "log_wis": lw,
                    "ae": np.abs(q[:, h, MEDIAN] - y),
                    "in50": covered(q[:, h], y, 0.5), "in95": covered(q[:, h], y, 0.95),
                }))  # fmt: skip
    d = pd.concat(rows, ignore_index=True)
    return d[(d.y >= 0) & d.wis.notna()]  # a negative count is a correction, not an outcome


def common(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Keep only tasks every listed model answered, so averages compare like with like."""
    d = d[d.model.isin(models)]
    n = d.groupby(["ref", "location", "horizon"]).model.transform("nunique")
    return d[n == len(models)]


def table(d: pd.DataFrame, reference: str, by: list[str] | None = None) -> pd.DataFrame:
    keys = (by or []) + ["model"]
    t = d.groupby(keys, observed=True).agg(
        wis=("wis", "mean"), log_wis=("log_wis", "mean"), mae=("ae", "mean"),
        cov50=("in50", "mean"), cov95=("in95", "mean"), n=("wis", "size"),
    ).reset_index()  # fmt: skip
    ref = t[t.model == reference].set_index(by or ["model"])
    for c in ("wis", "log_wis"):
        base = ref[c].iloc[0] if not by else t.set_index(by).index.map(ref[c])
        t[f"rel_{c}"] = t[c] / base
    return t.sort_values((by or []) + ["wis"]).reset_index(drop=True)


def paired_bootstrap(
    d: pd.DataFrame, a: str, b: str, metric: str = "wis", block: int = 4, draws: int = 2000
) -> tuple[float, float, float]:
    """Ratio of mean scores a over b with a 95% interval, resampling blocks of dates.

    Neighbouring weeks share the same epidemic, so resampling single rows would make the interval
    far too narrow.
    """
    w = d[d.model.isin([a, b])]
    w = w.pivot_table(index="ref", columns="model", values=metric, aggfunc="sum").dropna()
    x, y, n = w[a].to_numpy(), w[b].to_numpy(), len(w)
    rng = np.random.default_rng(0)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, (draws, k))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    r = x[idx].sum(1) / y[idx].sum(1)
    return float(x.sum() / y.sum()), *map(float, np.quantile(r, [0.025, 0.975]))


def phase(name: str) -> pd.DataFrame:
    """Label each (week, location) as rising, falling or steady from the settled data."""
    y = arena(name).truth
    g = np.log((y.shift(-2) + 5) / (y + 5))
    lab = pd.DataFrame(
        np.select([g > 0.2, g < -0.2], ["rising", "falling"], "steady"), y.index, y.columns
    )
    return lab.where(g.notna()).stack().rename("phase").rename_axis(["week", "location"])
