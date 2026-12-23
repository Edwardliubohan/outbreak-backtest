"""Random search for the renewal model, on development dates only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from outbreak import backtest as bt
from outbreak.config import ARENAS
from outbreak.data import FIPS, HORIZONS, WEEK
from outbreak.models import baseline
from outbreak.scoring import wis

US = FIPS.index("US")


def evaluate(job) -> tuple[float, float]:
    """Mean of raw and log WIS, each relative to the flat baseline on the same dates."""
    name, params, refs = job
    cfg = replace(ARENAS[name], renewal=params)
    truth = bt.arena(name).truth
    tot = np.zeros((2, 2))
    for ref in refs:
        y = bt.corrected(name, ref)
        for i, q in enumerate((bt.run_renewal(cfg, ref, y), baseline.forecast(y.to_numpy()))):
            for h in range(HORIZONS):
                v = truth.loc[ref + h * WEEK].to_numpy().copy()
                v[US] = np.nan  # the national total would drown out the states
                tot[i, 0] += np.nansum(wis(q[:, h], v))
                tot[i, 1] += np.nansum(wis(np.log1p(q[:, h]), np.log1p(v)))
    return tuple(tot[0] / tot[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arena")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    cfg = ARENAS[a.arena]
    refs = bt.reference_dates(cfg, "dev")[:: a.every]
    rng = np.random.default_rng(1)
    trials = [cfg.renewal]
    for _ in range(a.draws):
        trials.append(replace(
            cfg.renewal, particles=800,
            phi=round(float(rng.uniform(0.4, 0.95)), 2),
            sigma=round(float(np.exp(rng.uniform(np.log(0.05), np.log(0.3)))), 3),
            size=round(float(np.exp(rng.uniform(np.log(10), np.log(150)))), 0),
            deplete=round(float(rng.uniform(0, 1.2)), 2) * int(rng.random() < 0.7),
            season=round(float(rng.uniform(0, 1.2)), 2) if cfg.renewal.season else 0.0,
            lead=round(float(rng.uniform(0, 1.5)), 2) if cfg.renewal.lead else 0.0,
            pool=round(float(rng.uniform(0, 0.35)), 2),
        ))  # fmt: skip
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(evaluate, [(a.arena, t, refs) for t in trials]))
    for r, t in sorted(zip(res, trials, strict=True), key=lambda x: sum(x[0]))[:8]:
        print(f"{r[0]:.3f} {r[1]:.3f} {t}")
    print("default", res[0])


if __name__ == "__main__":
    main()
