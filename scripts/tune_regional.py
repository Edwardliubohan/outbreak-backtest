"""Random search for the regional renewal model, on development weeks only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from outbreak.data import HORIZONS, WEEK
from outbreak.engine import regional, replay
from outbreak.scoring import wis


def evaluate(job) -> tuple[float, float]:
    """Raw and log WIS relative to the flat baseline."""
    params, weeks = job
    y, reg = replay.table("region")
    p = regional.RegionalParams(renewal=params)
    tot = np.zeros((2, 2))
    for t in weeks:
        got = regional.components(y.loc[:t], reg, p, seed=t.toordinal(), trees=False)
        for i, m in enumerate(("renewal", "flat")):
            for h in range(HORIZONS):
                v = y.loc[t + (h + 1) * WEEK, reg.names].to_numpy()
                tot[i, 0] += np.nansum(wis(got[m][:, h], v))
                tot[i, 1] += np.nansum(wis(np.log1p(got[m][:, h]), np.log1p(v)))
    return tuple(tot[0] / tot[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    weeks = replay.origins("dev")[:: a.every]
    base = replace(regional.RegionalParams().renewal, particles=600)
    rng = np.random.default_rng(1)
    trials = [base, replace(base, lead=0.0)]
    for _ in range(a.draws):
        trials.append(replace(
            base,
            phi=round(float(rng.uniform(0.4, 0.95)), 2),
            sigma=round(float(np.exp(rng.uniform(np.log(0.03), np.log(0.2)))), 3),
            size=round(float(np.exp(rng.uniform(np.log(20), np.log(600)))), 0),
            lead=round(float(rng.uniform(0, 1.5)), 2) * int(rng.random() < 0.8),
            pool=round(float(rng.uniform(0, 0.3)), 2),
        ))  # fmt: skip
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(evaluate, [(t, weeks) for t in trials]))
    for r, t in sorted(zip(res, trials, strict=True), key=lambda x: sum(x[0]))[:12]:
        print(f"{r[0]:.3f} {r[1]:.3f} phi={t.phi} sigma={t.sigma} size={t.size} "
              f"lead={t.lead} pool={t.pool}")  # fmt: skip
    print("default", res[0])


if __name__ == "__main__":
    main()
