"""Compare a few boosting settings on development dates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from outbreak import backtest as bt
from outbreak.config import ARENAS
from outbreak.data import FIPS, HORIZONS, HUBS, WEEK
from outbreak.models import gbqr
from outbreak.scoring import wis

US = FIPS.index("US")
VARIANTS = {
    "current": gbqr.GBQRParams(),
    "deeper": gbqr.GBQRParams(rounds=200, learning_rate=0.05, leaves=40),
    "bushier": gbqr.GBQRParams(rounds=120, leaves=24, min_leaf=60),
    "slower": gbqr.GBQRParams(rounds=250, learning_rate=0.03, bagging=0.5, columns=0.5),
}


def job(args) -> dict:
    variant, ref, scored = args
    names = [n for n in HUBS if bt.arena(n).snapshot(ref) is not None]
    ys = {n: bt.corrected(n, ref) for n in names}
    pred = gbqr.fit_predict(
        {n: gbqr.Series(n, y) for n, y in ys.items()}, names, VARIANTS[variant], ref.toordinal()
    )
    out = {}
    for n in scored:
        truth, t = bt.arena(n).truth, np.zeros(2)
        for h in range(HORIZONS):
            v = np.delete(truth.loc[ref + h * WEEK].to_numpy(), US)
            q = np.delete(pred[n][:, h], US, axis=0)
            t += np.nansum(wis(q, v)), np.nansum(wis(np.log1p(q), np.log1p(v)))
        out[n] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    dates: dict = {}
    for n in HUBS:
        for d in bt.reference_dates(ARENAS[n], "dev")[:: a.every]:
            dates.setdefault(d, []).append(n)
    base = {}
    with ProcessPoolExecutor(8) as ex:
        for v in VARIANTS:
            res = list(ex.map(job, [(v, d, ns) for d, ns in sorted(dates.items())]))
            for n in HUBS:
                t = sum(r[n] for r in res if n in r)
                base.setdefault(n, t)
                print(
                    f"{v:9s} {n:6s} wis {t[0] / base[n][0]:.3f} log {t[1] / base[n][1]:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
