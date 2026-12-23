"""Command line entry point.

outbreak run --split test                 make every forecast and score it
outbreak run --split test --arena flu     one arena only
outbreak forecast flu 2026-12-19          print a forecast for one date
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import backtest as bt
from .config import ARENAS
from .data import FIPS, HORIZONS, LOCATIONS, POP, ROOT, WEEK
from .models import renewal
from .scoring import MEDIAN, interval

GENERATION = {"flu": (3.0, 1.5), "rsv": (7.0, 3.0)}  # days, mean and sd. COVID-19 below.


def run(split: str, names: list[str], workers: int | None) -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    bt.components(split, names, workers)
    for n in names:
        models = bt.forecasts(n, split)
        d = bt.score(n, models)
        d["ref"] = d.ref.dt.strftime("%Y-%m-%d")
        d.to_parquet(out / f"scores_{split}_{n}.parquet", index=False, compression="zstd")
        national(n, split, models).to_csv(out / f"national_{split}_{n}.csv", index=False)
        models["_log"].round(4).to_csv(out / f"weights_{split}_{n}.csv", index=False)
        print(n, split, len(d), "scored rows", flush=True)


def national(name: str, split: str, models: dict) -> pd.DataFrame:
    """National forecasts only, small enough to keep in git and draw figures from."""
    us, rows = FIPS.index("US"), []
    for m in ("ensemble", *ARENAS[name].official[:1]):
        for ref, q in models[m].items():
            for h in range(HORIZONS):
                (a, b), (c, d) = interval(q[us, h], 0.5), interval(q[us, h], 0.95)
                v = [q[us, h, MEDIAN], a, b, c, d]
                rows.append([m, f"{ref:%Y-%m-%d}", h, f"{ref + h * WEEK:%Y-%m-%d}", *v])
    cols = ["model", "ref", "horizon", "week", "median", "lo50", "hi50", "lo95", "hi95"]
    return pd.DataFrame(rows, columns=cols).round(1)


def forecast(name: str, date: str) -> None:
    ref = pd.Timestamp(date)
    y = bt.corrected(name, ref)
    p = ARENAS[name].renewal
    drift = p.season * bt.seasonal_drift(y) - p.deplete * bt.season_used(y)
    q, g = renewal.forecast(y.to_numpy(), drift, POP, HORIZONS, p, seed=ref.toordinal())
    lo, hi = interval(q, 0.95)
    r = renewal.reproduction_number(g[-1], *GENERATION.get(name, (3.0, 1.5)))
    d = pd.DataFrame({"location": LOCATIONS["name"], "R": r.round(2)})
    for h in range(HORIZONS):
        week = f"{ref + h * WEEK:%m-%d}"
        d[week] = [f"{m:.0f} ({a:.0f} to {b:.0f})" for m, a, b in zip(
            q[:, h, MEDIAN], lo[:, h], hi[:, h], strict=True)]  # fmt: skip
    assert len(d) == len(FIPS)
    print(d.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["dev", "test"], default="test")
    r.add_argument("--arena", choices=list(ARENAS), action="append")
    r.add_argument("--workers", type=int)
    f = sub.add_parser("forecast")
    f.add_argument("arena", choices=list(ARENAS))
    f.add_argument("date", help="a reference Saturday, such as 2026-12-19")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.split, a.arena or list(ARENAS), a.workers)
    else:
        forecast(a.arena, a.date)


if __name__ == "__main__":
    main()
