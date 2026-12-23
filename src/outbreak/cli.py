"""Command line entry point.

outbreak run --split test                 make every forecast and score it
outbreak run --split test --arena flu     one arena only
outbreak forecast flu 2026-12-19          print a forecast for one date
outbreak today                            beds each state is likely to need in two weeks
outbreak serve                            map, plan and hospital intake at localhost:8000
outbreak hospitals template               header for a hospital spreadsheet
outbreak hospitals add counts.csv         load a spreadsheet or a FHIR bundle (.json)
outbreak hospitals pull https://...       read reports from a hospital's FHIR server
outbreak hospitals plan                   joint plan for every connected hospital
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from . import backtest as bt
from .config import ARENAS
from .data import FIPS, HORIZONS, LOCATIONS, ROOT, WEEK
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
    q, g = bt.renewal_with_growth(ARENAS[name], ref, y)
    lo, hi = interval(q, 0.95)
    r = renewal.reproduction_number(g[-1], *GENERATION.get(name, (3.0, 1.5)))
    d = pd.DataFrame({"location": LOCATIONS["name"], "R": r.round(2)})
    for h in range(HORIZONS):
        week = f"{ref + h * WEEK:%m-%d}"
        d[week] = [f"{m:.0f} ({a:.0f} to {b:.0f})" for m, a, b in zip(
            q[:, h, MEDIAN], lo[:, h], hi[:, h], strict=True)]  # fmt: skip
    assert len(d) == len(FIPS)
    print(d.to_string(index=False))


def today() -> None:
    from .engine import live

    print("Making this week's forecast, about a minute")
    d = live.states(live.state_admissions())["demand"]
    mid = d.icu.shape[1] // 2
    t = pd.DataFrame({
        "ICU beds": d.icu_beds, "ICU expected": d.icu[:, mid], "ICU could reach": d.icu[:, -2],
        "ward beds": d.ward_beds, "ward expected": d.ward[:, mid],
        "ward could reach": d.ward[:, -2],
    }, d.sites)  # fmt: skip
    t["ICU full"] = (100 * t["ICU expected"] / t["ICU beds"]).round().astype("Int64")
    print(f"Week ending {d.week:%Y-%m-%d}")
    print(t.sort_values("ICU full", ascending=False).round(0).to_string(float_format="%.0f"))


def hospitals(what: str, source: str | None) -> None:
    from .engine import connect, live

    if what == "template":
        print(",".join([*connect.SITE, "date", *connect.COUNTS]))
        return
    store = connect.Store()
    if what == "plan":
        made = live.hospitals(store, live.state_admissions())
        names = made["network"].sites["name"]
        moves = made["moves"].round(1)
        for c in ("sender", "receiver"):
            moves[c] = moves[c].map(names)
        print(f"Plan for the week ending {made['week']:%Y-%m-%d}")
        if made["silent"]:
            print("Left out, no recent report from", ", ".join(made["silent"]))
        print(moves.to_string(index=False) if len(moves) else "No moves needed.")
        print(made["need"].set_axis(made["need"].index.map(names)).round(1).T.to_string())
        return
    if not source:
        raise SystemExit("say which file or address to read")
    if what == "pull":
        rows = connect.pull_fhir(source, os.environ.get("FHIR_TOKEN"))
    else:
        text = Path(source).read_text()
        fhir = source.endswith(".json")
        rows = connect.from_fhir(json.loads(text)) if fhir else connect.from_csv(text)
    print("saved", store.add(rows), "reports")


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
    sub.add_parser("today")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    h = sub.add_parser("hospitals")
    h.add_argument("what", choices=["template", "add", "pull", "plan"])
    h.add_argument("source", nargs="?")
    a = ap.parse_args()
    if a.cmd == "today":
        today()
    elif a.cmd == "serve":
        try:
            from .engine.server import serve
        except ImportError as e:
            raise SystemExit('install the server parts, pip install -e ".[server]"') from e

        serve(a.host, a.port)
    elif a.cmd == "hospitals":
        try:
            hospitals(a.what, a.source)
        except ValueError as e:  # a report we could not use, already in plain words
            raise SystemExit(str(e)) from e
    elif a.cmd == "run":
        run(a.split, a.arena or list(ARENAS), a.workers)
    else:
        forecast(a.arena, a.date)


if __name__ == "__main__":
    main()
