"""Build weekly pandemic-era vintages from the Delphi Epidata API.

Delphi keeps every revision ("issue") of each daily value. For every Monday we rebuild the
weekly state series exactly as it looked on that Monday, then store only the cells that changed
since the previous Monday, so the file stays small enough to live in git.

Anonymous access is limited to 60 requests an hour. The script waits when the server asks it to
and caches each response, so the first run takes about an hour and later runs take seconds.
"""

from __future__ import annotations

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://api.delphi.cmu.edu/epidata/covidcast/"
SIGNALS = {
    "death": ("jhu-csse", "deaths_incidence_num"),
    "hosp": ("hhs", "confirmed_admissions_covid_1d"),
}
STATES = (
    "al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh "
    "nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy pr"
).split()
FIRST, LAST = "20200301", "20230311"


def fetch(source: str, signal: str, geo: str, raw: Path) -> pd.DataFrame:
    path = raw / f"{signal}_{geo}.csv"
    if not path.exists():
        params = dict(
            data_source=source,
            signal=signal,
            time_type="day",
            geo_type="state",
            geo_value=geo,
            time_values=f"{FIRST}-{LAST}",
            issues=f"{FIRST}-20230701",
            format="csv",
        )
        for _ in range(8):
            try:
                r = requests.get(API, params=params, timeout=300)
            except requests.RequestException as e:
                problem, wait = type(e).__name__, 15
            else:
                if r.status_code == 200 and r.text.startswith("geo_value"):
                    break
                problem, wait = f"HTTP {r.status_code}", int(r.headers.get("Retry-After", 60)) + 5
            print(signal, geo, problem, "waiting", wait, flush=True)
            time.sleep(wait)
        else:
            raise RuntimeError(f"{signal} {geo} failed with {problem}")
        path.write_text(r.text)
    d = pd.read_csv(io.StringIO(path.read_text()), usecols=["time_value", "issue", "value"])
    d["day"] = pd.to_datetime(d.time_value.astype(str))
    d["issue"] = pd.to_datetime(d.issue.astype(str))
    return d[["day", "issue", "value"]].sort_values("issue")


def weekly_vintages(d: pd.DataFrame, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows (as_of, week, value) holding only the cells that changed since the last Monday."""
    out, prev = [], pd.Series(dtype=float)
    for m in mondays:
        seen = d[d.issue <= m].drop_duplicates("day", keep="last").set_index("day").value
        # W-SAT labels a Sunday to Saturday epiweek by its Saturday. Demand all seven days.
        wk = seen.resample("W-SAT").agg(lambda v: v.sum() if v.notna().sum() == 7 else np.nan)
        wk = wk.dropna()
        old = prev.reindex(wk.index)
        changed = wk[~(wk == old)]
        out.append(pd.DataFrame({"as_of": m, "week": changed.index, "value": changed.values}))
        prev = wk
    return pd.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/pandemic_vintages.parquet"))
    a = ap.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    mondays = pd.date_range("2020-07-06", "2023-06-26", freq="W-MON")
    jobs = [(k, s, g) for k, s in SIGNALS.items() for g in STATES]

    def work(job):
        k, (source, signal), g = job
        w = weekly_vintages(fetch(source, signal, g, a.raw), mondays)
        print(k, g, len(w), flush=True)
        return w.assign(signal=k, state=g)

    # Two at a time keeps the load on a free public server light.
    with ThreadPoolExecutor(2) as ex:
        d = pd.concat(ex.map(work, jobs))
    d["signal"] = d.signal.astype("category")
    d["state"] = d.state.astype("category")
    d["value"] = d.value.astype("float32")
    d.to_parquet(a.out, index=False, compression="zstd")
    print("rows", len(d), "bytes", a.out.stat().st_size)


if __name__ == "__main__":
    main()
