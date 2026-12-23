"""Versioned surveillance data and official hub forecasts.

The rule this module enforces is that a forecast made for reference date t can only see numbers
that were public before t. Everything a model receives comes from `Arena.snapshot`.
"""

from __future__ import annotations

import gzip
import http.client
import io
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .scoring import QUANTILES

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("OUTBREAK_CACHE", ROOT / "data" / "cache"))
WEEK = pd.Timedelta(days=7)
HORIZONS = 4

# Pinned commits, so a rerun next year scores the same numbers.
FLU = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/b081bd4d2fa6baaf726fd6a80a10bba45578d1a4"
COVID = "https://raw.githubusercontent.com/CDCgov/covid19-forecast-hub/61dc7dc7440fa6dd4e3cdf04420cdd975f55e035"
RSV = "https://raw.githubusercontent.com/CDCgov/rsv-forecast-hub/c42cf33d479b55b3987f14f15cf3592dee355dd1"
OLD = "https://raw.githubusercontent.com/reichlab/covid19-forecast-hub/3a6997b6abdcfabe321dd059ebe32334095d49b5"

HUBS = {
    "flu": (FLU, "wk inc flu hosp", "FluSight-ensemble", "FluSight-baseline"),
    "covid": (COVID, "wk inc covid hosp", "CovidHub-ensemble", "CovidHub-baseline"),
    "rsv": (RSV, "wk inc rsv hosp", "RSVHub-ensemble", "RSVHub-baseline"),
}

# FIPS, postal code, name, 2020 census population.
_LOC = """01 al Alabama 5024279|02 ak Alaska 733391|04 az Arizona 7151502|05 ar Arkansas 3011524
06 ca California 39538223|08 co Colorado 5773714|09 ct Connecticut 3605944|10 de Delaware 989948
11 dc District_of_Columbia 689545|12 fl Florida 21538187|13 ga Georgia 10711908|15 hi Hawaii 1455271
16 id Idaho 1839106|17 il Illinois 12812508|18 in Indiana 6785528|19 ia Iowa 3190369
20 ks Kansas 2937880|21 ky Kentucky 4505836|22 la Louisiana 4657757|23 me Maine 1362359
24 md Maryland 6177224|25 ma Massachusetts 7029917|26 mi Michigan 10077331|27 mn Minnesota 5706494
28 ms Mississippi 2961279|29 mo Missouri 6154913|30 mt Montana 1084225|31 ne Nebraska 1961504
32 nv Nevada 3104614|33 nh New_Hampshire 1377529|34 nj New_Jersey 9288994|35 nm New_Mexico 2117522
36 ny New_York 20201249|37 nc North_Carolina 10439388|38 nd North_Dakota 779094|39 oh Ohio 11799448
40 ok Oklahoma 3959353|41 or Oregon 4237256|42 pa Pennsylvania 13002700|44 ri Rhode_Island 1097379
45 sc South_Carolina 5118425|46 sd South_Dakota 886667|47 tn Tennessee 6910840|48 tx Texas 29145505
49 ut Utah 3271616|50 vt Vermont 643077|51 va Virginia 8631393|53 wa Washington 7705281
54 wv West_Virginia 1793716|55 wi Wisconsin 5893718|56 wy Wyoming 576851|72 pr Puerto_Rico 3285874
US us United_States 334735155"""
LOCATIONS = pd.DataFrame(
    [r.split() for r in _LOC.replace("\n", "|").split("|")],
    columns=["fips", "postal", "name", "pop"],
).astype({"pop": float})
FIPS = LOCATIONS.fips.tolist()
POP = LOCATIONS["pop"].to_numpy()
_FROM_POSTAL = dict(zip(LOCATIONS.postal, LOCATIONS.fips, strict=True))


def fetch(url: str) -> bytes | None:
    """Download once and cache. Returns None when the file does not exist upstream."""
    path = CACHE / url.split("//", 1)[1]
    missing = path.with_name(path.name + ".missing")
    if missing.exists():
        return None
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    body = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    missing.touch()
                    return None
                if attempt == 3:
                    raise
            except (OSError, http.client.HTTPException):  # dropped connections
                if attempt == 3:
                    raise
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(body)
        tmp.rename(path)
    return path.read_bytes()


@dataclass(frozen=True)
class Snapshot:
    """What was known on one day. Rows are weeks (ending Saturday), columns are FIPS codes."""

    as_of: pd.Timestamp
    y: pd.DataFrame
    aux: pd.DataFrame | None = None  # a leading signal, such as admissions when y is deaths


class Arena:
    """One disease, one target, all its vintages, and the dates we forecast."""

    def __init__(self, name: str, long: pd.DataFrame, aux: pd.DataFrame | None = None):
        self.name = name
        self._long = long.sort_values("as_of", kind="stable")
        self._aux = None if aux is None else aux.sort_values("as_of", kind="stable")
        self._cache: dict[pd.Timestamp, Snapshot] = {}

    @cached_property
    def vintages(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(np.sort(self._long.as_of.unique()))

    @staticmethod
    def _pivot(d: pd.DataFrame) -> pd.DataFrame:
        d = d.drop_duplicates(["week", "location"], keep="last")
        p = d.pivot(index="week", columns="location", values="value").reindex(columns=FIPS)
        return p.reindex(pd.date_range(p.index.min(), p.index.max(), freq="7D")).astype(float)

    def snapshot(self, ref: pd.Timestamp) -> Snapshot | None:
        """Latest vintage usable for reference Saturday `ref`, or None if it was not published.

        Hub deadlines fall on Wednesday night, or Thursday in holiday weeks, and `ref` is the
        Saturday after. So a vintage must be at least two days older than `ref`, and it must
        already contain the week that ended the Saturday before `ref`.
        """
        ref = pd.Timestamp(ref)
        ok = self.vintages[self.vintages <= ref - pd.Timedelta(days=2)]
        if not len(ok):
            return None
        s = self.at_vintage(ok[-1])
        return s if s.y.index[-1] == ref - WEEK else None

    def at_vintage(self, v: pd.Timestamp) -> Snapshot:
        if v not in self._cache:
            y = self._pivot(self._long[self._long.as_of <= v])
            aux = None
            if self._aux is not None:
                seen = self._aux[self._aux.as_of <= v]
                aux = self._pivot(seen) if len(seen) else None  # not published yet
            self._cache[v] = Snapshot(v, y, aux)
        return self._cache[v]

    @cached_property
    def truth(self) -> pd.DataFrame:
        return self._pivot(self._long)


def _hub_arena(name: str, live: bool = False) -> Arena:
    base, target, *_ = HUBS[name]
    url = f"{base}/target-data/time-series.parquet"
    if live:  # today's file instead of the pinned one, cached for the day
        head = base.rsplit("/", 1)[0]
        url = f"{head}/main/target-data/time-series.parquet?day={pd.Timestamp.now():%Y%m%d}"
    d = pd.read_parquet(io.BytesIO(fetch(url)))
    d = d[d.target == target]
    long = pd.DataFrame(
        {
            "as_of": pd.to_datetime(d.as_of),
            "week": pd.to_datetime(d.target_end_date),
            "location": d.location,
            "value": d.observation,
        }
    )
    return Arena(name, long)


def _pandemic_arena(name: str, signal: str, aux: str | None) -> Arena:
    d = pd.read_parquet(ROOT / "data" / "pandemic_vintages.parquet")
    d["location"] = d.state.astype(str).map(_FROM_POSTAL)

    def pick(sig: str) -> pd.DataFrame:
        x = d[d.signal == sig][["as_of", "week", "location", "value"]]
        # The file stores only changed cells. The national series is the sum of the states as
        # each of them stood on that Monday, so rebuild it from the running state values.
        # A week with any state missing has no national total rather than a partial one.
        nat, running, everyone = [], {}, x.location.nunique()
        for m, g in x.groupby("as_of", sort=True):
            for w, loc, v in zip(g.week, g.location, g.value, strict=True):
                running.setdefault(w, {})[loc] = v
            for w in g.week.unique():
                if len(running[w]) == everyone:
                    nat.append((m, w, "US", sum(running[w].values())))
        return pd.concat([x, pd.DataFrame(nat, columns=x.columns)])

    return Arena(name, pick(signal), pick(aux) if aux else None)


def load_arena(name: str, live: bool = False) -> Arena:
    if name in HUBS:
        return _hub_arena(name, live)
    if name == "covid-deaths":
        return _pandemic_arena(name, "death", "hosp")
    if name == "covid-admissions":
        return _pandemic_arena(name, "hosp", None)
    raise KeyError(name)


def _quantile_cube(d: pd.DataFrame) -> np.ndarray:
    """(location, horizon, quantile) array from long rows, NaN where nothing was submitted."""
    out = np.full((len(FIPS), HORIZONS, len(QUANTILES)), np.nan)
    li = d.location.map({f: i for i, f in enumerate(FIPS)})
    qi = d.q.round(3).map({round(float(v), 3): i for i, v in enumerate(QUANTILES)})
    ok = li.notna() & qi.notna() & d.h.between(0, HORIZONS - 1)
    out[li[ok].astype(int), d.h[ok].astype(int), qi[ok].astype(int)] = d.value[ok]
    return out


def _hub_urls(arena: str, model: str, ref: pd.Timestamp) -> list[str]:
    if arena in HUBS:
        stem = f"{HUBS[arena][0]}/model-output/{model}/{ref:%Y-%m-%d}-{model}"
        return [f"{stem}.csv", f"{stem}.parquet"]
    # The 2020 to 2023 hub took submissions on Mondays, five days before our `ref` Saturday.
    day = ref - pd.Timedelta(days=5)
    return [f"{OLD}/data-processed/{model}/{day:%Y-%m-%d}-{model}.csv"]


def hub_forecast(arena: str, model: str, ref: pd.Timestamp) -> np.ndarray | None:
    """Official submission for one reference date, or None if that model skipped the week."""
    slot = CACHE / "cubes" / f"{arena}_{model}_{ref:%Y%m%d}.npy"
    if slot.exists():
        return np.load(slot)
    cube = _read_hub_forecast(arena, model, ref)
    if cube is not None:
        slot.parent.mkdir(parents=True, exist_ok=True)
        np.save(slot, cube)
    return cube


def _read_hub_forecast(arena: str, model: str, ref: pd.Timestamp) -> np.ndarray | None:
    if arena in HUBS:
        target = HUBS[arena][1]
        csv, parquet = _hub_urls(arena, model, ref)
        body = fetch(csv)
        if body is None:
            body = fetch(parquet)
            if body is None:
                return None
            d = pd.read_parquet(io.BytesIO(body))
        else:
            d = pd.read_csv(io.BytesIO(body), dtype=str)
        d = d[(d.target == target) & (d.output_type == "quantile")]
        return _quantile_cube(
            pd.DataFrame(
                {
                    "location": d.location.astype(str).str.zfill(2),
                    "h": d.horizon.astype(int),
                    "q": d.output_type_id.astype(float),
                    "value": d.value.astype(float),
                }
            )
        )
    body = fetch(_hub_urls(arena, model, ref)[0])
    if body is None:
        return None
    d = pd.read_csv(io.BytesIO(body), dtype=str)
    if arena == "covid-deaths":
        d = d[d.target.str.endswith("wk ahead inc death") & (d.type == "quantile")]
        return _quantile_cube(
            pd.DataFrame(
                {
                    "location": d.location,
                    "h": d.target.str.split().str[0].astype(int) - 1,
                    "q": d["quantile"].astype(float),
                    "value": d.value.astype(float),
                }
            )
        )
    return None


def prefetch(arena: str, models: list[str], refs: list[pd.Timestamp]) -> None:
    """Download official submissions in parallel. Parsing happens later, on first use."""

    def one(job: tuple[str, pd.Timestamp]) -> None:
        for url in _hub_urls(arena, *job):
            if fetch(url) is not None:
                return

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, [(m, r) for m in models for r in refs]))
