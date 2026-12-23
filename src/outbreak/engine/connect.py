"""Bring hospital reports in, from FHIR, from a spreadsheet, or from CDC's public feed.

US hospitals already send bed counts to CDC every week. CDC's SAFR guide defines that report as a
FHIR MeasureReport, so a hospital that can file it can feed this engine with no new work. The same
field names appear in CDC's public state file, and one table below covers both.

Only counts are accepted. A bundle that contains a patient level resource is refused whole.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import LOCATIONS, ROOT
from .network import FIELDS, Network

VIRUSES = {"covid": "C19", "flu": "Flu", "rsv": "RSV"}
AGES = ("Ped0to4", "Ped5to17", "Adult18to49", "Adult50to64", "Adult65to74", "Adult75plus", "Unk")
COUNTS = [
    "beds", "occupied", "icu_beds", "icu_occupied",
    *[f"{v}_{k}" for v in VIRUSES for k in ("patients", "icu", "admissions")],
]  # fmt: skip
ALLOWED = {
    "Bundle", "MeasureReport", "Organization", "Location", "Device", "Measure", "Library",
    "OperationOutcome",
}  # fmt: skip
SITE = ["hospital_id", "name", "city", "state", "zip", "lat", "lon", "region"]
NHSN = "https://data.cdc.gov/resource/ua7e-t2fy.json"


class BadReport(ValueError):
    """The report cannot be used. The message says why, in words a hospital can act on."""


def from_codes(codes: dict[str, float]) -> dict[str, float]:
    """Translate CDC element names into our columns. Case does not matter."""
    c = {k.lower(): v for k, v in codes.items()}

    def add(*names: str) -> float:
        got = [c[n.lower()] for n in names if n.lower() in c]
        return float(sum(got)) if got else np.nan

    out = {
        "beds": add("numInPtBeds"),
        "occupied": add("numInPtBedsOcc"),
        "icu_beds": add("numICUBeds"),
        "icu_occupied": add("numICUBedsOcc"),
    }
    for v, code in VIRUSES.items():
        out[f"{v}_patients"] = add(f"numConf{code}HospPatsAdult", f"numConf{code}HospPatsPed")
        out[f"{v}_icu"] = add(f"numConf{code}ICUPatsAdult", f"numConf{code}ICUPatsPed")
        out[f"{v}_admissions"] = add(*[f"numConf{code}NewAdm{a}" for a in AGES])
    return out


def _codes(report: dict) -> dict[str, float]:
    """Every coded number in a MeasureReport, from its groups and from its stratifiers."""
    out: dict[str, float] = {}

    def coding(x) -> str | None:
        for concept in x if isinstance(x, list) else [x or {}]:
            for c in concept.get("coding", []):
                if c.get("code"):
                    return c["code"]
        return None

    for g in report.get("group", []):
        for pop in g.get("population", []):
            if (code := coding(g.get("code"))) and "count" in pop:
                out[code] = float(pop["count"])
        for s in g.get("stratifier", []):
            for level in s.get("stratum", []):
                try:
                    out[coding(s.get("code"))] = float(level["value"]["text"])
                except (KeyError, TypeError, ValueError):
                    continue  # yes or no answers, such as "three day supply on hand"
    out.pop(None, None)
    return out


def from_fhir(bundle: dict) -> list[dict]:
    """Read a SAFR Hospital Respiratory Data bundle, or a bare MeasureReport."""
    kind = bundle.get("resourceType")
    if kind == "MeasureReport":
        entries = [{"resource": bundle}]
    elif kind == "Bundle":
        entries = bundle.get("entry", [])
    else:
        raise BadReport(f"expected a Bundle or MeasureReport, got {kind}")
    seen = {e.get("resource", {}).get("resourceType") for e in entries}
    if seen - ALLOWED:
        raise BadReport(
            f"only counts are accepted, remove {', '.join(sorted(map(str, seen - ALLOWED)))}"
        )
    ref = {}
    for e in entries:
        r = e["resource"]
        ref[e.get("fullUrl")] = ref[f"{r['resourceType']}/{r.get('id')}"] = r
    out = []
    for r in ref.values():
        if r["resourceType"] != "MeasureReport" or any(o["_report"] is r for o in out):
            continue
        counts = from_codes(_codes(r))
        if np.isnan(counts["beds"]) or np.isnan(counts["occupied"]):
            continue  # some other measure, such as a plain bed census in LOINC codes
        place = ref.get(r.get("subject", {}).get("reference"), {})
        org = ref.get(r.get("reporter", {}).get("reference"), {})
        ids = [i["value"] for x in (org, place) for i in x.get("identifier", []) if "value" in i]
        if not ids:
            raise BadReport("the report does not name its hospital, add an Organization identifier")
        where = (place.get("address") or (org.get("address") or [{}])[0]) or {}
        day = r.get("period", {}).get("end") or r.get("date")
        if not day:
            raise BadReport("the report has no period or date")
        out.append({
            "hospital_id": str(ids[0]), "date": str(day)[:10], **counts,
            "name": org.get("name") or place.get("name"), "city": where.get("city"),
            "state": where.get("state"), "zip": where.get("postalCode"), "_report": r,
        })  # fmt: skip
    if not out:
        raise BadReport("no Hospital Respiratory Data report found in the bundle")
    return [{k: v for k, v in o.items() if k != "_report"} for o in out]


def pull_fhir(base: str, token: str | None = None, since: str | None = None, pages: int = 50):
    """Read reports from a hospital's FHIR server. Follows paging, but only on the same host, so
    a bearer token is never sent anywhere else."""
    base = base.rstrip("/")
    home = urllib.parse.urlsplit(base)
    if home.scheme != "https" and home.hostname not in ("localhost", "127.0.0.1"):
        raise BadReport("use https for a FHIR server")
    q = {"_include": ["MeasureReport:subject", "MeasureReport:reporter"], "_count": 100}
    if since:
        q["date"] = f"ge{since}"
    url, out = f"{base}/MeasureReport?{urllib.parse.urlencode(q, doseq=True)}", []
    for _ in range(pages):
        head = {"Accept": "application/fhir+json"}
        if token:
            head["Authorization"] = f"Bearer {token}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r:
            page = json.load(r)
        if page.get("entry"):
            try:
                out += from_fhir(page)
            except BadReport as e:
                if "no Hospital Respiratory" not in str(e):
                    raise
        links = [x["url"] for x in page.get("link", []) if x.get("relation") == "next"]
        if not links:
            break
        url = urllib.parse.urljoin(url, links[0])
        there = urllib.parse.urlsplit(url)
        if (there.scheme, there.netloc) != (home.scheme, home.netloc):
            raise BadReport("the server tried to send us to another host")
    return out


def from_csv(text: str) -> list[dict]:
    """One row per hospital per day. `outbreak hospitals template` prints the header."""
    d = pd.read_csv(io.StringIO(text), dtype={"hospital_id": str, "zip": str, "date": str})
    lost = {"hospital_id", "date", "beds", "occupied"} - set(d.columns)
    if lost:
        raise BadReport(f"missing columns: {', '.join(sorted(lost))}")
    extra = set(d.columns) - set(SITE) - set(COUNTS) - {"date"}
    if extra:
        raise BadReport(f"unknown columns, remove them: {', '.join(sorted(extra))}")
    return d.replace({np.nan: None}).to_dict("records")


class Store:
    """Reports from connected hospitals, kept in one local SQLite file."""

    def __init__(self, path: Path | str | None = None):
        path = path or os.environ.get("OUTBREAK_DB", ROOT / "data" / "connected.db")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        cols = ", ".join(f"{c} REAL" for c in COUNTS)
        text = ", ".join(f"{c} {'REAL' if c in ('lat', 'lon') else 'TEXT'}" for c in SITE[1:])
        self.db.execute(f"CREATE TABLE IF NOT EXISTS sites (hospital_id TEXT PRIMARY KEY, {text})")
        self.db.execute(
            f"CREATE TABLE IF NOT EXISTS reports (hospital_id TEXT, date TEXT, {cols}, "
            "PRIMARY KEY (hospital_id, date))"
        )

    def add(self, reports: Iterable[dict]) -> int:
        """Check, then save. A later report for the same day replaces the earlier one."""
        rows = [self._check(dict(r)) for r in reports]
        known = self.sites()
        with self.db:
            for r in rows:
                if r["hospital_id"] not in known.index:
                    site = _locate(r)
                    self.db.execute(
                        f"INSERT OR REPLACE INTO sites VALUES ({','.join('?' * len(SITE))})",
                        [site.get(c) for c in SITE],
                    )
                self.db.execute(
                    f"INSERT OR REPLACE INTO reports VALUES ({','.join('?' * (len(COUNTS) + 2))})",
                    [r["hospital_id"], r["date"], *[r[c] for c in COUNTS]],
                )
        return len(rows)

    @staticmethod
    def _check(r: dict) -> dict:
        who = f"{r.get('hospital_id')} on {r.get('date')}"
        if not r.get("hospital_id"):
            raise BadReport("a report has no hospital_id")
        try:
            day = pd.Timestamp(r["date"])
        except (ValueError, TypeError) as e:
            raise BadReport(f"{who}: the date is not readable") from e
        if pd.isna(day) or day > pd.Timestamp.now() + pd.Timedelta(days=1):
            raise BadReport(f"{who}: the date is missing or in the future")
        r["date"] = f"{day:%Y-%m-%d}"
        for c in COUNTS:
            v = r.get(c)
            try:
                r[c] = None if v is None or pd.isna(v) else float(v)
            except (TypeError, ValueError) as e:
                raise BadReport(f"{who}: {c} is not a number") from e
            if r[c] is not None and not 0 <= r[c] < 20_000:
                raise BadReport(f"{who}: {c} is {r[c]:g}, which cannot be right")
        if r["beds"] is None or r["occupied"] is None:
            raise BadReport(f"{who}: beds and occupied are both needed")
        if (r["icu_beds"] or 0) > r["beds"]:
            raise BadReport(f"{who}: more ICU beds than beds, `beds` should include the ICU")
        return r

    def sites(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM sites", self.db, dtype={"zip": str}).set_index(
            "hospital_id"
        )

    def network(self, viruses: Iterable[str] = tuple(VIRUSES)) -> Network:
        """Weekly view of everything received, for the chosen viruses added together."""
        sites = self.sites().sort_index()
        d = pd.read_sql("SELECT * FROM reports", self.db, parse_dates=["date"])
        if d.empty:
            raise BadReport("no hospital has sent a report yet")
        d["week"] = d.date + pd.to_timedelta((5 - d.date.dt.day_of_week) % 7, unit="D")  # Saturday
        for name, part in (("sick", "patients"), ("sick_icu", "icu"), ("admissions", "admissions")):
            d[name] = d[[f"{v}_{part}" for v in viruses]].sum(axis=1, min_count=1)
        g = d.groupby(["week", "hospital_id"])
        wide = g[list(FIELDS[:6])].mean()
        # Reports missing on some days still give a weekly total, scaled to seven days. A hospital
        # that reports once a week is taken to be sending the weekly total already.
        n = g.admissions.count()
        wide["admissions"] = g.admissions.sum(min_count=1) * np.where(n > 1, 7 / n.clip(lower=1), 1)
        wide = wide.unstack()
        # A hospital that has never mentioned an ICU does not have one.
        none = wide["icu_beds"].isna().all()
        for k in ("icu_beds", "icu_occupied", "sick_icu"):
            wide.loc[:, (k, none.index[none])] = 0.0
        weeks = pd.date_range(d.week.min(), d.week.max(), freq="7D")
        return Network(
            sites.assign(kind="Short Term"),
            {k: wide[k].reindex(index=weeks, columns=sites.index).astype(float) for k in FIELDS},
        )


def _directory() -> pd.DataFrame:
    f = ROOT / "data" / "hospitals" / "hospitals.csv"
    return pd.read_csv(f, dtype={"hospital_pk": str, "zip": str}).set_index("hospital_pk")


def _locate(r: dict) -> dict:
    """Find a new hospital on the map, by its Medicare number first and its ZIP code second."""
    known = _directory()
    site = {c: r.get(c) for c in SITE}
    if site["hospital_id"] in known.index:
        found = known.loc[site["hospital_id"]].to_dict()
    else:
        z = str(site.get("zip") or "").zfill(5)
        near = known[known.zip == z]
        near = near if len(near) else known[known.zip.str[:3] == z[:3]]
        if site["lat"] is None and near.empty:
            raise BadReport(
                f"{site['hospital_id']}: send a Medicare number, a ZIP code, or lat and lon"
            )
        if near.empty:
            gap = (known.lat - float(site["lat"])) ** 2 + (known.lon - float(site["lon"])) ** 2
            near = known.loc[[gap.idxmin()]]
        found = {"state": near.state.mode()[0], "region": near.region.mode()[0],
                 "lat": near.lat.mean(), "lon": near.lon.mean()}  # fmt: skip
    return {k: v if v is not None and v == v else found.get(k) for k, v in site.items()}


def state_beds(weeks: int = 40) -> Network:
    """The newest public bed counts, one row per state, from CDC's weekly hospital file."""
    since = pd.Timestamp.now() - pd.Timedelta(weeks=weeks)
    q = {"$limit": 50_000, "$where": f"weekendingdate > '{since:%Y-%m-%d}'"}
    with urllib.request.urlopen(f"{NHSN}?{urllib.parse.urlencode(q)}", timeout=120) as r:
        rows = json.load(r)
    states = LOCATIONS[LOCATIONS.postal != "us"].assign(postal=lambda x: x.postal.str.upper())
    states = states.set_index("postal")
    out = []
    for r in rows:
        if r["jurisdiction"] in states.index:
            codes = {k: float(v) for k, v in r.items() if k.startswith("num") and _number(v)}
            out.append({"hospital_id": r["jurisdiction"], "week": pd.Timestamp(r["weekendingdate"]),
                        **from_codes(codes)})  # fmt: skip
    d = pd.DataFrame(out)
    for name, part in (("sick", "patients"), ("sick_icu", "icu"), ("admissions", "admissions")):
        d[name] = d[[f"{v}_{part}" for v in VIRUSES]].sum(axis=1, min_count=1)
    wide = d.set_index(["week", "hospital_id"])[list(FIELDS)].unstack()
    known = _directory()
    middle = known.groupby("state")[["lat", "lon"]].median()
    sites = pd.DataFrame(index=states.index.sort_values())
    sites["name"] = states["name"].str.replace("_", " ")
    sites["state"] = sites["region"] = sites.index
    sites = sites.join(middle)
    sites["kind"] = "State"
    return Network(sites, {k: wide[k].reindex(columns=sites.index).astype(float) for k in FIELDS})


def _number(v) -> bool:
    try:
        float(v)
    except (TypeError, ValueError):
        return False
    return True
