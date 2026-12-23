"""Build the hospital-level replay data used by the planning engine.

Source is the HHS file "COVID-19 Reported Patient Impact and Hospital Capacity by Facility". HHS has
retired its own download address, so this reads the copy kept by the Delphi Epidata API.

`data/hospitals/hospitals.csv` lists every hospital in that file with its hospital referral region,
matched by ZIP code with the Dartmouth Atlas crosswalk. HHS hid counts under four by writing
-999999. They become 2 for a weekly total and 2/7 for a daily average.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://api.delphi.cmu.edu/epidata/covid_hosp_facility/"
OUT = Path("data/hospitals")
DAILY = {
    "inpatient_beds": "beds",
    "inpatient_beds_used": "occupied",
    "total_icu_beds": "icu_beds",
    "icu_beds_used": "icu_occupied",
    "total_adult_patients_hospitalized_confirmed_covid": "covid",
    "total_pediatric_patients_hospitalized_confirmed_covid": "covid_kids",
    "staffed_icu_adult_patients_confirmed_covid": "covid_icu",
}
AVERAGES = {f"{k}_7_day_avg": v for k, v in DAILY.items()}
TOTALS = {
    "previous_day_admission_adult_covid_confirmed_7_day_sum": "admissions",
    "previous_day_admission_pediatric_covid_confirmed_7_day_sum": "admissions_kids",
}
VALUES = ["beds", "occupied", "icu_beds", "icu_occupied", "covid", "covid_icu", "admissions"]
BATCH = 350  # the anonymous limit is 60 requests an hour


def fetch(name: str, ids: list[str], weeks: str, raw: Path, issues: str | None = None):
    path = raw / f"{name}.json"
    if not path.exists():
        fields = ["hospital_pk", "collection_week", "publication_date", *AVERAGES, *TOTALS]
        params = {"hospital_pks": ",".join(ids), "collection_weeks": weeks}
        params["fields"] = ",".join(fields)
        if issues:
            params["publication_dates"] = issues
        r = requests.get(API, params=params, timeout=600)
        r.raise_for_status()
        rows = r.json()["epidata"]
        missing = set(fields) - set(rows[0])
        if missing:
            raise RuntimeError(f"fields not served: {missing}")
        path.write_text(json.dumps(rows))
        print(
            name, len(rows), "rows,", r.headers.get("x-my-remaining"), "requests left", flush=True
        )
    return pd.read_json(path, dtype={"hospital_pk": str})


def tidy(d: pd.DataFrame) -> pd.DataFrame:
    # Until mid 2023 a collection week ran Friday to Thursday. Later releases repeat the history in
    # Sunday to Saturday weeks. Keep the first kind, and label each week by its last day.
    start = pd.to_datetime(d.collection_week.astype(str))
    d = d[start.dt.day_of_week == 4].copy()
    d["week"] = start + pd.Timedelta(days=6)
    for c in AVERAGES:
        d[c] = d[c].where(d[c] != -999999, 2 / 7)
    for c in TOTALS:
        d[c] = d[c].where(d[c] != -999999, 2.0)
    d = d.rename(columns=AVERAGES | TOTALS)
    d["covid"] = d.covid + d.covid_kids.fillna(0)
    d["admissions"] = d.admissions + d.admissions_kids.fillna(0)
    for c in VALUES:
        d[c] = d[c].clip(lower=0).astype(float).round(1).astype("float32")
    d["hospital_pk"] = d.hospital_pk.astype("category")
    return d.sort_values(["hospital_pk", "week", "publication_date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw/facility"))
    a = ap.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    who = pd.read_csv(OUT / "hospitals.csv", dtype=str)
    ids = sorted(who.hospital_pk)
    parts = [ids[i : i + BATCH] for i in range(0, len(ids), BATCH)]
    span = "20200731-20230331"
    first = fetch("part00", parts[0], span, a.raw)  # stops here if a field name is wrong
    with ThreadPoolExecutor(3) as ex:
        rest = ex.map(lambda k: fetch(f"part{k:02d}", parts[k], span, a.raw), range(1, len(parts)))
        d = tidy(pd.concat([first, *rest], ignore_index=True))
    d = d.drop_duplicates(["hospital_pk", "week"], keep="last")  # the newest release wins
    f = OUT / "panel.parquet"
    d[["hospital_pk", "week", *VALUES]].to_parquet(f, index=False, compression="zstd")
    print(len(d), "rows", d.hospital_pk.nunique(), "hospitals", f.stat().st_size >> 10, "KB")

    # What New England hospitals had reported as of each release around the Omicron peak.
    ne = sorted(who[who.state.isin(["CT", "MA", "ME", "NH", "RI", "VT"])].hospital_pk)
    v = fetch("vintages", ne, "20211015-20220218", a.raw, "20211201-20220228")
    v = tidy(v)
    v["published"] = pd.to_datetime(v.publication_date.astype(str))
    v = v[["hospital_pk", "week", "published", *VALUES]]
    v.to_parquet(OUT / "vintages_new_england.parquet", index=False, compression="zstd")
    print("vintages", len(v), v.published.nunique())


if __name__ == "__main__":
    main()
