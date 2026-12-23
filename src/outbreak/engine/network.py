"""Hospitals, the regions they serve, and what they have reported.

Every data source ends up as a `Network`, so the forecasts and the planner never need to know
whether the numbers came from a FHIR feed, a spreadsheet or the pandemic archive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import ROOT, WEEK

FIELDS = ("beds", "occupied", "icu_beds", "icu_occupied", "sick", "sick_icu", "admissions")
US_POPULATION = 334_735_155
ACUTE = ("Short Term", "Critical Access Hospitals")  # adult hospitals that can swap patients


@dataclass(frozen=True)
class Network:
    """`sites` has one row per hospital. Each panel is (week, hospital), weeks by their last day.

    Beds and patients are daily averages over the week, and `sick` counts the ones with the virus
    being forecast. Admissions are weekly totals of those same patients.
    """

    sites: pd.DataFrame  # name, city, state, region, lat, lon, kind, indexed by hospital id
    panel: dict[str, pd.DataFrame] = field(repr=False)

    def __post_init__(self) -> None:
        lost = set(FIELDS) - set(self.panel)
        if lost:
            raise ValueError(f"missing panels: {sorted(lost)}")
        for k, v in self.panel.items():
            if not v.columns.equals(self.sites.index):
                raise ValueError(f"{k} does not line up with the list of hospitals")

    @property
    def weeks(self) -> pd.DatetimeIndex:
        return self.panel["admissions"].index

    def asof(self, week: pd.Timestamp) -> Network:
        """Everything reported for weeks up to and including `week`, and nothing after it."""
        return Network(self.sites, {k: v.loc[:week] for k, v in self.panel.items()})

    def where(self, keep: pd.Series) -> Network:
        ids = self.sites.index[keep.to_numpy()]
        return Network(self.sites.loc[ids], {k: v[ids] for k, v in self.panel.items()})

    def by(self, what: str, column: str = "region") -> pd.DataFrame:
        """Regional totals. A hospital that skips a report keeps its last one for three weeks,
        because a silent hospital is not an empty hospital."""
        v = self.panel[what].ffill(limit=3)
        out = v.T.groupby(self.sites[column]).sum(min_count=1).T
        return out.astype(float)

    def population(self, column: str = "region") -> pd.Series:
        """People served, guessed from beds. Only used to put regions on a comparable scale."""
        beds = self.panel["beds"].median().groupby(self.sites[column]).sum().clip(lower=5)
        return beds / beds.sum() * US_POPULATION


def pandemic() -> Network:
    """Every US hospital from August 2020 to March 2023, from the HHS facility file."""
    folder = ROOT / "data" / "hospitals"
    sites = pd.read_csv(folder / "hospitals.csv", dtype={"hospital_pk": str, "zip": str})
    sites = sites.dropna(subset=["region", "lat"]).set_index("hospital_pk").sort_index()
    # A referral region is named after its main city. That city's state is its home, so states
    # built from `home` add up from whole regions.
    sites["home"] = sites.region.str.split().str[0]
    d = pd.read_parquet(folder / "panel.parquet")
    d = d.rename(columns={"covid": "sick", "covid_icu": "sick_icu"})
    d["hospital_pk"] = d.hospital_pk.astype(str)
    weeks = pd.date_range(d.week.min(), d.week.max(), freq=WEEK)
    wide = d.set_index(["week", "hospital_pk"])[list(FIELDS)].unstack()
    return Network(
        sites,
        {k: wide[k].reindex(index=weeks, columns=sites.index).astype(float) for k in FIELDS},
    )


def miles(sites: pd.DataFrame) -> np.ndarray:
    """Straight line distance between every pair of hospitals."""
    lat, lon = np.radians(sites.lat.to_numpy(float)), np.radians(sites.lon.to_numpy(float))
    a = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    return 3959 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
