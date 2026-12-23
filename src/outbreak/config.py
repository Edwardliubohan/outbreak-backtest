"""Every tuned number and every date split lives here.

Models were tuned on the `dev` split only. The `test` split was run after this file was frozen.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .ensemble import EnsembleParams
from .models.gbqr import GBQRParams
from .models.renewal import RenewalParams


@dataclass(frozen=True)
class ArenaConfig:
    name: str
    title: str
    splits: dict[str, tuple[str, str]]
    renewal: RenewalParams
    official: tuple[str, ...] = ()  # hub ensemble first, then hub baseline
    rivals: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    gbqr: GBQRParams = field(default_factory=GBQRParams)
    ensemble: EnsembleParams = field(default_factory=EnsembleParams)

    def tag(self, name: str) -> str:
        """Fingerprint of everything that changes component forecasts, used as a cache key."""
        parts = repr((self.gbqr, ARENAS[name].renewal))
        return hashlib.sha256(parts.encode()).hexdigest()[:10]


SEASONAL = RenewalParams(deplete=0.12)
COVID_NOW = RenewalParams(phi=0.48, sigma=0.12, size=80.0, season=0.7, pool=0.2)

ARENAS = {
    a.name: a
    for a in (
        ArenaConfig(
            "flu",
            "Influenza hospital admissions",
            {"dev": ("2023-10-14", "2025-05-31"), "test": ("2025-11-01", "2026-12-12")},
            SEASONAL,
            ("FluSight-ensemble", "FluSight-baseline"),
            ("UMass-flusion", "CFA-PyRenew_H", "Google_SAI-FluEns"),
        ),
        ArenaConfig(
            "covid",
            "COVID-19 hospital admissions",
            {"dev": ("2024-11-23", "2025-08-30"), "test": ("2025-09-06", "2026-12-12")},
            COVID_NOW,
            ("CovidHub-ensemble", "CovidHub-baseline"),
            ("UMass-gbqr", "CFA-PyRenew_H", "Google_SAI-Ensemble"),
        ),
        ArenaConfig(
            "rsv",
            "RSV hospital admissions",
            {"dev": ("2024-12-07", "2025-05-31"), "test": ("2025-09-27", "2026-12-12")},
            SEASONAL,
            ("RSVHub-ensemble", "RSVHub-baseline"),
            ("Google_SAI-RSVEns",),
        ),
        ArenaConfig(
            "covid-deaths",
            "COVID-19 deaths, 2020 to 2023",
            {"dev": ("2020-11-07", "2021-06-26"), "test": ("2021-07-03", "2023-02-25")},
            RenewalParams(phi=0.55, sigma=0.08, size=30.0, season=0.0, lead=1.2, pool=0.1),
            ("COVIDhub-ensemble", "COVIDhub-baseline"),
        ),
        ArenaConfig(
            "covid-admissions",
            "COVID-19 hospital admissions, 2020 to 2022",
            {"dev": ("2020-12-05", "2021-06-26"), "test": ("2021-07-03", "2022-12-31")},
            # Tuned on 11 dates only. The admissions feed ran a week late
            # from late February to mid August 2021, so those dates have no usable vintage.
            RenewalParams(phi=0.7, sigma=0.1, size=500.0, season=0.0, pool=0.05),
        ),
    )
}

CONFIG = Config()
