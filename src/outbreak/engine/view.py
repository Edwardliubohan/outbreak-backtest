"""One JSON shape for the dashboard, whether it shows 2022, today, or your own hospitals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import HORIZONS, WEEK
from ..scoring import MEDIAN, interval
from .demand import Demand

LEFT, TOP = 480.0, 250.0


def _conic(lat, lon, lat0, lon0, p1, p2, scale, x0, y0):
    """Albers equal area, the usual projection for US maps."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    lat0, lon0, p1, p2 = np.radians([lat0, lon0, p1, p2])
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = np.sqrt(np.maximum(c - 2 * n * np.sin(lat), 0)) / n
    rho0 = np.sqrt(c - 2 * n * np.sin(lat0)) / n
    turn = (lon - lon0 + np.pi) % (2 * np.pi) - np.pi
    return x0 + scale * rho * np.sin(n * turn), y0 - scale * (rho0 - rho * np.cos(n * turn))


def project(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Screen position on a 960 by 600 map, with Alaska and Hawaii moved to the corner."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x, y = _conic(lat, lon, 38.5, -96, 29.5, 45.5, 1050, LEFT, TOP + 40)
    ax, ay = _conic(lat, lon, 64, -152, 55, 65, 370, 130, 505)
    hx, hy = _conic(lat, lon, 20.7, -157.5, 8, 18, 1050, 300, 545)
    alaska, hawaii = lat > 50.5, (lat < 23.5) & (lon < -150)
    return (
        np.where(alaska, ax, np.where(hawaii, hx, x)).round(1),
        np.where(alaska, ay, np.where(hawaii, hy, y)).round(1),
    )


def _calm(name: str) -> str:
    """Hospital names arrive in capitals. Lower them, but leave short initials and states alone."""
    small = {"Of", "The", "And", "At", "In", "For", "De"}
    words = [
        w if w in ("UMASS", "UCLA", "VA", "NYU", "LLC") else w.capitalize() for w in name.split()
    ]
    return " ".join(w.lower() if i and w in small else w for i, w in enumerate(words)).rstrip(" -,")


def places(sites: pd.DataFrame) -> list[list]:
    x, y = project(sites.lat, sites.lon)
    cols = zip(sites.index, sites["name"], sites.state, sites.region, x, y, strict=True)
    return [
        [str(i), _calm(str(n)), str(s), str(r), float(a), float(b)] for i, n, s, r, a, b in cols
    ]


def _whole(v) -> list:
    return [None if not np.isfinite(k) else int(round(float(k))) for k in np.asarray(v, float)]


def snapshot(
    asof: pd.Timestamp, d: Demand, made: dict | None, region_q: np.ndarray, regions: list[str],
    order: pd.Index,
) -> dict:  # fmt: skip
    """Everything the page draws for one date. `order` gives each hospital its number."""
    need = made["need"] if made else None
    at = order.get_indexer(d.sites)
    mid, high = d.ward.shape[1] // 2, -2
    cols = [at]
    for kind in ("ward", "icu"):
        q, beds = getattr(d, kind), getattr(d, f"{kind}_beds")
        risk = 100 * (q > 0.95 * beds[:, None]).mean(1)
        cols += [_whole(beds), _whole(q[:, mid]), _whole(q[:, high]), _whole(risk)]
    for c in ("ward_open", "icu_open"):
        cols.append(_whole(need[c]) if need is not None else [0] * len(at))
    lo, hi = interval(region_q, 0.8)
    fan = {
        r: [_whole(lo[i]), _whole(region_q[i, :, MEDIAN]), _whole(hi[i])]
        for i, r in enumerate(regions)
    }
    moves = []
    if made is not None and len(made["moves"]):
        m = made["moves"]
        pairs = zip(order.get_indexer(m.sender), order.get_indexer(m.receiver), m.amount,
                    m.miles, m.bed, m.how, strict=True)  # fmt: skip
        moves = [
            [int(a), int(b), round(float(n), 1), int(round(float(k))), bed, how]
            for a, b, n, k, bed, how in pairs
            if n >= 0.5
        ]
    return {
        "asof": f"{asof:%Y-%m-%d}",
        "target": f"{d.week:%Y-%m-%d}",
        "weeks": [f"{asof + (h + 1) * WEEK:%Y-%m-%d}" for h in range(HORIZONS)],
        "sites": [list(map(_plain, r)) for r in zip(*cols, strict=True) if r[1] is not None],
        "fan": fan,
        "moves": moves,
    }


def _plain(v):
    return None if v is None else int(v)
