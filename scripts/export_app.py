"""Write the replay files that the dashboard reads."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from outbreak.data import CACHE, ROOT, fetch
from outbreak.engine import demand, plan, replay, view
from outbreak.engine.network import ACUTE

APP = ROOT / "src" / "outbreak" / "engine" / "app" / "data"
ATLAS = "https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json"
SKIP = {"60", "66", "69", "72", "78"}
# Every other week through Delta, every week through Omicron.
WEEKS = [*pd.date_range("2021-07-29", "2021-11-04", freq="14D"),
         *pd.date_range("2021-11-18", "2022-03-03", freq="7D")]  # fmt: skip


def dump(path: Path, x) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, separators=(",", ":"), allow_nan=False))


def outlines() -> dict[str, str]:
    """State shapes as SVG paths, decoded from the us-atlas TopoJSON file."""
    t = json.loads(fetch(ATLAS))
    (sx, sy), (tx, ty) = t["transform"]["scale"], t["transform"]["translate"]
    arcs = [np.cumsum(np.array(a), 0) * [sx, sy] + [tx, ty] for a in t["arcs"]]
    out = {}
    for g in t["objects"]["states"]["geometries"]:
        if g["id"] in SKIP:
            continue
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        path = ""
        for ring in (r for p in polys for r in p):
            line = np.concatenate([arcs[k] if k >= 0 else arcs[~k][::-1] for k in ring])
            x, y = view.project(line[:, 1], line[:, 0])
            if g["id"] == "02" and np.ptp(line[:, 0]) > 300:
                continue
            if np.ptp(x) * np.ptp(y) < 4:
                continue
            keep = [0]
            for i in range(1, len(x)):
                if abs(x[i] - x[keep[-1]]) + abs(y[i] - y[keep[-1]]) > 1.6:
                    keep.append(i)
            path += "M" + "L".join(f"{x[i]:g} {y[i]:g}" for i in keep) + "Z"
        out[g["properties"]["name"]] = path
    return out


def one(args) -> tuple[str, dict]:
    t, q = args
    net = replay.network()
    adult = net.sites.kind.isin(ACUTE)
    names = replay.table("region")[1].names
    cfg = replay.EngineConfig()
    d = demand.predict(net.asof(t), q, names, replay.AHEAD, cfg.demand, seed=t.toordinal())
    ok = adult.to_numpy() & np.isfinite(d.ward).all(1) & np.isfinite(d.icu).all(1)
    ok &= np.isfinite(d.ward_beds) & np.isfinite(d.icu_beds)
    d = demand.Demand(d.week, d.sites[ok], *(getattr(d, k)[ok] for k in
                      ("ward", "icu", "ward_beds", "icu_beds")))  # fmt: skip
    made = plan.make(d, net.sites.loc[d.sites], cfg.plan)
    snap = view.snapshot(t, d, made, q, names, net.sites.index)
    real = {k: net.panel[k].loc[d.week] for k in ("occupied", "icu_occupied")}
    icu = real["icu_occupied"].reindex(d.sites)
    ward = (real["occupied"] - real["icu_occupied"]).clip(lower=0).reindex(d.sites)
    snap["real"] = [view._whole(ward), view._whole(icu)]
    return f"{t:%Y-%m-%d}", snap


def main() -> None:
    cfg = replay.EngineConfig()
    best = replay.forecasts(cfg, "test")["ensemble"]
    net = replay.network()
    y, reg = replay.table("region")
    with ProcessPoolExecutor(6) as ex:
        for day, snap in ex.map(one, [(t, best[t]) for t in WEEKS]):
            dump(APP / f"{day}.json", snap)
    seen = y.loc["2021-05-01":"2022-04-30", reg.names]
    dump(APP / "index.json", {
        "dates": [f"{t:%Y-%m-%d}" for t in WEEKS],
        "sites": view.places(net.sites),
        "weeks": [f"{w:%Y-%m-%d}" for w in seen.index],
        "history": {r: view._whole(seen[r]) for r in reg.names},
    })  # fmt: skip
    dump(APP / "states.json", outlines())
    size = sum(f.stat().st_size for f in APP.glob("*.json"))
    print(len(WEEKS), "weeks", size >> 10, "KB", CACHE.exists())


if __name__ == "__main__":
    main()
