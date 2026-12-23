"""Replay the engine over the pandemic, week by week, and save every score.

python scripts/replay_pandemic.py dev     used while building
python scripts/replay_pandemic.py test    Delta and Omicron, run after settings were frozen
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from outbreak import backtest
from outbreak.engine import replay

RES = Path("results")


def compare(d: pd.DataFrame, models: list[str], against: str) -> pd.DataFrame:
    rows = []
    for m in models:
        if m == against:
            continue
        c = backtest.common(d, [m, against])
        t = backtest.table(c, against).set_index("model")
        for metric in ("wis", "log_wis"):
            r, lo, hi = backtest.paired_bootstrap(c, m, against, metric)
            rows.append({"model": m, "against": against, "metric": metric, "ratio": r, "lo": lo,
                         "hi": hi, "cov95": t.cov95[m], "tasks": len(c) // 2})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    cfg = replay.EngineConfig()
    models = replay.with_shared_states(cfg, a.split, a.workers)
    d = replay.score(models)
    s = pd.concat([compare(d, list(models), "flat"), compare(d, ["ensemble"], "state share")])
    s.to_csv(RES / f"engine_{a.split}_regions.csv", index=False, float_format="%.4f")
    print(s.round(3).to_string(index=False))

    weekly, sites, need = replay.plans(cfg, models, a.workers)
    weekly.to_csv(RES / f"engine_{a.split}_plans.csv", index=False, float_format="%.2f")
    g = weekly.groupby(["bed", "arm"])[["overload", "moved", "miles", "hospitals_over"]].mean()
    none = g.xs("no transfers", level="arm").overload
    g["cut"] = 1 - g.overload / g.index.get_level_values("bed").map(none)
    print(g.round(3).to_string())

    sites["over"] = sites.load > cfg.plan.safe * sites.beds
    q = sites.groupby("bed").apply(lambda x: pd.Series({
        "hospital_weeks": len(x), "inside_90": x.in90.mean(), "share_over": x.over.mean(),
        "brier_forecast": ((x.chance - x.over) ** 2).mean(),
        "brier_steady": ((x.chance_steady - x.over) ** 2).mean(),
    }), include_groups=False)  # fmt: skip
    q.to_csv(RES / f"engine_{a.split}_hospitals.csv", float_format="%.4f")
    print(q.round(4).to_string())

    need = need.dropna()
    need["forecast_error"] = (need.forecast - need.real).abs()
    need["steady_error"] = (need.steady - need.real).abs()
    n = need.groupby(["what", "week"])[["forecast_error", "steady_error", "real"]].sum()
    n.to_csv(RES / f"engine_{a.split}_need.csv", float_format="%.1f")
    m = n.groupby("what").sum()
    print((1 - m.forecast_error / m.steady_error).round(3).to_string())


if __name__ == "__main__":
    main()
