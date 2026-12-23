"""Rerun the Omicron forecast from Liu (2023) and ask how much the R0 estimate can be trusted.

The observed series is read from the author's public notebook at a pinned commit.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from outbreak.data import fetch
from outbreak.models import epseirv as ep

NOTEBOOK = (
    "https://raw.githubusercontent.com/123Bohan/LBH/"
    "81e5927b6cddd16eeef6094342d882707438613c/pandict_model_in_the_us.ipynb"
)
OUT = Path("results")
DAY0 = pd.Timestamp("2021-11-22")
TRAIN = 44  # days used for fitting in the paper, through 4 January 2022


def observed() -> np.ndarray:
    """Share of tests attributed to Omicron, exactly as the notebook derives it."""
    cells = json.loads(fetch(NOTEBOOK))["cells"]
    src = next(s for c in cells if "percent_positive = " in (s := "".join(c["source"])))
    body = re.search(r"percent_positive = np\.array\(\[(.*?)\]\)", src, re.S).group(1)
    pct = np.array([float(v) for v in body.split(",")])
    delta = np.maximum(0, 7.5 - np.arange(len(pct)) / 10)
    return (pct - delta) / (100 - delta)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def sensitivity(y: np.ndarray) -> pd.DataFrame:
    """Refit under other plausible seeds and natural histories. Same data, same loss."""
    rows = []
    for latent, infectious, label in (
        (3.0, 11.0, "paper (3 d latent, 11 d infectious)"),
        (3.0, 5.0, "3 d latent, 5 d infectious"),
        (1.5, 3.0, "1.5 d latent, 3 d infectious"),
    ):
        for seed in (1, 10, 100, 1_000, 10_000, 100_000):
            p = replace(ep.EPSEIRVParams(), latent=latent, infectious=infectious, seed=seed)
            beta, err = ep.fit(y[:TRAIN], p)
            path = ep.prevalence(beta, len(y), p)
            rows.append({
                "natural_history": label, "latent": latent, "infectious": infectious,
                "seed": seed, "beta": beta,
                "r_start": ep.initial_reproduction_number(beta, p),
                "r0": ep.initial_reproduction_number(beta, p, susceptible=False),
                "fit_rmse": err, "forecast_rmse": rmse(path[TRAIN:], y[TRAIN:]),
                "peak": path.max(), "peak_day": int(path.argmax()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def identifiability(y: np.ndarray) -> pd.DataFrame:
    """mu, p, r and density cannot be separated. Only their product and the ceiling matter."""
    rows = []
    code = ep.EPSEIRVParams().mu
    for label, mu in (
        ("half the notebook value", code / 2),
        ("notebook, 2.96 / (pi * 4.56^2)", code),
        ("paper text, 2.97 / 24", 2.97 / 24),
        ("no ceiling, plain SEIRV", 1000 * code),
    ):
        p = replace(ep.EPSEIRVParams(), mu=mu)
        beta, err = ep.fit(y[:TRAIN], p)
        path = ep.prevalence(beta, len(y), p)
        rows.append({"mu": label, "daily_ceiling": p.mu, "beta": beta,
                     "r_start": ep.initial_reproduction_number(beta, p), "fit_rmse": err,
                     "forecast_rmse": rmse(path[TRAIN:], y[TRAIN:]),
                     "peak": path.max()})  # fmt: skip
    return pd.DataFrame(rows)


def rolling(y: np.ndarray, horizon: int = 28) -> pd.DataFrame:
    """What the paper's setup would have said on other days, next to two trivial rules."""
    p, rows = ep.EPSEIRVParams(), []
    for n in range(23, 73, 3):
        beta, _ = ep.fit(y[:n], p)
        path = ep.prevalence(beta, len(y), p)
        obs = y[n : n + horizon]
        rows.append({
            "last_day": DAY0 + pd.Timedelta(days=n - 1), "beta": beta,
            "r_start": ep.initial_reproduction_number(beta, p),
            "predicted_peak": path.max(), "predicted_peak_day": int(path.argmax()),
            "epseirv_rmse": rmse(path[n : n + horizon], obs),
            "last_value_rmse": rmse(np.full(len(obs), y[n - 1]), obs),
        })  # fmt: skip
    return pd.DataFrame(rows)


def growth_rate_r(y: np.ndarray) -> pd.DataFrame:
    """R from observed exponential growth, which needs no guess about the first case."""
    lo, hi = 25, 37  # 17 to 28 December, after Omicron clears the noise and before saturation
    r = np.polyfit(np.arange(lo, hi), np.log(y[lo:hi]), 1)[0]
    rows = []
    for name, latent, infectious in (
        ("paper natural history, 3 d + 11 d", 3.0, 11.0),
        ("3.0 d generation interval, 1.5 d + 1.5 d", 1.5, 1.5),
    ):
        rows.append({"assumption": name, "growth_per_day": r, "doubling_days": np.log(2) / r,
                     "R_effective": (1 + r * latent) * (1 + r * infectious)})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    y = observed()
    print("peak observed", y.max().round(3), "on day", int(y.argmax()), "of", len(y))
    for name, fn in (("sensitivity", sensitivity), ("identifiability", identifiability),
                     ("rolling", rolling), ("growth", growth_rate_r)):  # fmt: skip
        d = fn(y)
        d.to_csv(OUT / f"omicron_{name}.csv", index=False, float_format="%.5g")
        print(f"\n{name}\n", d.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    pd.Series(y, name="omicron_share").to_csv(OUT / "omicron_observed.csv", index_label="day")


if __name__ == "__main__":
    main()
