"""Turn results/ into the tables and figures used in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from outbreak import backtest as bt
from outbreak.config import ARENAS

RES, IMG = Path("results"), Path("docs/img")
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
OURS = "ensemble"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight",
})  # fmt: skip


def load(name: str, split: str) -> pd.DataFrame | None:
    f = RES / f"scores_{split}_{name}.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d["ref"] = pd.to_datetime(d.ref)
    return d[d.location != "US"]  # CDC also leaves the national total out of its scoring


def summary() -> pd.DataFrame:
    """Every model against the reference, always on tasks both of them answered."""
    rows = []
    for split in ("dev", "test"):
        for n, cfg in ARENAS.items():
            d = load(n, split)
            if d is None:
                continue
            have = set(d.model)
            ref = cfg.official[0] if cfg.official and cfg.official[0] in have else "flat"
            for m in [OURS, "renewal", "gbqr", "flat", *cfg.official[1:], *cfg.rivals]:
                if m not in have or m == ref:
                    continue
                c = bt.common(d, [m, ref])
                t = bt.table(c, ref).set_index("model")
                r, lo, hi = bt.paired_bootstrap(c, m, ref)
                g, glo, ghi = bt.paired_bootstrap(c, m, ref, "log_wis")
                rows.append({"split": split, "arena": n, "model": m, "reference": ref,
                             "rel_wis": r, "lo": lo, "hi": hi, "rel_log_wis": g, "log_lo": glo,
                             "log_hi": ghi, "wis": t.wis[m], "mae": t.mae[m],
                             "cov50": t.cov50[m], "cov95": t.cov95[m],
                             "ref_cov50": t.cov50[ref], "ref_cov95": t.cov95[ref],
                             "tasks": len(c) // 2, "dates": c.ref.nunique()})  # fmt: skip
    return pd.DataFrame(rows)


def by_phase() -> pd.DataFrame:
    rows = []
    for n, cfg in ARENAS.items():
        d = load(n, "test")
        if d is None or not cfg.official:
            continue
        c = bt.common(d, [OURS, cfg.official[0]])
        c = c.assign(week=c.ref + pd.to_timedelta(7 * c.horizon, unit="D"), origin=c.ref - bt.WEEK)
        lab = bt.phase(n).reset_index().rename(columns={"week": "origin"})
        c = c.merge(lab, on=["origin", "location"])
        t = bt.table(c, cfg.official[0], ["phase"])
        rows.append(t[t.model == OURS].assign(arena=n))
    return pd.concat(rows)[["arena", "phase", "rel_wis", "rel_log_wis", "cov95", "n"]]


def fig_headline(s: pd.DataFrame) -> None:
    s = s[(s.split == "test") & (s.reference != "flat")]
    names = [n for n in ARENAS if n in set(s.arena)]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(names) + 1.4))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.axvline(1, color=INK, lw=1)
    for i, n in enumerate(names[::-1]):
        a = s[s.arena == n].set_index("model")
        base = ARENAS[n].official[1]
        for m, color, dy, label in ((OURS, BLUE, 0.14, "This repo"), (base, ORANGE, -0.14, "Hub baseline")):  # fmt: skip
            r = a.loc[m]
            ax.plot([r.lo, r.hi], [i + dy] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(r.rel_wis, i + dy, "o", ms=8, color=color, mec="white", mew=1.5,
                    label=label if i == 0 else None)  # fmt: skip
            ax.annotate(f"{r.rel_wis:.2f}", (r.hi, i + dy), xytext=(6, 0), color=INK, fontsize=9,
                        textcoords="offset points", va="center")  # fmt: skip
    ax.set_yticks(range(len(names)), [ARENAS[n].title for n in names[::-1]], color=INK)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Error relative to the official CDC hub ensemble (1 = equal, lower is better)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.17), ncols=2, labelcolor=INK)
    fig.savefig(IMG / "headline.png")
    plt.close(fig)


def fig_fan(name: str, split: str, every: int, title: str, unit: str, start=None, end=None) -> None:
    f = RES / f"national_{split}_{name}.csv"
    if not f.exists():
        return
    d = pd.read_csv(f, parse_dates=["ref", "week"])
    y = bt.arena(name).truth["US"].dropna()
    lo = pd.Timestamp(start) if start else d.ref.min() - 6 * bt.WEEK
    hi = pd.Timestamp(end) if end else d.week.max()
    refs = [r for r in sorted(d.ref.unique()) if lo <= r <= hi - 3 * bt.WEEK][::every]
    models = [OURS, *ARENAS[name].official[:1]]
    fig, axes = plt.subplots(len(models), 1, figsize=(9, 2.7 * len(models)), sharex=True, sharey=True, squeeze=False)  # fmt: skip
    yy = y[(y.index >= lo) & (y.index <= hi)]
    for ax, m, color in zip(axes[:, 0], models, (BLUE, ORANGE), strict=False):
        ax.plot(yy.index, yy, color=INK, lw=1.6, label="Latest reported data")
        for k, r in enumerate(refs):
            g = d[(d.model == m) & (d.ref == r)]
            ax.fill_between(g.week, g.lo95, g.hi95, color=color, alpha=0.18, lw=0,
                            label="95% interval" if k == 0 else None)  # fmt: skip
            ax.fill_between(g.week, g.lo50, g.hi50, color=color, alpha=0.35, lw=0,
                            label="50% interval" if k == 0 else None)  # fmt: skip
            ax.plot(g.week, g["median"], color=color, lw=2, label="Forecast" if k == 0 else None)
        ax.set_title("This repo" if m == OURS else f"Official {m}")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel(unit)
    axes[0, 0].set_ylim(0, 1.6 * yy.max())
    axes[0, 0].legend(
        ncols=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, labelcolor=INK
    )
    fig.suptitle(title, x=0.125, ha="left", color=INK, fontsize=12.5, y=0.91 + 0.14 / len(models))
    fig.savefig(IMG / f"fan_{name}.png")
    plt.close(fig)


def fig_omicron() -> None:
    from outbreak.models import epseirv as ep

    y = pd.read_csv(RES / "omicron_observed.csv").omicron_share.to_numpy()
    s = pd.read_csv(RES / "omicron_sensitivity.csv")
    s = s[s.infectious == 11]
    day = pd.date_range("2021-11-22", periods=len(y))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), width_ratios=[1.5, 1])
    a.plot(day, 100 * y, color=INK, lw=1.6, label="Observed")
    for seed, color in ((1, ORANGE), (10_000, BLUE)):
        beta = s[s.seed == seed].beta.iloc[0]
        r = s[s.seed == seed].r_start.iloc[0]
        p = ep.EPSEIRVParams(seed=seed)
        a.plot(day, 100 * ep.prevalence(beta, len(y), p), color=color, lw=2,
               label=f"{seed:,} starting case{'s' if seed > 1 else ''}, R = {r:.0f}")  # fmt: skip
    a.axvline(day[43], color=SOFT, lw=1, ls=(0, (3, 3)))
    a.annotate("last day used for fitting", (day[43], 1), xytext=(5, 0), fontsize=8.5,
               textcoords="offset points", color=SOFT)  # fmt: skip
    a.set_ylim(-1.5, 40)
    a.set_ylabel("Omicron share of tests (%)")
    a.set_title("Two very different R values fit the same wave")
    a.legend(loc="upper left", fontsize=8.5, labelcolor=INK)
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    b.plot(s.seed, s.r_start, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5)
    for x, v in zip(s.seed, s.r_start, strict=True):
        b.annotate(f"{v:.0f}", (x, v), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)  # fmt: skip
    b.set_xscale("log")
    b.set_ylim(0, 25)
    b.set_xlabel("Assumed cases on day 0")
    b.set_title("Fitted early reproduction number")
    fig.savefig(IMG / "omicron.png")
    plt.close(fig)


def fig_engine() -> None:
    """Patients above the safe level each week, with and without the plan."""
    f = RES / "engine_test_plans.csv"
    if not f.exists():
        return
    d = pd.read_csv(f, parse_dates=["week"])
    t = d.groupby(["week", "arm"]).overload.sum().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for arm, color, label in (
        ("no transfers", INK, "What happened"),
        ("plan on forecast", BLUE, "With the plan"),
        ("perfect foresight", SOFT, "Best possible in hindsight"),
    ):
        ax.plot(
            t.index,
            t[arm],
            color=color,
            lw=2 if arm != "perfect foresight" else 1.4,
            ls="-" if arm != "perfect foresight" else (0, (3, 3)),
            label=label,
        )
    ax.fill_between(t.index, t["plan on forecast"], t["no transfers"], color=BLUE, alpha=0.12, lw=0)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Patients on an average day")
    ax.set_title(
        "US hospital patients above 95% of staffed beds, July 2021 to January 2023", pad=26
    )
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 0.99), fontsize=9, labelcolor=INK)
    fig.savefig(IMG / "engine.png")
    plt.close(fig)
    print((1 - t.sum() / t["no transfers"].sum()).round(3).to_string())


def readme_table(s: pd.DataFrame) -> None:
    """Write the headline table into the README so prose and numbers cannot drift apart."""
    rows = ["| Target | Test dates | Error vs CDC ensemble | Error vs CDC baseline | 95% interval coverage |",
            "|---|---|---|---|---|"]  # fmt: skip
    for n, cfg in ARENAS.items():
        t = s[(s.arena == n) & (s.split == "test")].set_index("model")
        if OURS not in t.index:
            continue
        r = t.loc[OURS]
        if cfg.official:
            vs = f"**{r.rel_wis:.2f}** ({r.lo:.2f} to {r.hi:.2f})"
            base = f"{r.rel_wis / t.rel_wis[cfg.official[1]]:.2f}"
        else:
            vs, base = "no weekly hub forecast", f"{r.rel_wis:.2f} (own flat baseline)"
        rows.append(f"| {cfg.title} | {r.dates:.0f} | {vs} | {base} | {r.cov95:.0%} |")
    f = Path("README.md")
    head, rest = f.read_text().split("<!-- RESULTS -->")
    tail = rest.split("<!-- /RESULTS -->")[1]
    body = "\n".join(rows)
    f.write_text(f"{head}<!-- RESULTS -->\n{body}\n<!-- /RESULTS -->{tail}")


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    s = summary()
    s.to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    print(s.drop(columns=["mae"]).round(3).to_string(index=False))
    if (s.split == "test").any():
        p = by_phase()
        p.to_csv(RES / "phase.csv", index=False, float_format="%.4f")
        print(p.round(3).to_string(index=False))
        fig_headline(s)
        readme_table(s)
        fig_fan("flu", "test", 5, "US influenza admissions, forecasts made every five weeks", "Weekly admissions")  # fmt: skip
        fig_fan("covid", "test", 5, "US COVID-19 admissions, forecasts made every five weeks", "Weekly admissions")  # fmt: skip
        fig_fan("covid-deaths", "test", 5, "US COVID-19 deaths through Delta and Omicron", "Weekly deaths")  # fmt: skip
        fig_fan("covid-admissions", "test", 5, "US COVID-19 admissions through Delta and Omicron", "Weekly admissions")  # fmt: skip
    fig_engine()
    if (RES / "omicron_observed.csv").exists():
        fig_omicron()
    np.testing.assert_array_less(0, s.wis)


if __name__ == "__main__":
    main()
