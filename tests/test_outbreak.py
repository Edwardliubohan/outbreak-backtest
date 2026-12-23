import numpy as np
import pandas as pd
import pytest

from outbreak import backfill, backtest, ensemble
from outbreak.data import FIPS, HORIZONS, POP, WEEK, Arena, load_arena
from outbreak.models import baseline, epseirv, gbqr, renewal
from outbreak.scoring import MEDIAN, QUANTILES, covered, wis

N = len(FIPS)
START = pd.Timestamp("2022-01-01")


def toy_arena(weeks=70, first_vintage=30, drop=0.8, poison_after=None):
    """Waves everywhere. The newest week is first reported at `drop` times its settled value."""
    t = np.arange(weeks)
    wave = np.exp(1.2 * np.sin(2 * np.pi * t / 26))[:, None] * POP[None] / 1e5
    days = pd.date_range(START, periods=weeks, freq="7D")
    rows = []
    for v in range(first_vintage, weeks):
        y = wave[: v + 1].copy()
        y[-1] *= drop
        if poison_after is not None and v > poison_after:
            y[:] = 1e6  # garbage that no honest forecast may touch
        rows.append(pd.DataFrame({
            "as_of": days[v] + pd.Timedelta(days=4), "week": np.repeat(days[: v + 1], N),
            "location": FIPS * (v + 1), "value": y.ravel(),
        }))  # fmt: skip
    return Arena("toy", pd.concat(rows)), days


def test_wis_matches_interval_form():
    q = np.sort(np.random.default_rng(0).gamma(5, 10, (50, len(QUANTILES))), -1)
    y = np.random.default_rng(1).gamma(5, 10, 50)
    k = len(QUANTILES) // 2
    total = 0.5 * np.abs(y - q[:, MEDIAN])
    for i in range(k):
        a, lo, hi = 2 * QUANTILES[i], q[:, i], q[:, -1 - i]
        score = hi - lo + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)
        total += a / 2 * score
    assert np.allclose(wis(q, y), total / (k + 0.5))


def test_snapshot_needs_the_previous_week_and_never_looks_ahead():
    a, days = toy_arena()
    ref = days[40] + WEEK
    s = a.snapshot(ref)
    assert s.y.index[-1] == days[40]
    assert s.as_of < ref
    assert a.snapshot(days[-1] + 5 * WEEK) is None


def test_leading_signal_is_absent_until_it_is_published():
    long = toy_arena()[0]._long
    a = Arena("toy", long, long[long.as_of > long.as_of.median()])
    assert a.at_vintage(a.vintages[0]).aux is None
    last = a.at_vintage(a.vintages[-1])
    assert last.aux.index[-1] == last.y.index[-1]


def test_national_total_needs_every_state():
    a = load_arena("covid-deaths")
    y, states = a.truth, [f for f in FIPS if f != "US"]
    assert np.isnan(y["US"].loc["2023-03-04"])  # JHU was shutting down, two states reported
    whole = y[y["US"].notna()]
    assert np.allclose(whole["US"], whole[states].sum(axis=1), rtol=1e-3)


def test_no_leakage_from_later_vintages():
    clean, days = toy_arena()
    dirty, _ = toy_arena(poison_after=50)
    ref = days[50] + WEEK
    y0, y1 = (backfill.correct(a, a.snapshot(ref)) for a in (clean, dirty))
    pd.testing.assert_frame_equal(y0, y1)
    p = gbqr.GBQRParams(rounds=5)
    f0, f1 = (gbqr.fit_predict({"toy": gbqr.Series("toy", y)}, ["toy"], p)["toy"] for y in (y0, y1))
    assert np.array_equal(f0, f1)


def test_backfill_recovers_the_reporting_gap():
    a, days = toy_arena(drop=0.8)
    s = a.snapshot(days[60] + WEEK)
    fixed = backfill.correct(a, s)
    ratio = (fixed / s.y).iloc[-1].median()
    assert ratio == pytest.approx(1 / 0.8, rel=0.05)
    assert (fixed / s.y).iloc[-3].median() == pytest.approx(1.0, abs=0.01)


def test_renewal_tracks_exponential_growth():
    t = np.arange(20)
    y = np.random.default_rng(0).poisson(200 * np.exp(0.2 * t)[:, None], (20, N)).astype(float)
    y[7] = np.nan  # a missing week must not break the filter
    p = renewal.RenewalParams(phi=0.95, sigma=0.05, size=200, season=0)
    q, g = renewal.forecast(y, np.zeros((24, N)), POP, p=p)
    assert np.median(g[-1]) == pytest.approx(0.2, abs=0.04)
    want = 200 * np.exp(0.2 * 21)
    assert np.median(q[:, 1, MEDIAN]) == pytest.approx(want, rel=0.12)
    assert (np.diff(q, axis=-1) >= 0).all()


def test_reproduction_number_threshold_and_direction():
    r = renewal.reproduction_number(np.array([-0.3, 0.0, 0.3]), 3.0, 1.5)
    assert r[1] == pytest.approx(1.0)
    assert r[0] < 1 < r[2]


def test_gbqr_scale_round_trip():
    y = np.random.default_rng(0).gamma(2, 50, (30, N))
    z, s = gbqr.to_scale(y)
    assert np.allclose(gbqr.from_scale(z, s, POP), y, rtol=1e-6, atol=1e-6)


def test_flat_baseline_is_flat():
    y = np.random.default_rng(0).poisson(100, (60, N)).astype(float)
    q = baseline.forecast(y)
    assert np.allclose(q[:, :, MEDIAN], y[-1][:, None])


def test_epseirv_conserves_people_and_reduces_to_seirv():
    p = epseirv.EPSEIRVParams()
    x = epseirv.simulate(2.0, 200, p)
    assert np.allclose(x.sum(1), p.population, rtol=1e-6)
    # Only the product mu * a matters while infections are rare.
    a = epseirv.simulate(2.0, 15, p)
    b = epseirv.simulate(2.0, 15, epseirv.EPSEIRVParams(mu=10 * p.mu))
    assert np.allclose(a[-1, 1:3], b[-1, 1:3], rtol=1e-3)


def test_ensemble_calibrates_and_prefers_the_better_part():
    rng = np.random.default_rng(0)
    days = pd.date_range(START, periods=60, freq="7D")
    truth = pd.DataFrame(rng.gamma(20, 5, (60, N)), index=days, columns=FIPS)
    draws = np.quantile(rng.gamma(20, 5, 20000), QUANTILES)
    good = np.sort(np.maximum(100 + 0.4 * (draws - 100), 0))  # right center, far too narrow
    bad = good * 1.8
    refs = list(days[5:55])
    shape = (N, HORIZONS, 1)
    parts = {"good": {r: np.tile(good, shape) for r in refs},
             "bad": {r: np.tile(bad, shape) for r in refs}}  # fmt: skip
    known = {r: truth.loc[: r - WEEK] for r in refs}
    out, log = ensemble.run(refs, known, parts, ensemble.EnsembleParams(sharpness=2, eta=0.12))
    last = log[log.ref == refs[-1]]
    assert (last.w_good > 0.9).all()
    hits = [covered(out[r][:, 0], truth.loc[r].to_numpy(), 0.95).mean() for r in refs[-10:]]
    assert np.mean(hits) == pytest.approx(0.95, abs=0.05)


def test_season_used_never_sees_its_own_future():
    a, days = toy_arena(weeks=130, first_vintage=129, drop=1.0)
    y = a.truth
    full = backtest.season_used(y)
    cut = backtest.season_used(y.iloc[:100])
    assert np.allclose(full[:100], cut[:100])
    assert (full[:60] == 0).all() and full[70:].max() > 0.5


def test_seasonal_drift_ignores_the_current_year():
    a, _ = toy_arena(weeks=130, first_vintage=129, drop=1.0)
    y = a.truth.copy()
    base = backtest.seasonal_drift(y)
    y.iloc[-20:] *= np.exp(np.arange(20))[:, None]
    assert np.allclose(base, backtest.seasonal_drift(y))
