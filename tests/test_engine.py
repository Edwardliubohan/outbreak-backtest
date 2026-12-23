import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from outbreak.engine import connect, demand, live, plan, regional, server
from outbreak.engine.network import FIELDS, Network, miles, pandemic

EXAMPLE = json.loads((Path(__file__).parent / "data" / "safr_example.json").read_text())


def toy(weeks=30, hospitals=6, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"h{i}" for i in range(hospitals)]
    sites = pd.DataFrame({
        "name": ids, "city": "x", "state": "MA", "kind": "Short Term",
        "region": ["A" if i < hospitals // 2 else "B" for i in range(hospitals)],
        "lat": 42 + 0.1 * np.arange(hospitals), "lon": -71.0,
    }, ids)  # fmt: skip
    days = pd.date_range("2022-01-01", periods=weeks, freq="7D")
    level = {"beds": 200, "occupied": 150, "icu_beds": 30, "icu_occupied": 20, "sick": 30,
             "sick_icu": 5, "admissions": 25}  # fmt: skip
    return Network(sites, {
        k: pd.DataFrame(rng.poisson(level[k], (weeks, hospitals)).astype(float), days, ids)
        for k in FIELDS
    })  # fmt: skip


def flat_q(regions, value):
    return np.full((regions, 4, 23), float(value))


# Planner


def test_plan_moves_the_overflow_to_the_nearest_room():
    sites = toy(hospitals=3).sites
    q = np.repeat([[30.0], [10.0], [10.0]], 19, 1)
    beds = np.array([20.0, 20.0, 20.0])
    m = plan.solve(q, beds, sites, plan.PlanParams(send_limit=1, take_limit=1, move_cost=0.1))
    assert set(m.sender) == {0}
    assert m.set_index("receiver").amount[1] == pytest.approx(9, abs=0.01)  # 19 safe minus 10
    after, room = plan.apply(q[:, 0], beds, m)
    assert plan.overload(after, room, 0.95).sum() == pytest.approx(
        30 - 19 - m.amount.sum(), abs=0.1
    )
    assert after.sum() == pytest.approx(50)  # nobody disappears


def test_plan_respects_its_limits_and_never_makes_things_worse():
    rng = np.random.default_rng(1)
    sites = toy(hospitals=20).sites
    beds = rng.uniform(10, 60, 20)
    q = np.sort(beds[:, None] * rng.uniform(0.5, 1.3, (20, 19)), 1)
    p = plan.PlanParams(move_cost=0.1, reach=60)
    m = plan.solve(q, beds, sites, p)
    assert len(m) and m.miles.max() <= 60
    sent = np.bincount(m.sender, m.amount, minlength=20)
    taken = np.bincount(m.receiver, m.amount, minlength=20)
    assert (sent <= p.send_limit * q.mean(1) + 0.1).all()
    assert (taken <= p.take_limit * beds + 0.1).all()
    after, room = plan.apply(q, beds, m)
    before = plan.overload(q, beds[:, None], p.safe).mean()
    assert plan.overload(after, room[:, None], p.safe).mean() < before


def test_lending_staff_moves_beds_not_patients():
    sites = toy(hospitals=2).sites
    q = np.repeat([[30.0], [5.0]], 19, 1)
    beds = np.array([20.0, 40.0])
    m = plan.solve(q, beds, sites, plan.PlanParams(lend_staff=True, take_limit=0.2))
    lent = m[m.how == "staffed beds"]
    assert lent.sender.tolist() == [1] and lent.receiver.tolist() == [0]
    load, room = plan.apply(q[:, 0], beds, lent)
    assert load.tolist() == [30, 5] and room.sum() == pytest.approx(60)
    assert room[0] > 20


def test_no_risk_means_no_moves():
    d = plan.solve(
        np.full((3, 19), 5.0), np.full(3, 50.0), toy(hospitals=3).sites, plan.PlanParams()
    )
    assert d.empty


# Demand


def test_flow_recovers_length_of_stay():
    rng = np.random.default_rng(0)
    a = pd.DataFrame(rng.gamma(5, 40, (40, 30)))
    c = a * 0
    for t in range(1, 40):
        c.iloc[t] = 0.6 * c.iloc[t - 1] + 0.45 * a.iloc[t]
    stay, arrive = demand.flow(c, a, 16)
    assert stay == pytest.approx(0.6, abs=0.01) and arrive == pytest.approx(0.45, abs=0.01)


def test_more_admissions_mean_more_demand_and_none_is_the_control():
    net = toy()
    low, high = (demand.predict(net, flat_q(2, v), ["A", "B"], seed=1) for v in (20, 400))
    calm = demand.predict(net, None, ["A", "B"], seed=1)
    assert high.ward.mean() > low.ward.mean()
    assert abs(calm.ward.mean() - 130) < 10
    assert (np.diff(high.icu, axis=1) >= 0).all()
    assert high.week == net.weeks[-1] + pd.Timedelta(weeks=2)


def test_demand_ignores_reports_from_the_future():
    net = toy()
    t = net.weeks[20]
    bad = {k: v.copy() for k, v in net.panel.items()}
    for v in bad.values():
        v.loc[v.index > t] = 9999.0
    spoiled = Network(net.sites, bad)
    a, b = (demand.predict(n.asof(t), flat_q(2, 50), ["A", "B"]) for n in (net, spoiled))
    assert np.array_equal(a.ward, b.ward) and np.array_equal(a.icu, b.icu)


def test_ihov_matches_the_formula_in_the_paper():
    assert demand.ihov(1000, 0.05, 400, 0.4, 250) == pytest.approx(50 + 240 - 250)


# Regions


def test_neighbours_carry_the_rate_of_the_places_nearby():
    net = toy()
    reg = regional.describe(net)
    y = pd.DataFrame([[0.0, 100.0]], columns=reg.names)
    near = regional.neighbours(y, reg)
    assert near.A[0] == pytest.approx(100 * reg.pop[0] / reg.pop[1]) and near.B[0] == 0


def test_shared_state_forecast_adds_back_up():
    net = toy()
    reg, y = regional.describe(net), net.by("admissions")
    out = regional.share_down(flat_q(1, 100), y, reg, ["MA"], {"A": "MA", "B": "MA"})
    assert out.sum(0) == pytest.approx(100)


def test_archive_loads_and_distances_are_real():
    net = pandemic()
    assert len(net.sites) > 5000 and net.sites.region.nunique() == 306
    two = net.sites.loc[["220071", "330101"]]  # Mass General and New York Presbyterian
    assert miles(two)[0, 1] == pytest.approx(187, abs=8)
    peak = net.by("admissions").sum(axis=1).idxmax()
    assert pd.Timestamp("2022-01-06") <= peak <= pd.Timestamp("2022-01-27")


# Connections


def filled(day="2022-01-05", beds=100, occupied=90, org="220071"):
    b = copy.deepcopy(EXAMPLE)
    values = {
        "numInPtBeds": beds,
        "numInPtBedsOcc": occupied,
        "numICUBeds": 20,
        "numICUBedsOcc": 15,
    }
    for e in b["entry"]:
        r = e["resource"]
        if r["resourceType"] == "Organization":
            r["identifier"][0]["value"] = org
        if r["resourceType"] == "MeasureReport":
            r["period"] = {"start": day, "end": day}
            for g in r["group"]:
                code = g["code"]["coding"][0]["code"]
                g["population"][0]["count"] = values.get(code, 0)
                for s in g.get("stratifier", []):
                    if s["code"][0]["coding"][0]["code"] == "numConfFluNewAdmAdult75plus":
                        s["stratum"][0]["value"]["text"] = "3"
    return b


def test_reads_the_example_report_from_cdc():
    r = connect.from_fhir(EXAMPLE)[0]
    assert (r["hospital_id"], r["beds"], r["occupied"], r["state"]) == ("123456789", 100, 100, "IL")
    assert connect.from_fhir(filled())[0]["flu_admissions"] == 3


def test_refuses_patient_records():
    b = filled()
    b["entry"].append({"resource": {"resourceType": "Patient", "id": "1"}})
    with pytest.raises(connect.BadReport, match="only counts are accepted, remove Patient"):
        connect.from_fhir(b)


def test_store_checks_places_and_replaces(tmp_path):
    s = connect.Store(tmp_path / "x.db")
    s.add(connect.from_fhir(filled(occupied=90)))
    s.add(connect.from_fhir(filled(occupied=95)))
    net = s.network()
    assert net.panel["occupied"].iloc[-1, 0] == 95 and len(net.weeks) == 1
    assert net.sites.region.iloc[0] == "MA Boston" and net.sites.lat.iloc[0] == pytest.approx(
        42.36, abs=0.02
    )
    row = {"hospital_id": "220071", "date": "2022-01-05", "beds": 10, "occupied": 5}
    for bad in ({"beds": -1}, {"occupied": None}, {"date": "2199-01-01"}, {"icu_beds": 50}):
        with pytest.raises(connect.BadReport):
            s.add([row | bad])


def test_quiet_hospitals_are_left_out_and_no_icu_is_fine(tmp_path):
    """One stale hospital used to take the whole joint plan down with it."""
    s = connect.Store(tmp_path / "x.db")
    row = {"beds": 100, "occupied": 90, "flu_patients": 5, "flu_admissions": 4}
    icu = {"icu_beds": 20, "icu_occupied": 15, "flu_icu": 1}
    days = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-01-03", "2026-03-28", freq="7D")]
    s.add([{"hospital_id": "220071", "date": d} | row | icu for d in days])
    s.add([{"hospital_id": "220110", "date": d} | row for d in days])  # never mentions an ICU
    s.add([{"hospital_id": "410007", "name": "Old Mill", "date": days[0]} | row | icu])
    week = pd.Timestamp("2026-04-04")
    q = np.full((len(live.STATES), 4, 23), 50.0)
    blank = pd.DataFrame(1.0, pd.date_range("2025-10-04", week, freq="7D"), s.sites().index)
    beds = Network(
        pd.DataFrame({"state": ["MA", "RI"], "region": ["MA", "RI"]}, index=["MA", "RI"]),
        {k: blank.iloc[:, :2].set_axis(["MA", "RI"], axis=1) * 100 for k in FIELDS},
    )
    made = live.hospitals(s, {"week": week, "q": {"all": q}}, beds)
    assert made["silent"] == ["Old Mill"] and list(made["demand"].sites) == ["220071", "220110"]
    assert np.isfinite(made["demand"].ward).all() and np.isfinite(made["demand"].icu).all()
    assert made["demand"].week == week + pd.Timedelta(weeks=2)
    with pytest.raises(connect.BadReport, match="no hospital has reported"):
        live.hospitals(s, {"week": week + pd.Timedelta(weeks=20), "q": {"all": q}}, beds)


def test_spreadsheet_rejects_columns_it_does_not_know():
    with pytest.raises(connect.BadReport, match="patient_name"):
        connect.from_csv("hospital_id,date,beds,occupied,patient_name\n1,2022-01-01,5,5,x")


@pytest.fixture
def fhir_server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            page = filled(day="2022-01-06" if "page=2" in self.path else "2022-01-05")
            if "page=2" not in self.path:
                target = "https://elsewhere.example/x" if "/evil/" in self.path else "?page=2"
                page["link"] = [{"relation": "next", "url": target}]
            body = json.dumps(page).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", seen
    s.shutdown()


def test_pull_follows_pages_but_keeps_the_token_home(fhir_server):
    base, seen = fhir_server
    got = connect.pull_fhir(f"{base}/fhir", token="t")
    assert [r["date"] for r in got] == ["2022-01-05", "2022-01-06"]
    assert all(a == "Bearer t" for _, a in seen)
    with pytest.raises(connect.BadReport, match="another host"):
        connect.pull_fhir(f"{base}/evil/fhir", token="t")
    with pytest.raises(connect.BadReport, match="https"):
        connect.pull_fhir("http://hospital.example/fhir", token="t")


def test_server_takes_reports_only_with_the_token(tmp_path):
    from fastapi.testclient import TestClient

    store = connect.Store(tmp_path / "x.db")
    c = TestClient(server.create(store, token="secret"))
    good = {"Authorization": "Bearer secret"}
    assert c.post("/api/reports", json=filled()).status_code == 401
    assert c.get("/api/plan").status_code == 401
    assert c.post("/api/reports", json=filled(), headers=good).json() == {"saved": 1}
    r = c.post("/api/reports", content="a,b\n1,2", headers=good | {"Content-Type": "text/csv"})
    assert r.status_code == 422 and "missing columns" in r.json()["detail"]
    assert c.post("/api/reports", content="{", headers=good).status_code == 422
    assert c.post("/api/reports", content="x" * 5_100_000, headers=good).status_code == 413
    assert "Hospital bed planner" in c.get("/").text
    shut = TestClient(server.create(store, token=None))
    assert shut.post("/api/reports", json=filled()).status_code == 503
