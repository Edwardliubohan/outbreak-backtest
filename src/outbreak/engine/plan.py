"""Decide who moves where, before the beds run out.

This is a two-stage linear program. Moves are chosen now, while demand is still uncertain. Each
hospital then faces every demand scenario and pays for patients above its safe level.

    minimise   mean overload  +  cost of moving patients or nurses
    subject to senders keep most of their patients, receivers take a limited number,
               and nobody lends staff or space they are likely to need

Moving patients and lending nurses do the same thing to the arithmetic, one moves demand and the
other moves capacity. Nurses travel less far and cost less, so the solver uses them first nearby.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .demand import Demand
from .network import miles

NURSE_RATIO = {"ward": 5.0, "icu": 2.0}  # patients per nurse, the California legal limits
SHIFTS = 2  # twelve hour shifts a day


@dataclass(frozen=True)
class PlanParams:
    safe: float = 0.95  # share of staffed beds a hospital can fill before care suffers
    reach: float = 100.0  # longest patient transfer, miles
    partners: int = 12  # how many nearby hospitals each one may work with
    move_cost: float = 0.5  # in units of one patient above the safe level
    mile_cost: float = 0.0015
    send_limit: float = 0.2  # largest share of its patients a hospital may send away
    take_limit: float = 0.1  # largest share of its beds a hospital may give to others
    lend_staff: bool = False
    staff_reach: float = 30.0
    staff_cost: float = 0.3


def overload(load: np.ndarray, beds: np.ndarray, safe: float) -> np.ndarray:
    """Patients above the safe level."""
    return np.maximum(load - safe * beds, 0)


def solve(q: np.ndarray, beds: np.ndarray, sites: pd.DataFrame, p: PlanParams) -> pd.DataFrame:
    """Best moves for one kind of bed. `q` is (hospital, scenario). Rows are from, to, patients."""
    empty = pd.DataFrame({"sender": [], "receiver": [], "amount": [], "miles": [], "how": []})
    q = np.maximum(q, 0)
    ok = np.isfinite(q).all(1) & np.isfinite(beds) & (np.nan_to_num(beds) > 0)
    risk = np.where(ok, overload(q, beds[:, None], p.safe).mean(1), 0)
    senders = np.flatnonzero(risk > 0.05)
    if not len(senders):
        return empty
    far = miles(sites)[senders]
    far[np.arange(len(senders)), senders] = np.inf
    far[:, ~ok] = np.inf
    room = np.where(ok, p.safe * beds - np.nan_to_num(q).mean(1), 0)
    far[:, room < 0.5] = np.inf
    arcs = []
    for a, i in enumerate(senders):
        for j in np.argsort(far[a])[: p.partners]:
            d = far[a, j]
            if d <= p.reach:
                arcs.append((i, j, d, p.move_cost + p.mile_cost * d, "patients"))
            if p.lend_staff and d <= p.staff_reach:
                arcs.append((i, j, d, p.staff_cost + p.mile_cost * d, "staffed beds"))
    if not arcs:
        return empty

    who = np.unique([k for a in arcs for k in a[:2]])
    at = {k: n for n, k in enumerate(who)}
    S, A, H = q.shape[1], len(arcs), len(who)
    src, dst = (np.array([at[a[k]] for a in arcs]) for k in (0, 1))
    patients = np.array([a[4] == "patients" for a in arcs])
    # A staffed bed lent to a hospital frees safe * 1 patients there, and costs the lender as much.
    gain = np.where(patients, 1.0, p.safe)

    # Overload rows, one per hospital and scenario: q - out + in - u <= safe * beds
    s = np.arange(S)
    rows = np.concatenate(
        [(src[:, None] * S + s).ravel(), (dst[:, None] * S + s).ravel(), np.arange(H * S)]
    )
    cols = np.concatenate(
        [np.repeat(np.arange(A), S), np.repeat(np.arange(A), S), A + np.arange(H * S)]
    )
    vals = np.concatenate([np.repeat(-gain, S), np.repeat(gain, S), -np.ones(H * S)])
    rhs = ((p.safe * beds[who])[:, None] - q[who]).ravel()
    # Limits on how much each hospital sends and takes
    pat = np.flatnonzero(patients)
    rows = np.concatenate([rows, H * S + src[pat], H * S + H + dst])
    cols = np.concatenate([cols, pat, np.arange(A)])
    vals = np.concatenate([vals, np.ones(len(pat)), np.ones(A)])
    rhs = np.concatenate([rhs, p.send_limit * q[who].mean(1), p.take_limit * beds[who]])

    cost = np.concatenate([[a[3] for a in arcs], np.full(H * S, 1 / S)])
    m = coo_matrix((vals, (rows, cols)), shape=(H * S + 2 * H, A + H * S)).tocsr()
    r = linprog(cost, A_ub=m, b_ub=rhs, bounds=(0, None), method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    x = r.x[:A]
    keep = np.flatnonzero(x > 0.05)
    return pd.DataFrame(
        {
            "sender": [arcs[k][0] if patients[k] else arcs[k][1] for k in keep],
            "receiver": [arcs[k][1] if patients[k] else arcs[k][0] for k in keep],
            "amount": x[keep],
            "miles": [arcs[k][2] for k in keep],
            "how": [arcs[k][4] for k in keep],
        }
    )


def apply(load: np.ndarray, beds: np.ndarray, moves: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load and beds after the moves. Works on scenarios or on what really happened."""
    load, beds = load.astype(float).copy(), beds.astype(float).copy()
    for how, target, sign in (("patients", load, 1), ("staffed beds", beds, 1)):
        m = moves[moves.how == how]
        for col, k in (("sender", -sign), ("receiver", sign)):
            change = np.bincount(m[col].astype(int), m.amount, minlength=len(load)) * k
            target += change if target.ndim == 1 else change[:, None]
    return load, beds


def make(d: Demand, sites: pd.DataFrame, p: PlanParams = PlanParams()) -> dict[str, object]:
    """The full plan, moves plus a table of what each hospital should get ready."""
    moves, need = [], pd.DataFrame(index=d.sites)
    mid = d.ward.shape[1] // 2
    high = -2  # the 90% scenario
    for kind in ("ward", "icu"):
        q, beds = getattr(d, kind), getattr(d, f"{kind}_beds")
        m = solve(q, beds, sites, p)
        after, staffed = apply(np.nan_to_num(q), np.nan_to_num(beds), m)
        need[f"{kind}_beds"] = beds
        need[f"{kind}_expected"] = q[:, mid]
        need[f"{kind}_high"] = q[:, high]
        need[f"{kind}_after"] = after[:, mid]
        need[f"{kind}_risk"] = (q > p.safe * beds[:, None]).mean(1)
        # Beds still missing in the 90% scenario once every move is done. Open or staff these.
        need[f"{kind}_open"] = np.ceil(np.maximum(after[:, high] / p.safe - staffed, 0))
        need[f"{kind}_nurses"] = np.ceil(after[:, mid] / NURSE_RATIO[kind]) * SHIFTS
        moves.append(m.assign(bed=kind))
    moves = pd.concat(moves, ignore_index=True)
    for c in ("sender", "receiver"):
        moves[c] = d.sites[moves[c].astype(int)]
    return {"week": d.week, "moves": moves, "need": need}
