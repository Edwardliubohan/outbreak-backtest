"""A small web service. Hospitals send counts in, planners read the plan.

    OUTBREAK_TOKEN=a-long-secret outbreak serve

The map replay and the national view are public data and need no token. Anything about connected
hospitals does, and without a token on the server those routes stay shut.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import live, view
from .connect import BadReport, Store, from_csv, from_fhir

APP = Path(__file__).with_name("app")
LIMIT = 5_000_000  # bytes
KEEP = 6 * 3600  # seconds before today's forecast is made again


class Today:
    """Today's national forecast. Slow to make, so it is made once and shared."""

    def __init__(self) -> None:
        self._lock, self._made, self._got = threading.Lock(), 0.0, None

    def get(self) -> dict:
        with self._lock:
            if self._got is None or time.time() - self._made > KEEP:
                fc = live.state_admissions()
                self._got = {"fc": fc, **live.states(fc)}
                self._made = time.time()
            return self._got


def today_json(t: dict) -> dict:
    net, d, fc = t["network"], t["demand"], t["fc"]
    names = list(net.sites.index)
    q = fc["q"]["all"][[live.STATES.index(s) for s in names]]
    seen = sum(y for y in fc["y"].values())
    seen.columns = live.STATES
    return _with_history(
        net, seen[names], view.snapshot(fc["week"], d, None, q, names, net.sites.index)
    )


def plan_json(t: dict, store: Store) -> dict:
    fc = t["fc"]
    made = live.hospitals(store, fc, t["network"])
    net, d = made["network"], made["demand"]
    names = sorted(set(net.sites.state) & set(live.STATES))
    q = fc["q"]["all"][[live.STATES.index(s) for s in names]]
    seen = sum(y for y in fc["y"].values())
    seen.columns = live.STATES
    snap = view.snapshot(fc["week"], d, made, q, names, net.sites.index)
    net.sites["region"] = net.sites.state
    return _with_history(net, seen[names], snap) | {"need": _table(made), "silent": made["silent"]}


def _table(made: dict) -> list[dict]:
    need = made["need"].round(1).reset_index(names="hospital_id")
    return json.loads(need.to_json(orient="records"))


def _with_history(net, seen: pd.DataFrame, snap: dict) -> dict:
    seen = seen.iloc[-60:]
    return {
        "sites": view.places(net.sites),
        "weeks": [f"{w:%Y-%m-%d}" for w in seen.index],
        "history": {r: view._whole(seen[r]) for r in seen},
        "snapshot": snap,
    }


def create(store: Store | None = None, token: str | None = None, today: Today | None = None):
    token = token or os.environ.get("OUTBREAK_TOKEN")
    store, today = store or Store(), today or Today()
    app = FastAPI(title="PanDict engine", docs_url="/api/docs", openapi_url="/api/openapi.json")

    def allowed(request: Request) -> None:
        if not token:
            raise HTTPException(503, "set OUTBREAK_TOKEN on the server to connect hospitals")
        sent = request.headers.get("authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "wrong or missing token")

    @app.exception_handler(BadReport)
    async def bad(_, e: BadReport):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.post("/api/reports", status_code=201)
    async def receive(request: Request):
        """A SAFR FHIR bundle, or a CSV with one row per hospital per day."""
        allowed(request)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > LIMIT:
                raise HTTPException(413, "send at most 5 MB at a time")
        try:
            text = body.decode()
            if "csv" in request.headers.get("content-type", ""):
                rows = from_csv(text)
            else:
                rows = from_fhir(json.loads(text))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BadReport("the body is neither readable JSON nor CSV") from e
        return {"saved": store.add(rows)}

    @app.get("/api/today")
    def national():
        return today_json(today.get())

    @app.get("/api/plan")
    def joint(request: Request):
        allowed(request)
        return plan_json(today.get(), store)

    app.mount("/", StaticFiles(directory=APP, html=True), name="app")
    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create(), host=host, port=port)
