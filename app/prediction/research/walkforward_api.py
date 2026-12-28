"""Read-only API for the compact bundled walk-forward UI dataset."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from fastapi import APIRouter, Query

router = APIRouter(prefix="/walkforward", tags=["walkforward"])
_ROOT = Path(__file__).resolve().parents[3]
_BUNDLE = _ROOT / "docs" / "historical_oos" / "summary.json"
_LOCK = threading.Lock()
_CACHE = {"mtime": None, "payload": None}


def _load_bundle():
    try:
        mtime = _BUNDLE.stat().st_mtime_ns
    except OSError:
        return None
    with _LOCK:
        if _CACHE["payload"] is None or _CACHE["mtime"] != mtime:
            with _BUNDLE.open("r", encoding="utf-8") as f:
                _CACHE["payload"] = json.load(f)
            _CACHE["mtime"] = mtime
        return _CACHE["payload"]


def _reports(bundle):
    return [r for r in (bundle or {}).get("reports", []) if isinstance(r, dict) and r.get("code")]


@router.get("/runs")
def runs():
    bundle = _load_bundle()
    if not bundle:
        return {"ok": False, "reason": "walkforward_bundle_not_found",
                "path": "docs/historical_oos/summary.json"}
    reports = _reports(bundle)
    return {
        "ok": True,
        "run_id": bundle.get("run_id"),
        "created_at": bundle.get("created_at"),
        "codes": [r.get("code") for r in reports],
        "windows": {r.get("code"): r.get("windows") for r in reports},
        "data": {r.get("code"): r.get("data") for r in reports},
    }


@router.get("/report")
def report(code: str = Query(..., min_length=6, max_length=6), strategy: str | None = None):
    if not re.fullmatch(r"\d{6}", code):
        return {"ok": False, "reason": "invalid_code"}
    bundle = _load_bundle()
    if not bundle:
        return {"ok": False, "reason": "walkforward_bundle_not_found"}
    found = next((r for r in _reports(bundle) if str(r.get("code")) == code), None)
    if found is None:
        return {"ok": False, "reason": "code_not_in_bundled_walkforward", "code": code,
                "available_codes": [r.get("code") for r in _reports(bundle)]}
    details = found.get("trade_details") or {}
    selected = None
    if strategy:
        if strategy not in details:
            return {"ok": False, "reason": "strategy_not_found", "strategy": strategy,
                    "available_strategies": sorted(details.keys())}
        selected = {strategy: details[strategy]}
    return {
        "ok": True,
        "run_id": bundle.get("run_id"),
        "created_at": bundle.get("created_at"),
        "code": code,
        "status": found.get("status"),
        "data": found.get("data"),
        "windows": found.get("windows"),
        "config": found.get("config"),
        "accuracy": found.get("accuracy") or {},
        "accuracy_date_alignment": found.get("accuracy_date_alignment"),
        "validation_series": found.get("validation_series") or {},
        "strategies": found.get("strategies") or {},
        "decision_diagnostics": found.get("decision_diagnostics") or {},
        "trade_details": selected if strategy else details,
        "leakage_checks": found.get("leakage_checks"),
        "research_limitations": found.get("research_limitations"),
        "isolation": found.get("isolation"),
    }