"""增量11 Task B：标签成熟管理（成熟 ≠ PIT 合格；成熟后再由 Strict PIT Gate 决定能否训练）。"""
from __future__ import annotations

import datetime as _dt

from . import collection_repository as crepo
from .. import phase1_store
from .. import label_engine


def process_maturity(symbols=None, today=None, horizon_ids=None):
    """对已采集快照，计算 T+1/T+3/T+5 多目标标签并落库，更新 maturity 状态。"""
    today = str(today or _dt.date.today().strftime("%Y-%m-%d"))
    horizon_ids = horizon_ids or ["T+1", "T+3", "T+5"]
    states = crepo.list_states(status="collected")
    if symbols is not None:
        sy = {str(s) for s in symbols}
        states = [s for s in states if s["symbol"] in sy]
    matured = pending = failed = 0
    results = []
    for st in states:
        sym = st["symbol"]; trade_date = st["trade_date"]
        try:
            dsid = st.get("data_snapshot_id")
            df = phase1_store.reconstruct_snapshot_df(dsid) if dsid else None
            if df is None or len(df) == 0:
                failed += 1
                results.append({"symbol": sym, "trade_date": trade_date, "status": "no_snapshot"})
                continue
            attrs = dict(getattr(df, "attrs", {}) or {})
            labs = label_engine.compute_multitarget_labels(
                sym, df, [trade_date], horizon_ids=horizon_ids, today=today,
                snapshot_id=dsid, provider=attrs.get("source"), dataset="ohlcv")
            counts = phase1_store.save_multitarget_labels(labs)
            statuses = [l["label_status"] for l in labs]
            if any(s == "mature" for s in statuses):
                maturity_status = "mature"
            elif any(s == "pending" for s in statuses):
                maturity_status = "pending"
            else:
                maturity_status = "unavailable"
            crepo.upsert_state(sym, trade_date, maturity_status=maturity_status)
            if maturity_status == "mature":
                matured += 1
            elif maturity_status == "pending":
                pending += 1
            results.append({"symbol": sym, "trade_date": trade_date,
                            "status": maturity_status, "counts": counts})
        except Exception as e:  # noqa
            failed += 1
            try:
                crepo.upsert_state(sym, trade_date, maturity_status="error",
                                   error="%s: %s" % (type(e).__name__, e))
            except Exception:
                pass
            results.append({"symbol": sym, "trade_date": trade_date, "status": "error",
                            "reason": "%s: %s" % (type(e).__name__, e)})
    return {"matured": matured, "pending": pending, "failed": failed, "results": results}
