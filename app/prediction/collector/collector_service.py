"""增量11 Task A：每日采集服务（幂等 / 可重启恢复 / 失败保留记录 / 不伪造 fetched_at）。"""
from __future__ import annotations

import datetime as _dt
import hashlib

from . import collection_repository as crepo
from . import provider_adapter
from . import snapshot_service
from .. import trading_calendar as tcal


def _run_id(trade_date):
    blob = "%s|%s" % (trade_date, _dt.datetime.now().isoformat())
    return "run-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def resolve_trade_date(trade_date=None):
    """未指定时取最近一个 <= 今天的交易日。"""
    if trade_date:
        return str(trade_date)
    today = _dt.date.today().strftime("%Y-%m-%d")
    try:
        if tcal.is_trading_day(today):
            return today
        return tcal.nearest_trading_day(today, prefer="prev") or today
    except Exception:
        return today


def run_daily_collection(symbols, trade_date=None, days=None, _provider=None):
    """对给定股票执行当日采集（幂等：已 collected 跳过；内容变化抛冲突；失败保留记录）。"""
    trade_date = resolve_trade_date(trade_date)
    fetch = _provider or provider_adapter.fetch_history
    run_id = _run_id(trade_date)
    started = _dt.datetime.now().timestamp()
    ok = failed = skipped = 0
    results = []
    for sym in symbols:
        sym = str(sym).strip()
        if not sym:
            continue
        try:
            prev = crepo.get_state(sym, trade_date)
            if prev and prev.get("status") == "collected":
                skipped += 1
                results.append({"symbol": sym, "status": "skipped_idempotent",
                                "data_snapshot_id": prev.get("data_snapshot_id")})
                continue
            df, q, meta = fetch(sym, days=days)
            if df is None or not meta.get("ok"):
                failed += 1
                crepo.upsert_state(sym, trade_date, status="failed",
                                   error=(meta.get("reason") or "fetch_failed"),
                                   first_observed_at=meta.get("first_observed_at"),
                                   vendor_published_at=meta.get("vendor_published_at"))
                results.append({"symbol": sym, "status": "failed", "reason": meta.get("reason")})
                continue
            snap = snapshot_service.observe_and_snapshot(sym, df, trade_date)
            crepo.upsert_state(sym, trade_date, status="collected",
                               data_snapshot_id=snap["data_snapshot_id"],
                               feature_snapshot_id=snap["feature_snapshot_id"],
                               first_observed_at=snap["first_observed_at"],
                               vendor_published_at=snap["vendor_published_at"],
                               data_as_of=snap["data_as_of"], content_hash=snap["content_hash"],
                               pit_class=snap["pit_class"], maturity_status="pending", error=None)
            ok += 1
            results.append({"symbol": sym, "status": "collected", **snap})
        except Exception as e:  # noqa
            failed += 1
            try:
                crepo.upsert_state(sym, trade_date, status="failed", error="%s: %s" % (type(e).__name__, e))
            except Exception:
                pass
            results.append({"symbol": sym, "status": "failed", "reason": "%s: %s" % (type(e).__name__, e)})
    finished = _dt.datetime.now().timestamp()
    status = "complete" if failed == 0 else ("partial" if ok > 0 else "failed")
    crepo.record_run(run_id, trade_date, started, finished, len(symbols), ok, failed, status)
    return {"run_id": run_id, "trade_date": trade_date, "symbol_count": len(symbols),
            "ok_count": ok, "failed_count": failed, "skipped_count": skipped,
            "status": status, "results": results}
