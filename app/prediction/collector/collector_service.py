"""增量12 Task A：每日采集服务（状态机 + 幂等 + 恢复 + 失败隔离 + 可观测，不伪造 fetched_at）。

状态机：pending → data_collected → feature_created → complete；异常分支 partial / failed / retry_pending。
关键约束：
- Feature Snapshot 失败 → 状态为 partial（或 retry_pending），**不**标记 complete/collected；
- 已成功的不可变 Data Snapshot 不重复创建/覆盖；可从 data_collected 恢复重建 Feature；
- 单只股票失败不影响其他股票；每次运行记录 duration/status/retry_count；不静默吞异常。
"""
from __future__ import annotations

import datetime as _dt
import hashlib

from . import collection_repository as crepo
from . import provider_adapter
from . import snapshot_service
from .. import phase1_store
from .. import trading_calendar as tcal
from .. import timeutil


def _now_iso():
    return timeutil.now_iso()


def _exc(e):
    return "%s: %s" % (type(e).__name__, str(e)[:300])


def _run_id(trade_date, attempt=0):
    blob = "%s|%s|%s" % (trade_date, timeutil.now_iso(), attempt)
    return "run-" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def resolve_trade_date(trade_date=None):
    if trade_date:
        return str(trade_date)
    today = timeutil.today_str()
    try:
        if tcal.is_trading_day(today):
            return today
        return tcal.nearest_trading_day(today, prefer="prev") or today
    except Exception:
        return today


def _recover_feature(sym, trade_date, dsid, st):
    """从既有 Data Snapshot 重建 Feature（不重建 Data Snapshot）。"""
    df = phase1_store.reconstruct_snapshot_df(dsid)
    if df is None or len(df) == 0:
        return {"ok": False, "error": "data_snapshot_unreconstructable"}
    feat = snapshot_service.rebuild_feature_only(sym, df, trade_date, dsid,
                                                 source_data_available_at=st.get("first_observed_at"))
    if feat.get("ok"):
        crepo.upsert_state(sym, trade_date, status="complete",
                           feature_snapshot_id=feat["feature_snapshot_id"],
                           feature_computed_at=feat.get("feature_computed_at"),
                           feature_error=None, feature_error_at=None, last_error=None,
                           last_success_at=_now_iso())
    else:
        crepo.upsert_state(sym, trade_date, status="partial",
                           feature_error=feat.get("error"), feature_error_at=feat.get("error_at"),
                           last_error=feat.get("error"))
    return feat


def run_daily_collection(symbols, trade_date=None, days=None, _provider=None,
                         retry_count=0, max_retries=0):
    """执行当日采集（逐 symbol 独立、幂等、可恢复、失败隔离）。"""
    trade_date = resolve_trade_date(trade_date)
    # Increment 24: 记录 Collector 首次启用时间（区分历史回填 vs 前向采集；幂等）
    try:
        import socket as _socket
        phase1_store.record_collector_activation(host=_socket.gethostname())
    except Exception:  # noqa
        pass
    # 增量29 P0-02：采集时持久化真实权威交易日历版本(akshare_sina)，供标签/严格 PIT 溯源引用
    calendar_version_id = None
    try:
        _cal = tcal.calendar_info()
        calendar_version_id = phase1_store.save_calendar_version(_cal)
    except Exception:  # noqa
        calendar_version_id = None
    fetch = _provider or provider_adapter.fetch_history
    run_id = _run_id(trade_date, retry_count)
    started = timeutil.now().timestamp()
    ok = failed = skipped = partial = 0
    results = []
    symbols = [str(s).strip() for s in symbols if str(s).strip()]
    for sym in symbols:
        try:
            prev = crepo.get_state(sym, trade_date)
            if prev and prev.get("status") == "complete":
                skipped += 1
                results.append({"symbol": sym, "status": "skipped_idempotent",
                                "data_snapshot_id": prev.get("data_snapshot_id")})
                continue
            # 恢复：Data 已成功、Feature 未成功 → 从既有 Data Snapshot 重建 Feature
            if prev and prev.get("data_snapshot_id") and not prev.get("feature_snapshot_id"):
                feat = _recover_feature(sym, trade_date, prev["data_snapshot_id"], prev)
                if feat.get("ok"):
                    ok += 1
                    results.append({"symbol": sym, "status": "complete", "recovered": True,
                                    "feature_snapshot_id": feat.get("feature_snapshot_id")})
                else:
                    partial += 1
                    results.append({"symbol": sym, "status": "partial",
                                    "feature_error": feat.get("error")})
                continue
            # 全新采集
            df, q, meta = fetch(sym, days=days)
            if df is None or not meta.get("ok"):
                failed += 1
                reason = meta.get("reason") or "fetch_failed"
                crepo.upsert_state(sym, trade_date, status="failed", error=reason, last_error=reason,
                                   first_observed_at=meta.get("first_observed_at"),
                                   vendor_published_at=meta.get("vendor_published_at"))
                results.append({"symbol": sym, "status": "failed", "reason": reason})
                continue
            res = snapshot_service.observe_and_snapshot(
                sym, df, trade_date, first_observed_at=meta.get("first_observed_at"),
                vendor_published_at=meta.get("vendor_published_at"))
            d = res["data"]; f = res["feature"]
            common = dict(content_hash=d.get("content_hash"), data_as_of=d.get("data_as_of"),
                          first_observed_at=d.get("first_observed_at"), fetched_at=d.get("fetched_at"),
                          vendor_published_at=d.get("vendor_published_at"), pit_class=res.get("pit_class"),
                          pit_rule_version=res.get("pit_rule_version"),
                          prediction_at=res.get("prediction_at"),
                          local_capture_evidence_id=res.get("local_capture_evidence_id"),
                          maturity_status="pending")
            if d["ok"] and f["ok"]:
                crepo.upsert_state(sym, trade_date, status="complete",
                                   data_snapshot_id=d["data_snapshot_id"],
                                   feature_snapshot_id=f["feature_snapshot_id"],
                                   feature_computed_at=f.get("feature_computed_at"),
                                   feature_error=None, feature_error_at=None,
                                   last_error=None, last_success_at=_now_iso(), **common)
                ok += 1
                results.append({"symbol": sym, "status": "complete",
                                "data_snapshot_id": d["data_snapshot_id"],
                                "feature_snapshot_id": f["feature_snapshot_id"], "pit_class": res.get("pit_class")})
            elif d["ok"] and not f["ok"]:
                partial += 1
                crepo.upsert_state(sym, trade_date, status="partial",
                                   data_snapshot_id=d["data_snapshot_id"],
                                   feature_snapshot_id=None,
                                   feature_error=f.get("error"), feature_error_at=f.get("error_at"),
                                   last_error="feature_failed: %s" % f.get("error"), **common)
                results.append({"symbol": sym, "status": "partial", "data_ok": True,
                                "feature_ok": False, "feature_error": f.get("error")})
            else:
                failed += 1
                crepo.upsert_state(sym, trade_date, status="failed",
                                   error=d.get("error"), last_error=d.get("error"))
                results.append({"symbol": sym, "status": "failed", "reason": d.get("error")})
        except Exception as e:  # noqa  单股票异常隔离并记录，不中断批次
            failed += 1
            try:
                crepo.upsert_state(sym, trade_date, status="failed", error=_exc(e), last_error=_exc(e))
            except Exception:
                pass
            results.append({"symbol": sym, "status": "failed", "reason": _exc(e)})
    finished = timeutil.now().timestamp()
    overall = "complete" if (failed == 0 and partial == 0) else ("partial" if (ok > 0 or partial > 0) else "failed")
    error_summary = None
    if failed or partial:
        errs = [r.get("reason") or r.get("feature_error") for r in results
                if r.get("status") in ("failed", "partial")]
        error_summary = "; ".join(str(x) for x in errs[:5])
    crepo.record_run(run_id, trade_date, started, finished, len(symbols), ok, failed, overall,
                     error=error_summary, duration=(finished - started), skipped_count=skipped,
                     retry_count=retry_count)
    return {"run_id": run_id, "trade_date": trade_date, "symbol_count": len(symbols),
            "ok_count": ok, "failed_count": failed, "partial_count": partial,
            "skipped_count": skipped, "status": overall, "results": results}


def retry_failed(trade_date=None, _provider=None):
    """对某交易日 failed / partial 的符号重试（复用 run_daily_collection 的恢复/重采逻辑）。"""
    trade_date = resolve_trade_date(trade_date)
    states = crepo.list_states(trade_date=trade_date)
    todo = [s["symbol"] for s in states if s.get("status") in ("failed", "partial", "retry_pending")]
    if not todo:
        return {"trade_date": trade_date, "retried": 0, "result": None}
    for s in states:
        if s["symbol"] in todo:
            try:
                crepo.upsert_state(s["symbol"], trade_date, status="retry_pending",
                                   retry_count=int(s.get("retry_count") or 0) + 1)
            except Exception:
                pass
    res = run_daily_collection(todo, trade_date=trade_date, _provider=_provider, retry_count=1)
    return {"trade_date": trade_date, "retried": len(todo), "result": res}
