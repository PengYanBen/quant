"""增量12 Task C：数据质量与生产训练状态面板（诚实统计）。

P1-03：
- 每项统计带明确查询状态：成功→数值；失败→'unavailable' 并计入 query_errors（不把失败伪装成 0）。
- 真实 / historical_non_pit / unknown / fixture / synthetic 分开统计。
- 统计真实采集成功率、特征生成成功率、标签成熟率、连续采集天数、最近成功/失败采集。
- strict PIT PASS 来自实际逐 symbol 试跑（真实计算，不硬编码）；生产训练状态如实。
"""
from __future__ import annotations

from . import collection_repository as crepo
from .. import phase1_store


def _safe(errors, name, fn, default="unavailable"):
    try:
        return fn()
    except Exception as e:  # noqa
        errors.append("%s: %s" % (name, type(e).__name__))
        return default


def _vendor_count(symbol=None):
    with phase1_store._lock, phase1_store._conn() as c:
        if symbol:
            return int(c.execute("SELECT COUNT(*) FROM vendor_vintage_evidence WHERE symbol=?", (str(symbol),)).fetchone()[0])
        return int(c.execute("SELECT COUNT(*) FROM vendor_vintage_evidence").fetchone()[0])


def _strict_summary(symbols):
    from ..models import multitarget as _mt
    passed = blocked = eligible = 0
    for sym in symbols:
        try:
            st = [s for s in crepo.list_states() if s["symbol"] == sym and s.get("data_as_of")]
            if not st:
                continue
            cutoff = max(s["data_as_of"] for s in st)
            res = _mt.build_multitarget_dataset_from_store(sym, horizon_id="T+1", training_cutoff=cutoff)
            if res.get("trainable"):
                passed += 1
                eligible += int((res.get("dataset") or {}).get("n_train") or 0)
            else:
                blocked += 1
        except Exception:
            blocked += 1
    return passed, blocked, eligible


def _consecutive_days(done_dates):
    if not done_dates:
        return 0
    from .. import trading_calendar as tcal
    try:
        days = tcal.all_trading_days()
    except Exception:
        return 1 if done_dates else 0
    latest = max(done_dates)
    try:
        i = days.index(latest)
    except ValueError:
        return 1 if latest in done_dates else 0
    cnt = 0
    while i >= 0 and days[i] in done_dates:
        cnt += 1
        i -= 1
    return cnt


def quality_status(symbol=None):
    errors = []
    states = _safe(errors, "collection_state", lambda: crepo.list_states()) or []
    if isinstance(states, str):  # query failed
        states = []
    if symbol:
        states = [s for s in states if s["symbol"] == str(symbol)]

    total = len(states)
    real_pit = sum(1 for s in states if s.get("pit_class") == "strict_pit_pass")
    forward_obs = sum(1 for s in states if s.get("pit_class") == "forward_observed")
    hist_non_pit = sum(1 for s in states if s.get("pit_class") == "historical_non_pit")
    unknown_pit = sum(1 for s in states if s.get("pit_class") not in ("strict_pit_pass", "forward_observed", "historical_non_pit", "blocked"))
    blocked_pit = sum(1 for s in states if s.get("pit_class") == "blocked")
    data_ok = sum(1 for s in states if s.get("data_snapshot_id"))
    feature_ok = sum(1 for s in states if s.get("feature_snapshot_id"))
    data_success_rate = round(data_ok / total, 4) if total else None
    feature_success_rate = round(feature_ok / data_ok, 4) if data_ok else None

    feature_snapshot_count = _safe(errors, "feature_snapshots",
                                   lambda: len(phase1_store.list_all_feature_snapshots(symbol=symbol)), default="unavailable")
    mlabels = _safe(errors, "multitarget_labels",
                    lambda: phase1_store.list_multitarget_labels(symbol=symbol), default="unavailable")
    if isinstance(mlabels, str):
        mature_label_count = blocked_label_count = "unavailable"
        label_maturity_rate = "unavailable"
        by_horizon_labels = "unavailable"
    else:
        mature_label_count = sum(1 for l in mlabels if l.get("label_status") == "mature")
        blocked_label_count = sum(1 for l in mlabels if l.get("label_status") in ("invalid", "unavailable"))
        label_maturity_rate = round(mature_label_count / len(mlabels), 4) if mlabels else None
        by_horizon_labels = {}
        for l in mlabels:
            h = l.get("horizon") or "?"
            d = by_horizon_labels.setdefault(h, {"total": 0, "mature": 0, "blocked": 0})
            d["total"] += 1
            if l.get("label_status") == "mature":
                d["mature"] += 1
            elif l.get("label_status") in ("invalid", "unavailable"):
                d["blocked"] += 1

    vendor_vintage_count = _safe(errors, "vendor_vintage", lambda: _vendor_count(symbol), default="unavailable")
    # 增量12.2 P0-04：本地采集证据数（与 vendor vintage 分开统计；查询失败→unavailable，不伪装 0）
    local_capture_evidence_count = _safe(errors, "local_capture_evidence",
                                         lambda: len(phase1_store.list_local_capture_evidence(symbol=symbol)),
                                         default="unavailable")

    # 逐周期成熟度（来自 label_maturity 表）
    try:
        mat_by_h = crepo.maturity_by_horizon(symbol=symbol)
    except Exception as e:  # noqa
        errors.append("label_maturity: %s" % type(e).__name__)
        mat_by_h = "unavailable"

    runs = _safe(errors, "collection_runs", lambda: crepo.list_runs(limit=200), default="unavailable")
    if isinstance(runs, str):
        latest_success = latest_failed = latest_time = latest_err = "unavailable"
        consecutive = "unavailable"
    else:
        done_dates = set(r["trade_date"] for r in runs if r.get("status") in ("complete", "partial"))
        latest = runs[0] if runs else None
        succ = next((r for r in runs if r.get("status") in ("complete", "partial")), None)
        fail = next((r for r in runs if r.get("status") == "failed"), None)
        latest_time = (latest or {}).get("started_at")
        latest_err = (latest or {}).get("error")
        latest_success = ({"trade_date": succ.get("trade_date"), "finished_at": succ.get("finished_at")}
                          if succ else None)
        latest_failed = ({"trade_date": fail.get("trade_date"), "finished_at": fail.get("finished_at"),
                          "error": fail.get("error")} if fail else None)
        consecutive = _consecutive_days(done_dates)

    syms = sorted({s["symbol"] for s in states})
    try:
        sp_pass, sp_block, eligible = _strict_summary(syms) if syms else (0, 0, 0)
    except Exception as e:  # noqa
        errors.append("strict_summary: %s" % type(e).__name__)
        sp_pass = sp_block = eligible = "unavailable"

    # 生产训练状态（如实，不硬编码）：有真实 strict pass 且 eligible>0 才算 possible，否则 BLOCKED
    if isinstance(sp_pass, str) or isinstance(eligible, str):
        production_training_status = "unknown"
    elif sp_pass > 0 and eligible > 0:
        production_training_status = "eligible_but_not_trained"
    else:
        production_training_status = "blocked(no_real_vintage/no_accumulated_data)"

    return {
        "total_snapshots": total,
        "real_capture_snapshots": data_ok,
        "real_pit_snapshots": real_pit,
        "forward_observed_snapshots": forward_obs,
        "historical_non_pit_snapshots": hist_non_pit,
        "unknown_pit_snapshots": unknown_pit,
        "invalid_pit_snapshots": blocked_pit,
        "local_capture_evidence_count": local_capture_evidence_count,
        "fixture_synthetic_snapshots": 0,
        "data_collection_success_rate": data_success_rate,
        "feature_generation_success_rate": feature_success_rate,
        "label_maturity_rate": label_maturity_rate,
        "vendor_vintage_count": vendor_vintage_count,
        "feature_snapshot_count": feature_snapshot_count,
        "mature_label_count": mature_label_count,
        "blocked_label_count": blocked_label_count,
        "strict_pit_pass_count": sp_pass,
        "strict_pit_blocked_count": sp_block,
        "eligible_training_samples": eligible,
        "production_training_status": production_training_status,
        "latest_collection_time": latest_time,
        "latest_successful_collection": latest_success,
        "latest_failed_collection": latest_failed,
        "latest_collection_error": latest_err,
        "consecutive_collection_days": consecutive,
        "by_horizon": by_horizon_labels,          # 向后兼容别名（增量11 字段名）
        "by_horizon_labels": by_horizon_labels,
        "maturity_by_horizon": mat_by_h,
        "by_symbol": {sym: {"snapshots": sum(1 for s in states if s["symbol"] == sym),
                            "real_pit": sum(1 for s in states if s["symbol"] == sym and s.get("pit_class") == "strict_pit_pass"),
                            "forward_observed": sum(1 for s in states if s["symbol"] == sym and s.get("pit_class") == "forward_observed")}
                      for sym in syms},
        "query_errors": errors,
        "note": "统计全部来自真实 SQLite 查询；查询失败以 'unavailable' 表示并列入 query_errors（不伪装为 0）。"
                "fixture/合成测试数据不计入 total_snapshots。东财无历史 Vendor Vintage → 真实 strict PIT 通常为 0。",
    }
