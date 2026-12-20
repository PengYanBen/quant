"""Increment 14 · 真实数据生产监控（P1）。

所有统计一律来自真实 SQLite 查询（prediction_events / multitarget 标签 / oos_evaluations /
prediction_runs）。查询失败以 'unavailable' 标注并计入 query_errors（不伪装成 0）。
fixture（隔离测试库）不会进入生产库统计；生产状态读的是 PREDICTION_DB_PATH 指向的生产库。
"""
from __future__ import annotations


def _safe(errors, name, fn, default="unavailable"):
    try:
        return fn()
    except Exception as e:  # noqa
        errors.append("%s: %s" % (name, type(e).__name__))
        return default


def status_report(symbol=None, include_fixtures=False) -> dict:
    from .. import prediction_events as pe
    from .. import phase1_store as ps
    from ..oos_evaluation import repository as oos_repo, schemas as oos
    from . import store

    errors = []

    # ---- prediction events ----
    def _events():
        return pe.list_prediction_events(symbol=symbol, limit=200000)
    events = _safe(errors, "prediction_events", _events, default=[])
    if not isinstance(events, list):
        events = []
    by_model, by_horizon = {}, {}
    for e in events:
        m = e.get("model_name") or "?"
        h = e.get("horizon") or "?"
        by_model[m] = by_model.get(m, 0) + 1
        by_horizon[h] = by_horizon.get(h, 0) + 1

    # ---- labels (pending / mature) ----
    def _labels():
        return ps.list_multitarget_labels(symbol=symbol)
    labels = _safe(errors, "multitarget_labels", _labels, default=[])
    if not isinstance(labels, list):
        labels = []
    label_pending = sum(1 for l in labels if l.get("label_status") == "pending")
    label_mature = sum(1 for l in labels if l.get("label_status") == "mature")
    label_other = len(labels) - label_pending - label_mature

    # ---- OOS ----
    oos_total = _safe(errors, "oos_total",
                      lambda: oos_repo.count(include_fixtures=include_fixtures), default="unavailable")
    oos_eligible = _safe(errors, "oos_eligible",
                         lambda: oos_repo.count(eligibility_status=oos.ELIGIBLE,
                                                include_fixtures=include_fixtures), default="unavailable")
    oos_blocked = _safe(errors, "oos_blocked",
                        lambda: oos_repo.count(eligibility_status=oos.BLOCKED,
                                               include_fixtures=include_fixtures), default="unavailable")
    oos_rejected = _safe(errors, "oos_rejected",
                         lambda: oos_repo.count(eligibility_status=oos.REJECTED,
                                                include_fixtures=include_fixtures), default="unavailable")

    # ---- runs (run reports + blocked reasons) ----
    runs = _safe(errors, "prediction_runs", lambda: store.list_runs(limit=200), default=[])
    if not isinstance(runs, list):
        runs = []
    run_count = len(runs)
    blocked_reasons = {}
    last_success_production = None
    for r in runs:
        if r.get("status") in ("complete", "partial") and last_success_production is None:
            last_success_production = r.get("finished_at")
        try:
            for it in store.run_items(r.get("prediction_run_id")):
                if it.get("status") == "blocked":
                    reason = (it.get("reason") or "unknown")[:80]
                    blocked_reasons[reason] = blocked_reasons.get(reason, 0) + 1
        except Exception:
            pass

    # 失败事件数 = run items 中 blocked + failed 的总和（事件本身只在成功时创建）
    def _failed_items():
        total = 0
        for r in runs:
            for it in store.run_items(r.get("prediction_run_id")):
                if it.get("status") in ("blocked", "failed"):
                    total += 1
        return total
    failed_or_blocked_items = _safe(errors, "failed_items", _failed_items, default="unavailable")

    # ---- last success timestamps ----
    last_success_label = _safe(
        errors, "last_label",
        lambda: max((l.get("updated_at") or l.get("created_at") or "" for l in labels
                     if l.get("label_status") == "mature"), default=None), default=None)
    last_oos = _safe(
        errors, "last_oos",
        lambda: (oos_repo.list_evaluations(symbol=symbol, include_fixtures=include_fixtures, limit=1) or [None])[0],
        default=None)
    last_oos_time = (last_oos or {}).get("created_at") if isinstance(last_oos, dict) else None

    return {
        "symbol": symbol,
        "prediction_runs": run_count,
        "prediction_events_total": len(events),
        "events_by_model": by_model,
        "events_by_horizon": by_horizon,
        "failed_or_blocked_items": failed_or_blocked_items,
        "blocked_reasons": blocked_reasons,
        "labels_total": len(labels),
        "labels_pending": label_pending,
        "labels_mature": label_mature,
        "labels_other": label_other,
        "oos_total": oos_total,
        "oos_eligible": oos_eligible,
        "oos_blocked": oos_blocked,
        "oos_rejected": oos_rejected,
        "last_success_production_at": last_success_production,
        "last_success_label_at": last_success_label,
        "last_oos_evaluation_at": last_oos_time,
        "query_errors": errors,
        "_schema": "increment14_production_status_v1",
    }
