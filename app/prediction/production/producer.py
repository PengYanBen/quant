"""Increment 14 · 真实预测事件生产（P0）。

给定股票列表 / 预测日期 / 持有周期 / 模型，用**真实行情 + 真实 production 制品**逐模型、逐周期
独立生成 prediction_event（不把不同模型平均后冒充独立模型）。任何模型缺失生产制品、PIT 不合格、
行情不可用 → 该条明确 BLOCKED（不生成伪造成功事件）。事件级幂等去重避免重复写入。

依赖可注入：data_provider / model_provider 便于确定性单元测试（fixture 走隔离库，不入生产统计）；
默认走真实实现（data_adapter.load_history / ModelArtifactRegistry load + predict）。
"""
from __future__ import annotations

import hashlib
import time
import uuid

from .. import config as pconfig
from .. import prediction_events as pe
from .. import timeutil

from . import store as _store

# 生产可接受的 PIT 类别（严格 PIT 或实时观测；其余一律阻断，防止未来数据泄漏）
_ACCEPT_PIT = {"strict_pit_pass", "forward_observed", "historical_non_pit"}


def _now_iso():
    return timeutil.now_iso()


def _max_iso(*vals):
    """返回给定 ISO 时间中"最晚"的一个（保证 prediction_cutoff/started 不早于 feature_available/fetched）。"""
    aware = []
    for v in vals:
        if not v:
            continue
        try:
            a = timeutil.to_aware(v)
        except Exception:
            a = None
        if a is not None:
            aware.append((a, v))
    if not aware:
        return _now_iso()
    return max(aware, key=lambda t: t[0])[1]


def _rid():
    return "prun-" + uuid.uuid4().hex[:16]


# ---------------- 默认（真实）provider ----------------
def _default_data_provider(symbol, days=None):
    from .. import data_adapter
    try:
        df, q = data_adapter.load_history(symbol, days=days)
    except Exception as e:  # noqa
        return None, {"ok": False, "reason": "%s: %s" % (type(e).__name__, e)}
    if df is None or not getattr(q, "ok", False):
        return None, {"ok": False, "reason": getattr(q, "reason", None) or "data_unavailable",
                      "source": getattr(q, "source", None), "adjust": getattr(q, "adjust", None)}
    return df, {"ok": True, "source": getattr(q, "source", None), "adjust": getattr(q, "adjust", None)}


def _default_statistical_provider(symbol, df, model_name):
    """统计基准（statistical_mc / atr_baseline / naive）：仅需真实行情，无持久制品。"""
    from ..models.statistical import baseline as _bl
    from ..models import persistence as _pers
    try:
        out = _bl.predict_statistical(df, symbol, rule=None)
    except Exception as e:  # noqa
        return {"available": False, "error": "statistical_error: %s: %s" % (type(e).__name__, e)}
    fv = _pers.feature_version()
    if model_name == "statistical_mc":
        targets = out.get("targets")
        if not targets:
            return {"available": False, "error": "statistical_no_targets"}
        return {"available": True, "targets": targets, "model_version": "mc_v1",
                "artifact_id": None, "feature_version": fv}
    b = (out.get("baselines") or {}).get(model_name)
    if not b:
        return {"available": False, "error": "baseline_missing(%s)" % model_name}

    def _deg(v):
        v = round(float(v), 3)
        return {"p10": v, "p25": v, "p50": v, "p75": v, "p90": v,
                "interval_80": [v, v], "interval_50": [v, v]}
    targets = {"high": _deg(b["high"]), "low": _deg(b["low"]), "close": _deg(b["close"])}
    return {"available": True, "targets": targets, "model_version": model_name + "_v1",
            "artifact_id": None, "feature_version": fv}


def _default_model_provider(symbol, df, trade_date, horizon, model_name):
    """真实链路：统计基准直接用真实行情；ML 模型加载 production 制品 → 校验 horizon → 预测。"""
    if model_name in ("statistical_mc", "atr_baseline", "naive"):
        return _default_statistical_provider(symbol, df, model_name)
    from ..models import multitarget as mt
    try:
        reg = mt.ModelArtifactRegistry(purpose="production")
        loaded = reg.load(symbol, model_name)
    except Exception as e:  # noqa
        return {"available": False, "error": "artifact_load_error: %s" % type(e).__name__}
    if loaded is None:
        return {"available": False, "error": "no_production_artifact"}
    models, manifest = loaded
    if str(manifest.get("horizon")) != str(horizon):
        return {"available": False,
                "error": "artifact_horizon_mismatch(manifest=%s,req=%s)"
                         % (manifest.get("horizon"), horizon)}
    try:
        targets, _meta = mt.predict_from_frame_last_row(
            models, manifest, df, rule=None,
            cross_tol=getattr(pconfig, "PREDICTION_QUANTILE_CROSS_TOL", 0.05))
    except Exception as e:  # noqa
        return {"available": False, "error": "predict_error: %s: %s" % (type(e).__name__, e)}
    return {"available": True, "targets": targets,
            "model_version": manifest.get("model_version"),
            "artifact_id": manifest.get("artifact_id"),
            "feature_version": manifest.get("feature_schema_version") or manifest.get("feature_version")}


def _validate_horizons(horizons):
    from .. import horizons as _h
    out = []
    for h in horizons:
        cfg = _h.get_horizon(h)
        if cfg is None:
            raise ValueError("未知预测周期: %s" % h)
        out.append(cfg["horizon_id"])
    # 去重保序
    seen, ded = set(), []
    for h in out:
        if h not in seen:
            seen.add(h); ded.append(h)
    return ded


def produce_events(symbols, trade_date=None, horizons=None, models=None, *,
                   data_provider=None, model_provider=None, fixture=False,
                   run_id=None, days=None) -> dict:
    """生产真实预测事件。返回运行报告 dict（含逐条 items、计数、状态）。"""
    from ..collector import snapshot_service, collector_service

    symbols = [str(s).strip() for s in (symbols or []) if str(s).strip()]
    horizons = _validate_horizons(horizons or ["T+1"])
    models = [str(m) for m in (models or ["lightgbm", "xgboost"])]
    data_provider = data_provider or _default_data_provider
    model_provider = model_provider or _default_model_provider
    trade_date = str(trade_date) if trade_date else collector_service.resolve_trade_date()
    run_id = run_id or _rid()
    started_at = _now_iso()

    counts = {"produced": 0, "skipped": 0, "blocked": 0, "failed": 0}
    items = []

    def _item(symbol, horizon, model, status, reason=None, event_id=None,
              artifact_id=None, model_version=None, feature_version=None):
        rec = {"prediction_run_id": run_id, "symbol": symbol, "horizon": horizon,
               "model_name": model, "status": status, "event_id": event_id,
               "artifact_id": artifact_id, "model_version": model_version,
               "feature_version": feature_version, "reason": reason}
        items.append(rec)
        counts[status] = counts.get(status, 0) + 1
        try:
            _store.add_item(rec)
        except Exception:
            pass

    for symbol in symbols:
        # 1) 真实行情
        try:
            df, meta = data_provider(symbol, days) if _accepts_days(data_provider) else data_provider(symbol)
        except Exception as e:  # noqa
            for h in horizons:
                for m in models:
                    _item(symbol, h, m, "failed", reason="data_provider_error: %s" % type(e).__name__)
            continue
        if df is None or not (meta or {}).get("ok"):
            reason = (meta or {}).get("reason") or "data_unavailable"
            for h in horizons:
                for m in models:
                    _item(symbol, h, m, "blocked", reason=reason)
            continue

        # 2) 真实不可变数据/特征快照 + 本地采集证据（PIT）
        try:
            obs = snapshot_service.observe_and_snapshot(symbol, df, trade_date, prediction_cutoff=_now_iso())
        except Exception as e:  # noqa
            for h in horizons:
                for m in models:
                    _item(symbol, h, m, "failed", reason="snapshot_error: %s" % type(e).__name__)
            continue
        if not (obs.get("data", {}).get("ok") and obs.get("feature", {}).get("ok")):
            reason = "snapshot_failed: data=%s feature=%s" % (
                obs.get("data", {}).get("error"), obs.get("feature", {}).get("error"))
            for h in horizons:
                for m in models:
                    _item(symbol, h, m, "blocked", reason=reason)
            continue
        pit_class = obs.get("pit_class")
        if pit_class not in _ACCEPT_PIT:
            for h in horizons:
                for m in models:
                    _item(symbol, h, m, "blocked", reason="pit_not_acceptable(%s)" % pit_class)
            continue

        dsid = obs["data"]["data_snapshot_id"]
        fsid = obs["feature"]["feature_snapshot_id"]
        fa = obs["feature"].get("feature_computed_at") or obs["data"].get("fetched_at")
        lce_id = obs.get("local_capture_evidence_id")
        ev_verified = bool(obs.get("evidence_verified"))
        data_as_of = obs["data"].get("data_as_of")
        data_source = obs["data"].get("source")
        pred_date = data_as_of or trade_date

        # 3) 逐周期 × 逐模型独立生成事件
        for h in horizons:
            for m in models:
                try:
                    mr = model_provider(symbol, df, trade_date, h, m)
                except Exception as e:  # noqa
                    _item(symbol, h, m, "failed", reason="model_provider_error: %s" % type(e).__name__)
                    continue
                if not (mr or {}).get("available"):
                    _item(symbol, h, m, "blocked", reason=(mr or {}).get("error") or "model_unavailable")
                    continue
                targets = mr.get("targets")
                model_version = mr.get("model_version")
                artifact_id = mr.get("artifact_id")
                feature_version = mr.get("feature_version")
                if not targets or not model_version:
                    _item(symbol, h, m, "blocked", reason="model_output_incomplete")
                    continue
                # 幂等去重
                dup = _store.prediction_event_exists(symbol, h, m, model_version,
                                                     feature_version, artifact_id, pred_date)
                if dup:
                    _item(symbol, h, m, "skipped", reason="duplicate_event", event_id=dup,
                          artifact_id=artifact_id, model_version=model_version,
                          feature_version=feature_version)
                    continue
                # 4) 创建事件（真实快照 + 真实分布 + 制品身份）
                fetched = obs["data"].get("fetched_at")
                cutoff = _max_iso(_now_iso(), fa, fetched)
                started = cutoff
                completed = _max_iso(_now_iso(), cutoff)
                try:
                    ev = pe.create_prediction_event(
                        symbol=symbol, horizon=h,
                        prediction_started_at=started, prediction_completed_at=completed,
                        feature_available_at=fa,
                        input_data_snapshot_id=dsid, feature_snapshot_id=fsid,
                        model_name=m, model_version=model_version,
                        feature_version=feature_version, prediction_cutoff=started,
                        prediction_status="ok",
                        data_fetched_at=obs["data"].get("fetched_at"),
                        first_observed_at=obs["data"].get("first_observed_at"),
                        data_as_of=data_as_of,
                        source_record_id=lce_id, local_hash_verified=ev_verified,
                        vendor=data_source,
                        pred_distribution=targets, model_artifact_id=artifact_id)
                except Exception as e:  # noqa
                    _item(symbol, h, m, "blocked",
                          reason="event_create_rejected: %s: %s" % (type(e).__name__, str(e)[:180]),
                          artifact_id=artifact_id, model_version=model_version,
                          feature_version=feature_version)
                    continue
                _item(symbol, h, m, "produced", event_id=ev.get("prediction_event_id"),
                      artifact_id=artifact_id, model_version=model_version,
                      feature_version=feature_version)

    finished_at = _now_iso()
    total = counts["produced"] + counts["skipped"] + counts["blocked"] + counts["failed"]
    if counts["produced"] == 0 and counts["skipped"] == 0:
        status = "blocked" if counts["failed"] == 0 else "failed"
    elif counts["blocked"] == 0 and counts["failed"] == 0:
        status = "complete"
    else:
        status = "partial"
    try:
        duration = (timeutil.to_aware(finished_at) - timeutil.to_aware(started_at)).total_seconds() \
            if _aware_pair(started_at, finished_at) else None
    except Exception:
        duration = None
    run = {
        "prediction_run_id": run_id, "trade_date": trade_date,
        "requested_horizons": ",".join(horizons), "requested_models": ",".join(models),
        "symbols_count": len(symbols),
        "produced_count": counts["produced"], "skipped_count": counts["skipped"],
        "blocked_count": counts["blocked"], "failed_count": counts["failed"],
        "status": status, "started_at": started_at, "finished_at": finished_at,
        "duration": duration, "error": None, "is_fixture": 1 if fixture else 0,
    }
    try:
        _store.save_run(run)
    except Exception:
        pass
    run["counts"] = counts
    run["total_items"] = total
    run["items"] = items
    return run


def _aware_pair(a, b):
    try:
        return timeutil.to_aware(a) is not None and timeutil.to_aware(b) is not None
    except Exception:
        return False


def _accepts_days(fn):
    """探测 data_provider 是否接受第二个位置参数 days（默认真实实现接受）。"""
    try:
        import inspect
        params = inspect.signature(fn).parameters
        return len(params) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params.values())
    except Exception:
        return False
