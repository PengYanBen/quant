"""Increment 14·15 · 真实预测事件生产（P0）。

给定股票列表 / 预测日期 / 持有周期 / 模型，用**真实行情 + 真实 production 制品**逐模型、逐周期
独立生成 prediction_event（不把不同模型平均后冒充独立模型）。任何模型缺失生产制品、PIT 不合格、
行情不可用 → 该条明确 BLOCKED（不生成伪造成功事件）。事件级幂等去重避免重复写入。

增量15：
- §三 多周期修复：统计基准按 horizon 的交易日数做对应周期真实计算（T+1 单步 / T+N 多步路径模拟），
  绝不把 T+1 分布复用到 T+3/T+5；model_version 编码 algorithm_version+horizon。
- §四 PIT 用途隔离：usage_purpose 由 create_prediction_event 依据真实 PIT 计算（STRICT_PRODUCTION /
  FORWARD_OBSERVED / HISTORICAL_REPLAY），历史非严格事件不进入正式生产决策。
- §七：去重改为「预查 + DB 原子 claim」避免并发重复；运行记录/逐条写入失败**可见**（persist_errors），不静默。
"""
from __future__ import annotations

import math
import time
import uuid

from .. import config as pconfig
from .. import prediction_events as pe
from .. import timeutil

from . import store as _store

# 生产可接受的 PIT 类别（严格/前向/历史回看均可**生成事件**，但用途分级不同，见 usage_purpose）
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


def _deg(v):
    v = round(float(v), 3)
    return {"p10": v, "p25": v, "p50": v, "p75": v, "p90": v,
            "interval_80": [v, v], "interval_50": [v, v]}


def _default_statistical_provider(symbol, df, model_name, horizon):
    """统计基准：按 horizon 交易日数做**对应周期真实计算**（T+1 单步 / T+N 多步路径模拟）。"""
    from ..models.statistical import baseline as _bl
    from ..models import persistence as _pers
    from .. import horizons as _hz
    cfg = _hz.get_horizon(horizon)
    if cfg is None:
        return {"available": False, "error": "unknown_horizon(%s)" % horizon}
    hdays = int(cfg.get("trading_days") or 1)
    fv = _pers.feature_version()
    if model_name in ("atr_baseline", "naive"):
        d = df.reset_index(drop=True)
        c = round(float(d["close"].iloc[-1]), 3)
        if model_name == "naive":
            tgt = {"high": _deg(c), "low": _deg(c), "close": _deg(c)}
            note = "naive: E[close_h]=close_0（随机游走退化分布），周期=h 交易日"
        else:
            atr = _bl._atr14(d); k = math.sqrt(max(1, hdays))
            hi = round(c + atr * k, 3); lo = round(c - atr * k, 3)
            tgt = {"high": _deg(hi), "low": _deg(lo), "close": _deg(c)}
            note = "atr_baseline: high/low=close±ATR14*sqrt(h)，周期=h 交易日"
        return {"available": True, "targets": tgt,
                "model_version": "%s_h%d" % (model_name, hdays),
                "algorithm_version": "%s_v1" % model_name, "method": "point_estimate_expand",
                "model_identity_type": "STATISTICAL_ALGORITHM",
                "artifact_id": None, "feature_version": fv, "horizon_days": hdays, "note": note}
    try:
        out = _bl.predict_statistical(df, symbol, rule=None, horizon_days=hdays)
    except Exception as e:  # noqa
        return {"available": False, "error": "statistical_error: %s: %s" % (type(e).__name__, e)}
    targets = out.get("targets")
    if not targets:
        return {"available": False, "error": "statistical_no_targets"}
    meta = out.get("meta") or {}
    algo = meta.get("algorithm_version", "mc_path_v2")
    return {"available": True, "targets": targets,
            "model_version": "%s_h%d" % (algo, hdays),
            "algorithm_version": algo, "method": meta.get("method"),
            "artifact_id": None, "feature_version": fv,
            "horizon_days": hdays, "seed": meta.get("seed"),
            "mc_sims": meta.get("mc_sims"), "code_hash": _bl.code_hash(),
            "model_identity_type": "STATISTICAL_ALGORITHM",
            "path": out.get("path"), "probabilities": out.get("probabilities")}


def _default_model_provider(symbol, df, trade_date, horizon, model_name):
    """真实链路：统计基准按 horizon 真实计算；ML 模型加载 production 制品 → 校验 horizon → 预测。"""
    if model_name in ("statistical_mc", "atr_baseline", "naive"):
        return _default_statistical_provider(symbol, df, model_name, horizon)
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
            "feature_version": manifest.get("feature_schema_version") or manifest.get("feature_version"),
            "horizon_days": int((trade_date and 0) or 0) or None}


def _validate_horizons(horizons):
    from .. import horizons as _h
    out = []
    for h in horizons:
        cfg = _h.get_horizon(h)
        if cfg is None:
            raise ValueError("未知预测周期: %s（不支持，明确拒绝）" % h)
        out.append(cfg["horizon_id"])
    seen, ded = set(), []
    for h in out:
        if h not in seen:
            seen.add(h); ded.append(h)
    return ded


def produce_events(symbols, trade_date=None, horizons=None, models=None, *,
                   data_provider=None, model_provider=None, fixture=False,
                   run_id=None, days=None) -> dict:
    """生产真实预测事件。返回运行报告 dict（含逐条 items、计数、状态、persist_errors）。"""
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
    persist_errors = []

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
        except Exception as e:  # noqa  §七：持久化失败必须可见，不静默
            persist_errors.append("add_item(%s/%s/%s): %s" % (symbol, horizon, model, type(e).__name__))

    for symbol in symbols:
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
                # 幂等：预查已有事件（含历史上其它入口创建的事件）
                dup = _store.prediction_event_exists(symbol, h, m, model_version,
                                                     feature_version, artifact_id, pred_date)
                if dup:
                    _item(symbol, h, m, "skipped", reason="duplicate_event", event_id=dup,
                          artifact_id=artifact_id, model_version=model_version,
                          feature_version=feature_version)
                    continue
                # §七 并发安全：DB 原子 claim（同一去重键仅一个生产者可继续）
                dedupe_key = _store.make_dedupe_key(symbol, h, m, model_version,
                                                    feature_version, artifact_id, pred_date)
                if not _store.claim_event(dedupe_key, run_id):
                    _item(symbol, h, m, "skipped", reason="duplicate_event_concurrent",
                          artifact_id=artifact_id, model_version=model_version,
                          feature_version=feature_version)
                    continue
                fetched = obs["data"].get("fetched_at")
                cutoff = _max_iso(_now_iso(), fa, fetched)
                started = cutoff
                completed = _max_iso(_now_iso(), cutoff)
                # P1-01：持久化路径分布 + 算法元数据（可从事件恢复终点分布与路径分布/算法版本/种子/模拟次数/数据快照）
                pred_path = mr.get("path")
                algo_metadata = {
                    "algorithm_version": (mr.get("algorithm_version") or model_version),
                    "model_version_full": model_version,
                    "method": mr.get("method"),
                    "model_identity_type": mr.get("model_identity_type"),
                    "horizon": h, "horizon_days": mr.get("horizon_days"),
                    "seed": mr.get("seed"), "mc_sims": mr.get("mc_sims"),
                    "code_hash": mr.get("code_hash"),
                    "input_data_snapshot_id": dsid, "data_as_of": data_as_of,
                    "feature_version": feature_version,
                }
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
                        pred_distribution=targets, model_artifact_id=artifact_id,
                        path_distribution=pred_path, algo_metadata=algo_metadata)
                except Exception as e:  # noqa
                    # P1-04：事件创建失败 → 释放 claim，允许后续任务重试（避免永久占坑）
                    try:
                        _store.release_claim(dedupe_key, run_id)
                    except Exception:
                        pass
                    _item(symbol, h, m, "blocked",
                          reason="event_create_rejected: %s: %s" % (type(e).__name__, str(e)[:180]),
                          artifact_id=artifact_id, model_version=model_version,
                          feature_version=feature_version)
                    continue
                try:
                    _store.set_event_id(dedupe_key, ev.get("prediction_event_id"))
                except Exception as e:  # noqa
                    persist_errors.append("set_event_id(%s): %s" % (dedupe_key[:12], type(e).__name__))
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
    # P1-05：明细持久化失败必须先于 save_run 汇总，降级运行总状态，避免"明细缺失但状态 complete"
    item_persist_failures = [e for e in persist_errors if e.startswith("add_item") or e.startswith("set_event_id")]
    error_msg = None
    if item_persist_failures:
        if status == "complete":
            status = "partial"
        error_msg = "detail_persist_failed:count=%d;%s" % (len(item_persist_failures), item_persist_failures[0][:120])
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
        "duration": duration, "error": error_msg, "is_fixture": 1 if fixture else 0,
    }
    try:
        _store.save_run(run)
    except Exception as e:  # noqa  §七/P1-05：运行记录持久化失败可见
        persist_errors.append("save_run: %s: %s" % (type(e).__name__, str(e)[:120]))
        run["error"] = "run_persist_failed"
        if run["status"] in ("complete", "partial"):
            run["status"] = "failed"
    run["counts"] = counts
    run["total_items"] = total
    run["items"] = items
    run["persist_errors"] = persist_errors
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
