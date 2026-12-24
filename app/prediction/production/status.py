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


# ===================== 增量33 · 逐模型生产状态矩阵（P1） =====================
_TARGET_MODELS = ("statistical_mc", "lightgbm", "xgboost", "arima", "garch", "hmm", "ensemble")
_MODEL_HAS_TRAINING = {"lightgbm": True, "xgboost": True, "ensemble": True}


def _calibration_validated(symbol, horizon, model_name, model_version, feature_version,
                           calibration_version):
    """复用 decision_service._resolve_calibration 判定校准是否「已验证且未过期」（与正式门禁一致）。"""
    try:
        from ..decision import decision_service as _ds
        ev = {"symbol": symbol, "horizon": horizon, "model_name": model_name,
              "model_version": model_version, "feature_version": feature_version,
              "calibration_version": calibration_version}
        r = _ds._resolve_calibration(ev, horizon) or {}
        st = r.get("calibration_status")
        return bool(st in ("split_conformal_oos_validated", "conformal_validated", "validated")
                    and not r.get("calibration_expired"))
    except Exception:  # noqa
        return False


def _model_eligibility(symbol, m, events, oos_recs, ar):
    """P1（本轮）：资格判定必须绑定完整一致身份——symbol+model_name+model_version+feature_version+
    calibration_version+horizon+model_artifact_id + 匹配的 strict-PIT 事件 + 对应 OOS ELIGIBLE + 校准通过。
    绝不把「同模型任意 PIT 事件」+「同模型任意 OOS 样本」拼接成资格（不得跨版本/跨周期/跨特征/跨制品借用）。"""
    reasons = []
    strict_events = [e for e in events
                     if e.get("model_name") == m and str(e.get("pit_status") or "") == "strict_pit_pass"]
    if not oos_recs:
        return {"eligible": False, "verdict": None, "reason": "no_oos_eligible",
                "bound": None, "reasons": ["no_oos_eligible_sample"]}
    for rec in oos_recs:
        sym = rec.get("symbol"); h = rec.get("horizon"); mv = rec.get("model_version")
        fv = rec.get("feature_version"); cv = rec.get("calibration_version"); aid = rec.get("model_artifact_id")
        try:
            art = ar.resolve_artifact_identity(model_name=m, model_version=mv,
                                               purpose="production", feature_version=fv)
        except Exception as e:  # noqa
            reasons.append("artifact_resolve_error(mv=%s:%s)" % (mv, type(e).__name__)); continue
        if art.get("status") == "AMBIGUOUS_ARTIFACT":
            reasons.append("artifact_ambiguous(mv=%s,fv=%s)" % (mv, fv)); continue
        if art.get("status") != "OK":
            reasons.append("artifact_%s(mv=%s,fv=%s)" % (art.get("status"), mv, fv)); continue
        resolved_aid = art.get("artifact_id")
        if not aid or str(aid) != str(resolved_aid):
            reasons.append("oos_artifact_mismatch(mv=%s)" % mv); continue
        match = None
        for e in strict_events:
            if (str(e.get("symbol")) == str(sym) and str(e.get("horizon")) == str(h)
                    and str(e.get("model_version")) == str(mv)
                    and str(e.get("feature_version")) == str(fv)
                    and str(e.get("calibration_version")) == str(cv)
                    and str(e.get("model_artifact_id")) == str(aid)):
                match = e; break
        if match is None:
            reasons.append("no_matching_strict_pit_event(mv=%s,h=%s)" % (mv, h)); continue
        if not _calibration_validated(sym, h, m, mv, fv, cv):
            reasons.append("calibration_not_validated(mv=%s,cv=%s)" % (mv, cv)); continue
        return {"eligible": True, "verdict": "PRODUCTION_ELIGIBLE", "reason": None,
                "bound": {"symbol": sym, "horizon": h, "model_version": mv, "feature_version": fv,
                          "calibration_version": cv, "model_artifact_id": aid,
                          "pit_event_id": match.get("prediction_event_id")}, "reasons": []}
    return {"eligible": False, "verdict": "INSUFFICIENT",
            "reason": (reasons[0] if reasons else "unbound"), "bound": None, "reasons": reasons[:20]}


def multi_model_status(symbol=None, include_fixtures=False):
    """§六 P1：逐模型真实生产状态矩阵。所有数值来自真实 SQLite 查询；缺失如实标注，绝不虚构。

    逐模型输出：研究实现/依赖可用/训练流程/生产制品状态/能否加载制品/真实事件数/前向
    Strict-PIT 状态/成熟标签(真值,非按模型)/OOS ELIGIBLE 数/校准状态/可用周期/裁决。
    裁决：NO_PRODUCTION_ARTIFACT / BLOCKED(无真实OOS) / INSUFFICIENT / PRODUCTION_ELIGIBLE。
    """
    from .. import prediction_events as pe
    from .. import phase1_store as ps
    from ..oos_evaluation import repository as oos_repo, schemas as oos
    from ..models import models_status as _models_status_fn
    from ..models import artifact_registry as _ar

    errors = []
    try:
        mstat = {m["key"]: m for m in _models_status_fn()}
    except Exception as e:  # noqa
        mstat = {}
        errors.append("models_status: %s" % type(e).__name__)

    events = _safe(errors, "events",
                   lambda: pe.list_prediction_events(symbol=symbol, limit=200000), default=[])
    if not isinstance(events, list):
        events = []
    mature_total = _safe(
        errors, "mature_labels",
        lambda: sum(1 for l in ps.list_multitarget_labels(symbol=symbol)
                    if l.get("label_status") == "mature"), default="unavailable")

    out = {"symbol": symbol, "mature_labels_total": mature_total, "models": {},
           "query_errors": errors, "_schema": "increment33_multi_model_status_v1",
           "note": "逐模型真实状态；无真实前向事件/成熟OOS的模型标 BLOCKED/INSUFFICIENT；"
                   "无生产制品标 NO_PRODUCTION_ARTIFACT；证据不足不虚构。"}
    for m in _TARGET_MODELS:
        info = mstat.get(m) or {}
        avail = bool(info.get("available"))
        mev = [e for e in events if (e.get("model_name") == m)]
        real_events = len(mev)
        horizons = sorted({str(e.get("horizon")) for e in mev if e.get("horizon")})
        pit_pass = any(str(e.get("pit_status") or "") == "strict_pit_pass" for e in mev)

        art = _safe(errors, "artifact:%s" % m,
                    lambda m=m: _ar.resolve_artifact_identity(model_name=m, purpose="production"),
                    default={})
        art_status = (art or {}).get("status") if isinstance(art, dict) else "unavailable"
        has_artifact = bool(isinstance(art, dict) and art.get("status") == "OK" and art.get("artifact_id"))

        mos = _safe(errors, "oos:%s" % m,
                    lambda m=m: oos_repo.list_evaluations(
                        symbol=symbol, model_name=m, eligibility_status=oos.ELIGIBLE,
                        include_fixtures=include_fixtures), default=[])
        if not isinstance(mos, list):
            mos = []
        oos_el = len(mos)

        research_impl = bool(info) and (m in _TARGET_MODELS)
        # P1（本轮）：资格必须绑定完整一致证据，不得用「任意 PIT 事件 + 任意 OOS 样本」拼接
        try:
            elig = _model_eligibility(symbol, m, events, mos, _ar)
        except Exception as e:  # noqa
            errors.append("elig:%s:%s" % (m, type(e).__name__))
            elig = {"eligible": False, "verdict": "BLOCKED", "reason": "elig_error",
                    "bound": None, "reasons": ["elig_error"]}
        if not has_artifact:
            if art_status == "AMBIGUOUS_ARTIFACT":
                verdict, vreason = "BLOCKED", "artifact_ambiguous"
            else:
                verdict, vreason = "NO_PRODUCTION_ARTIFACT", "artifact_not_found"
        elif elig.get("eligible"):
            verdict, vreason = "PRODUCTION_ELIGIBLE", None
        elif oos_el > 0:
            verdict, vreason = "INSUFFICIENT", elig.get("reason")
        else:
            verdict, vreason = "BLOCKED", (elig.get("reason") or "no_oos_eligible")

        out["models"][m] = {
            "research_implemented": research_impl,
            "dependency_available": avail,
            "training_pipeline": bool(_MODEL_HAS_TRAINING.get(m)),
            "production_artifact_status": (art_status or "NO_PRODUCTION_ARTIFACT"),
            "can_load_artifact": has_artifact,
            "real_events": real_events,
            "forward_pit": ("strict_pit_pass" if pit_pass
                            else ("NONE" if real_events == 0 else "no_strict_pit_pass")),
            "mature_labels": "n/a(标签为真值,非按模型统计)",
            "oos_eligible": oos_el,
            "calibration": ("validated" if elig.get("eligible") else "unvalidated_or_unknown"),
            "horizons": horizons,
            "verdict": verdict,
            "verdict_reason": vreason,
            "eligibility_reasons": (elig.get("reasons") or []),
            "eligible_binding": elig.get("bound"),
        }
    return out
