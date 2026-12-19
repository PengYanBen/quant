"""真实 OOS 生产闭环（增量13.9 收尾）。

把「真实预测事件 + 成熟真实标签」经服务器端 fail-closed 评估转成 OOS 证据，再由 ELIGIBLE
样本的共形残差计算校准证据，从而打通 预测 → OOS → 校准 → 决策 的证据链。

- run_oos_evaluation()：枚举成熟标签与预测事件，按 (symbol, horizon, anchor_date==event.data_as_of)
  匹配，逐对调用 evaluation_service.evaluate 生成 OOS 记录（validator 全程 fail-closed）。
- build_calibration()：读取某 (model, version, horizon) 的 ELIGIBLE OOS 记录，用 split-conformal
  计算 qhat 与覆盖率；样本/覆盖达标 → 登记校准证据；否则 INSUFFICIENT（绝不伪造）。

注意：本模块只处理**已在库中的真实**预测事件与成熟标签；无真实数据时如实返回 0/BLOCKED，
绝不用合成数据冒充真实预测结果。
"""
from __future__ import annotations

import json

from .. import config as pconfig
from .. import prediction_events as pe
from .. import phase1_store as ps
from ..calibration import conformal, store as cal_store
from . import repository, evaluation_service, schemas


def _norm_horizon(h):
    return str(h or "").replace(" ", "+").upper()


def _date10(x):
    return str(x)[:10] if x else None


def _resolve_artifact_id(model_name, model_version):
    """从可信制品注册表按 model_name+model_version 找到 production 制品 artifact_id。"""
    try:
        from ..models import artifact_registry as ar
        rec = ar.find_artifact_by_model(model_name=model_name, model_version=model_version,
                                        purpose="production")
        return (rec or {}).get("artifact_id")
    except Exception:
        return None


def run_oos_evaluation(symbol=None, horizon=None, limit=5000, include_fixtures=False):
    """真实 OOS 评估闭环：真实成熟标签 + 预测事件 → OOS 记录。返回汇总（含逐条结果）。"""
    horizon = _norm_horizon(horizon) if horizon else None
    labels = ps.list_multitarget_labels(symbol=symbol, horizon=horizon, status="mature", limit=limit)
    events = pe.list_prediction_events(symbol=symbol, horizon=horizon, limit=limit)
    idx = {}
    for ev in events:
        key = (str(ev.get("symbol")), _norm_horizon(ev.get("horizon")), _date10(ev.get("data_as_of")))
        idx.setdefault(key, []).append(ev)
    summary = {"labels_considered": len(labels), "events_considered": len(events),
               "matched": 0, "evaluated": 0, "eligible": 0, "blocked": 0, "rejected": 0, "records": []}
    for lb in labels:
        key = (str(lb.get("symbol")), _norm_horizon(lb.get("horizon")), _date10(lb.get("anchor_date")))
        cand = idx.get(key) or []
        if not cand:
            continue
        summary["matched"] += 1
        ev = cand[0]
        mi = {"model_name": ev.get("model_name"), "model_version": ev.get("model_version"),
              "feature_version": ev.get("feature_version")}
        aid = _resolve_artifact_id(ev.get("model_name"), ev.get("model_version"))
        try:
            rec = evaluation_service.evaluate(
                ev.get("prediction_event_id"), lb.get("label_id"),
                expected_symbol=lb.get("symbol"), expected_horizon=lb.get("horizon"),
                model_info=mi, artifact_id=aid, fixture_mode=include_fixtures)
        except Exception as e:  # noqa
            summary["rejected"] += 1
            summary["records"].append({"label_id": lb.get("label_id"),
                                       "error": "%s:%s" % (type(e).__name__, str(e)[:120])})
            continue
        summary["evaluated"] += 1
        st = rec.get("eligibility_status")
        if st == schemas.ELIGIBLE:
            summary["eligible"] += 1
        elif st == schemas.BLOCKED:
            summary["blocked"] += 1
        elif st == schemas.REJECTED:
            summary["rejected"] += 1
        summary["records"].append({"label_id": lb.get("label_id"),
                                   "event_id": ev.get("prediction_event_id"),
                                   "eligibility_status": st,
                                   "evaluation_id": rec.get("evaluation_id"),
                                   "artifact_id": aid})
    return summary


def _records_for_group(symbol, horizon, model_name, model_version, feature_version=None,
                       calibration_version=None, include_fixtures=False):
    return repository.list_evaluations(
        symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
        feature_version=feature_version, calibration_version=calibration_version,
        eligibility_status=schemas.ELIGIBLE, include_fixtures=include_fixtures)


def build_calibration(symbol, horizon, model_name, model_version, feature_version=None,
                      calibration_version=None, alpha=None, min_samples=None, include_fixtures=False):
    """由真实 ELIGIBLE OOS 残差构建 split-conformal 校准证据（达标才登记，否则 INSUFFICIENT）。"""
    horizon = _norm_horizon(horizon)
    alpha = float(alpha) if alpha is not None else float(getattr(pconfig, "PREDICTION_CALIBRATION_ALPHA", 0.20))
    min_samples = (int(min_samples) if min_samples is not None
                   else int(getattr(pconfig, "PREDICTION_CALIBRATION_MIN_SAMPLES", 20)))
    recs = _records_for_group(symbol, horizon, model_name, model_version, feature_version=feature_version,
                              calibration_version=calibration_version, include_fixtures=include_fixtures)
    per_target = {t: [] for t in ("high", "low", "close")}
    dates = []
    for r in recs:
        try:
            dist = json.loads(r.get("prediction_distribution_json") or "{}")
            act = json.loads(r.get("actual_ohlc_json") or "{}")
        except Exception:
            continue
        for t in ("high", "low", "close"):
            qd = dist.get(t) or {}
            a = act.get(t)
            if a is not None and qd.get("p10") is not None and qd.get("p90") is not None:
                try:
                    per_target[t].append((float(a), float(qd["p10"]), float(qd["p90"])))
                except Exception:
                    continue
        if r.get("sample_date"):
            dates.append(str(r.get("sample_date")))
    primary = per_target["close"] or per_target["high"] or per_target["low"]
    n = len(primary)
    if n < min_samples:
        return {"status": "INSUFFICIENT", "reason": "insufficient_samples(%d<%d)" % (n, min_samples),
                "sample_count": n, "min_samples": min_samples}
    qhat_by_target, covs = {}, []
    for t in ("high", "low", "close"):
        rt = per_target[t]
        if len(rt) < min_samples:
            continue
        q = conformal.conformal_qhat(rt, alpha=alpha)
        if q is None:
            continue
        qhat_by_target[t] = q
        cov = conformal.calibrate_coverage(rt, q)
        if cov:
            covs.append(cov)
    if not qhat_by_target or not covs:
        return {"status": "INSUFFICIENT", "reason": "no_calibratable_targets", "sample_count": n,
                "min_samples": min_samples}
    calibrated_cov = round(sum(c["calibrated_coverage"] for c in covs) / len(covs), 4)
    nominal_cov = round(sum(c["nominal_coverage"] for c in covs) / len(covs), 4)
    dates.sort()
    period = ("%s~%s" % (dates[0], dates[-1])) if dates else None
    if calibrated_cov + 1e-9 < (1.0 - alpha):
        return {"status": "INSUFFICIENT",
                "reason": "coverage_below_target(%.4f<%.4f)" % (calibrated_cov, 1.0 - alpha),
                "sample_count": n, "calibrated_coverage": calibrated_cov, "nominal_coverage": nominal_cov}
    ev = cal_store.register_evidence({
        "model_name": model_name, "model_version": model_version, "feature_version": feature_version,
        "horizon": horizon, "calibration_version": calibration_version, "method": "split_conformal",
        "alpha": alpha, "nominal_coverage": nominal_cov, "calibrated_coverage": calibrated_cov,
        "sample_count": n, "sample_period": period, "qhat_json": qhat_by_target, "status": "validated"})
    return {"status": "OK", "evidence": ev, "sample_count": n, "calibrated_coverage": calibrated_cov,
            "nominal_coverage": nominal_cov, "alpha": alpha, "period": period, "qhat": qhat_by_target}
