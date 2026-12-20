"""真实 OOS 生产闭环 — Increment 13.9c 加固。

P0-03：run_oos_evaluation 遍历**所有**匹配的预测事件（同一 symbol/horizon/anchor 下可能有多模型事件），
       每个 prediction_event_id 独立评价、独立绑定身份；一个模型失败不影响其他；幂等。
P0-01：build_calibration 采用**时间隔离**：按 sample_date 升序切分「校准集/验证集」——
       校准集只算 qhat，独立验证集检验覆盖率/区间宽度/有效样本量；样本不足→INSUFFICIENT；
       记录 calibration_sample_ids / validation_sample_ids / 期间 / method_version；禁止随机打乱。

只处理**已在库中的真实**预测事件与成熟标签；无真实数据如实返回 0/BLOCKED，绝不合成冒充。
"""
from __future__ import annotations

import json
import math

from .. import config as pconfig
from .. import prediction_events as pe
from .. import phase1_store as ps
from ..calibration import conformal, store as cal_store
from . import repository, evaluation_service, schemas


def _norm_horizon(h):
    return str(h or "").replace(" ", "+").upper()


def _date10(x):
    return str(x)[:10] if x else None


def _resolve_artifact_id(model_name, model_version, feature_version=None, event=None):
    try:
        from ..models import artifact_registry as ar
        # 13.9e P0-01：统一身份校验（存在性 + 身份一致 + production），不一致→None（下游 BLOCK）
        res = ar.resolve_and_validate_event_artifact(event, model_name=model_name,
                                                     model_version=model_version, feature_version=feature_version)
        return res.get("artifact_id") if res.get("status") == "OK" else None
    except Exception:
        return None


# ============================================================
# P0-03：多模型事件全部进入 OOS 评价
# ============================================================
def _evaluate_one(summary, ev, lb, include_fixtures):
    mi = {"model_name": ev.get("model_name"), "model_version": ev.get("model_version"),
          "feature_version": ev.get("feature_version"),
          "model_identity_type": pe.get_event_identity_type(ev)}
    _algo = pe.get_event_algo_meta(ev) or {}
    if mi["model_identity_type"] == "STATISTICAL_ALGORITHM":
        mi["algorithm_version"] = _algo.get("algorithm_version") or ev.get("model_version")
        mi["artifact_purpose"] = "production"
    aid = _resolve_artifact_id(ev.get("model_name"), ev.get("model_version"), ev.get("feature_version"), ev)
    out = {"label_id": lb.get("label_id"), "event_id": ev.get("prediction_event_id"),
           "model_name": ev.get("model_name"), "model_version": ev.get("model_version"),
           "feature_version": ev.get("feature_version"), "artifact_id": aid}
    mk = "%s@%s" % (ev.get("model_name"), ev.get("model_version"))
    bm = summary["by_model"].setdefault(mk, {"evaluated": 0, "eligible": 0, "blocked": 0, "rejected": 0})
    try:
        rec = evaluation_service.evaluate(
            ev.get("prediction_event_id"), lb.get("label_id"),
            expected_symbol=lb.get("symbol"), expected_horizon=lb.get("horizon"),
            model_info=mi, artifact_id=aid, fixture_mode=include_fixtures)
    except Exception as e:  # noqa  单个模型失败不影响其他
        summary["rejected"] += 1
        bm["rejected"] += 1
        out["eligibility_status"] = "ERROR"
        out["error"] = "%s:%s" % (type(e).__name__, str(e)[:120])
        summary["records"].append(out)
        return
    summary["evaluated"] += 1
    bm["evaluated"] += 1
    st = rec.get("eligibility_status")
    if st == schemas.ELIGIBLE:
        summary["eligible"] += 1; bm["eligible"] += 1
    elif st == schemas.BLOCKED:
        summary["blocked"] += 1; bm["blocked"] += 1
    elif st == schemas.REJECTED:
        summary["rejected"] += 1; bm["rejected"] += 1
    out["eligibility_status"] = st
    out["evaluation_id"] = rec.get("evaluation_id")
    summary["records"].append(out)


def run_oos_evaluation(symbol=None, horizon=None, limit=5000, include_fixtures=False):
    """真实 OOS 评估闭环：遍历所有匹配预测事件（每模型独立评价，幂等，互不影响）。"""
    horizon = _norm_horizon(horizon) if horizon else None
    labels = ps.list_multitarget_labels(symbol=symbol, horizon=horizon, status="mature", limit=limit)
    events = pe.list_prediction_events(symbol=symbol, horizon=horizon, limit=limit)
    idx = {}
    for ev in events:
        key = (str(ev.get("symbol")), _norm_horizon(ev.get("horizon")), _date10(ev.get("data_as_of")))
        idx.setdefault(key, []).append(ev)
    summary = {"labels_considered": len(labels), "events_considered": len(events),
               "matched": 0, "evaluated": 0, "eligible": 0, "blocked": 0, "rejected": 0,
               "by_model": {}, "records": []}
    for lb in labels:
        key = (str(lb.get("symbol")), _norm_horizon(lb.get("horizon")), _date10(lb.get("anchor_date")))
        cand = idx.get(key) or []
        if not cand:
            continue
        summary["matched"] += 1
        for ev in cand:                      # P0-03：遍历全部模型事件，不再 cand[0]
            _evaluate_one(summary, ev, lb, include_fixtures)
    return summary


# ============================================================
# P0-01：时间隔离的校准/验证
# ============================================================
def _records_for_group(symbol, horizon, model_name, model_version, feature_version=None,
                       calibration_version=None, artifact_id=None, include_fixtures=False):
    return repository.list_evaluations(
        symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
        feature_version=feature_version, calibration_version=calibration_version,
        model_artifact_id=artifact_id,
        eligibility_status=schemas.ELIGIBLE, include_fixtures=include_fixtures)


def _pair_records(recs):
    """解析每条 OOS 记录为 (sample_date, eval_id, per_target{a:(actual,p10,p90)})，按时间升序。"""
    out = []
    for r in recs:
        try:
            dist = json.loads(r.get("prediction_distribution_json") or "{}")
            act = json.loads(r.get("actual_ohlc_json") or "{}")
        except Exception:
            continue
        per, ok = {}, False
        for t in ("high", "low", "close"):
            qd = dist.get(t) or {}
            a = act.get(t)
            if a is not None and qd.get("p10") is not None and qd.get("p90") is not None:
                try:
                    per[t] = (float(a), float(qd["p10"]), float(qd["p90"]))
                    ok = True
                except Exception:
                    pass
        if not ok:
            continue
        out.append({"sample_date": str(r.get("sample_date") or r.get("label_date") or ""),
                    "evaluation_id": r.get("evaluation_id"), "label_id": r.get("label_id"),
                    "per_target": per})
    # 时间升序稳定排序（禁止随机打乱时间序列）
    out.sort(key=lambda x: (x["sample_date"], str(x["evaluation_id"])))
    return out


def build_calibration(symbol, horizon, model_name, model_version, feature_version=None,
                      calibration_version=None, alpha=None, min_samples=None, include_fixtures=False):
    """时间隔离的 split-conformal 校准：校准集算 qhat，独立验证集检验；达标才登记 validated。"""
    horizon = _norm_horizon(horizon)
    if not feature_version:  # P0-01：校准身份必须绑定 feature_version，缺失 fail-closed
        return {"status": "INSUFFICIENT", "reason": "feature_version_required_for_calibration_identity"}
    alpha = float(alpha) if alpha is not None else float(getattr(pconfig, "PREDICTION_CALIBRATION_ALPHA", 0.20))
    min_samples = (int(min_samples) if min_samples is not None
                   else int(getattr(pconfig, "PREDICTION_CALIBRATION_MIN_SAMPLES", 20)))
    split_ratio = float(getattr(pconfig, "PREDICTION_CALIBRATION_SPLIT_RATIO", 0.7) or 0.7)
    # 13.9g P1-03：先唯一解析 production artifact_id，再按 artifact_id 取样本（禁止跨制品校准）
    from ..models import artifact_registry as _ar
    _aid_res = _ar.resolve_artifact_identity(model_name, model_version=model_version,
                                             purpose=_ar.PRODUCTION_PURPOSE, feature_version=feature_version)
    if _aid_res.get("status") != "OK" or not _aid_res.get("artifact_id"):
        return {"status": "INSUFFICIENT",
                "reason": "artifact_identity_unresolved_for_calibration(%s)" % _aid_res.get("status")}
    aid = _aid_res["artifact_id"]
    recs = _records_for_group(symbol, horizon, model_name, model_version, feature_version=feature_version,
                              calibration_version=calibration_version, artifact_id=aid,
                              include_fixtures=include_fixtures)
    rows = _pair_records(recs)
    n = len(rows)
    n_calib = int(math.floor(n * split_ratio))
    calib, val = rows[:n_calib], rows[n_calib:]
    n_val = len(val)
    min_calib = min_samples
    min_val = max(5, int(math.ceil(min_samples * (1.0 - split_ratio))))
    if n_calib < min_calib or n_val < min_val:
        return {"status": "INSUFFICIENT",
                "reason": "insufficient_time_split(calib=%d/%d,val=%d/%d)" % (n_calib, min_calib, n_val, min_val),
                "calibration_sample_count": n_calib, "validation_sample_count": n_val}

    qhat_by_target, val_covs = {}, []
    for t in ("high", "low", "close"):
        calib_t = [rr["per_target"][t] for rr in calib if t in rr["per_target"]]
        val_t = [rr["per_target"][t] for rr in val if t in rr["per_target"]]
        if len(calib_t) < min_calib or len(val_t) < min_val:
            continue
        q = conformal.conformal_qhat(calib_t, alpha=alpha)     # qhat 仅来自校准集
        if q is None:
            continue
        cov = conformal.calibrate_coverage(val_t, q)           # 在独立验证集上检验
        if not cov:
            continue
        qhat_by_target[t] = q
        val_covs.append(cov)
    if not qhat_by_target or not val_covs:
        return {"status": "INSUFFICIENT", "reason": "no_calibratable_targets_after_split",
                "calibration_sample_count": n_calib, "validation_sample_count": n_val}

    val_cov = round(sum(c["calibrated_coverage"] for c in val_covs) / len(val_covs), 4)
    nominal_cov = round(sum(c["nominal_coverage"] for c in val_covs) / len(val_covs), 4)
    widths = [c["calibrated_width"] for c in val_covs if c.get("calibrated_width") is not None]
    val_width = round(sum(widths) / len(widths), 4) if widths else None
    if val_cov + 1e-9 < (1.0 - alpha):
        return {"status": "INSUFFICIENT",
                "reason": "validation_coverage_below_target(%.4f<%.4f)" % (val_cov, 1.0 - alpha),
                "calibration_sample_count": n_calib, "validation_sample_count": n_val,
                "validation_coverage": val_cov, "nominal_coverage": nominal_cov}

    calib_dates = sorted(x["sample_date"] for x in calib if x["sample_date"])
    val_dates = sorted(x["sample_date"] for x in val if x["sample_date"])
    calib_period = ("%s~%s" % (calib_dates[0], calib_dates[-1])) if calib_dates else None
    val_period = ("%s~%s" % (val_dates[0], val_dates[-1])) if val_dates else None
    # 13.9g P1-03：aid 已在取样本前唯一解析并绑定（见上），此处不再二次解析
    ev = cal_store.register_evidence({
        "symbol": symbol, "horizon": horizon, "model_name": model_name, "model_version": model_version,
        "artifact_id": aid, "feature_version": feature_version, "calibration_version": calibration_version,
        "method": "split_conformal_time_split", "method_version": "v2",
        "alpha": alpha, "nominal_coverage": nominal_cov, "calibrated_coverage": val_cov,
        "validation_coverage": val_cov,
        "sample_count": n_val, "calibration_sample_count": n_calib, "validation_sample_count": n_val,
        "sample_period": ("%s~%s" % (calib_dates[0] if calib_dates else "", val_dates[-1] if val_dates else "")) or None,
        "calibration_period": calib_period, "validation_period": val_period,
        "calibration_sample_ids": [x["evaluation_id"] for x in calib],
        "validation_sample_ids": [x["evaluation_id"] for x in val],
        "qhat_json": qhat_by_target, "status": "validated"})
    return {"status": "OK", "evidence": ev, "calibration_sample_count": n_calib,
            "validation_sample_count": n_val, "calibrated_coverage": val_cov, "nominal_coverage": nominal_cov,
            "validation_width": val_width, "alpha": alpha, "calibration_period": calib_period,
            "validation_period": val_period, "qhat": qhat_by_target, "artifact_id": aid}
