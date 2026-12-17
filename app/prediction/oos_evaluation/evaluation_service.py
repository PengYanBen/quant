"""增量13.8/13.9 · OOS 评估计算服务（P1-02：证据指纹 + 不可变/可重试）。

基于真实 prediction_event 的服务器端预测分布 vs 成熟标签的实际行情，计算：
- high/low/close MAE；P10/25/50/75/90 Pinball；80%/50% 覆盖率；80% 区间宽度；
- 路径 MAE/MFE（来自标签持有期路径，绝不用终点收益替代）；终点/参考/可执行收益严格分开。

P1-02：
- 每条记录计算 evidence_fingerprint（覆盖实际使用的预测分布/快照/标签内容/模型证据/计算版本）。
- 幂等键含 evidence_fingerprint + calculation_version：同证据幂等、证据变化→新记录、旧记录保留。
"""
from __future__ import annotations

import hashlib
import json

from .. import prediction_events as pe
from . import schemas, repository, validator

_QTILES = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))
_TARGETS = ("high", "low", "close")


def _pinball(actual, q_pred, q):
    d = actual - q_pred
    return max(q * d, (q - 1.0) * d)


def _metrics_from_distribution(dist, label):
    m = {}
    actual = {"high": label.get("target_high"),
              "low": label.get("target_low"),
              "close": label.get("target_close")}
    maes, pinballs = {}, {}
    for tgt in _TARGETS:
        qd = (dist or {}).get(tgt) or {}
        a = actual.get(tgt)
        if a is None or qd.get("p50") is None:
            maes[tgt] = None
            pinballs[tgt] = None
            continue
        a = float(a)
        maes[tgt] = round(abs(float(qd["p50"]) - a), 6)
        pinballs[tgt] = {k: round(_pinball(a, float(qd[k]), q), 6)
                         for k, q in _QTILES if qd.get(k) is not None}
    # P1-04：high / low / close 覆盖率与区间宽度**独立统计**（low=买入/下行风险，high=止盈，close=周期终值）。
    def _cov(qd, a, lo_k, hi_k):
        lo, hi = qd.get(lo_k), qd.get(hi_k)
        if a is None or lo is None or hi is None:
            return None
        return 1.0 if float(lo) <= float(a) <= float(hi) else 0.0

    per = {}
    for tgt in _TARGETS:
        qd = (dist or {}).get(tgt) or {}
        a = actual.get(tgt)
        a = float(a) if a is not None else None
        w80 = (float(qd["p90"]) - float(qd["p10"])) \
            if (qd.get("p10") is not None and qd.get("p90") is not None) else None
        per[tgt] = {"c80": _cov(qd, a, "p10", "p90"), "c50": _cov(qd, a, "p25", "p75"), "w80": w80}

    m["high_mae"] = maes["high"]
    m["low_mae"] = maes["low"]
    m["close_mae"] = maes["close"]
    m["high_pinball_json"] = json.dumps(pinballs["high"]) if pinballs["high"] else None
    m["low_pinball_json"] = json.dumps(pinballs["low"]) if pinballs["low"] else None
    m["close_pinball_json"] = json.dumps(pinballs["close"]) if pinballs["close"] else None
    # 独立指标（P1-04）：决策逻辑应使用这些字段
    for tgt in _TARGETS:
        m["%s_coverage_80" % tgt] = per[tgt]["c80"]
        m["%s_coverage_50" % tgt] = per[tgt]["c50"]
        m["%s_interval_width_80" % tgt] = (round(per[tgt]["w80"], 6)
                                           if per[tgt]["w80"] is not None else None)
    # 兼容旧字段（三目标等权平均；仅向后兼容，不再用于新的独立决策）
    _c80 = [per[t]["c80"] for t in _TARGETS if per[t]["c80"] is not None]
    _c50 = [per[t]["c50"] for t in _TARGETS if per[t]["c50"] is not None]
    _w80 = [per[t]["w80"] for t in _TARGETS if per[t]["w80"] is not None]
    m["coverage_80"] = round(sum(_c80) / len(_c80), 4) if _c80 else None
    m["coverage_50"] = round(sum(_c50) / len(_c50), 4) if _c50 else None
    m["interval_width_80"] = round(sum(_w80) / len(_w80), 6) if _w80 else None

    # 路径指标严格来自标签路径（endpoint P10 != MAE；终点收益 != path MAE/MFE）
    pmin = label.get("path_min_return_from_entry")
    pmax = label.get("path_max_return_from_entry")
    m["path_min_return"] = pmin
    m["path_max_return"] = pmax
    # MAE = 最大不利变动（只取负向；pmin 为正说明无不利 → MAE=0，而不是把正收益当负风险）
    m["path_mae"] = (max(0.0, -float(pmin)) if pmin is not None else None)
    m["path_mfe"] = (max(0.0, float(pmax)) if pmax is not None else None)
    m["endpoint_return"] = label.get("target_return")
    m["reference_return"] = label.get("reference_return_from_anchor_close")
    m["executable_return"] = label.get("executable_return_from_next_open")
    return m


def _resolved_component_hashes(model_info):
    """P1-03：解析 Ensemble 各组件产物的 content hash，纳入指纹。"""
    comps = (model_info or {}).get("components")
    if not comps:
        return None
    ids = list(comps.values()) if isinstance(comps, dict) else list(comps)
    out = {}
    try:
        from .. import model_artifact_registry as _mar
        for cid in ids:
            a = _mar.get_artifact(cid)
            out[cid] = (a or {}).get("artifact_content_hash")
    except Exception:
        return None
    return out


def _evidence_fingerprint(prediction_event_id, event, label, model_info, calculation_version):
    parts = {
        "event_id": prediction_event_id,
        "pred_dist": event.get("pred_distribution_json"),
        "input_snap": event.get("input_data_snapshot_id"),
        "feature_snap": event.get("feature_snapshot_id"),
        "model_name": event.get("model_name"),
        "model_version": event.get("model_version"),
        "feature_version": event.get("feature_version"),
        "calibration_version": event.get("calibration_version"),
        "label_id": label.get("label_id"),
        "label_status": label.get("label_status"),
        "label_pdv": label.get("price_data_version"),
        "label_available_at": label.get("label_available_at"),
        "vendor_ev": label.get("vendor_evidence_id") or label.get("data_vintage_id"),
        "actual": [label.get("target_high"), label.get("target_low"), label.get("target_close")],
        "path": [label.get("path_min_return_from_entry"), label.get("path_max_return_from_entry")],
        "train_cutoff": (model_info or {}).get("training_cutoff"),
        "train_fp": (model_info or {}).get("training_dataset_fingerprint"),
        "purpose": (model_info or {}).get("artifact_purpose"),
        "model_artifact_id": (model_info or {}).get("model_artifact_id") or event.get("model_artifact_id"),
        "artifact_content_hash": (model_info or {}).get("artifact_content_hash"),
        "parameters_hash": (model_info or {}).get("parameters_hash"),
        "model_type": (model_info or {}).get("model_type"),
        "provenance_policy": (model_info or {}).get("provenance_policy"),
        "feature_schema_version": (model_info or {}).get("feature_schema_version") or event.get("feature_schema_version"),
        "component_artifact_ids": (model_info or {}).get("components"),
        "component_artifact_hashes": _resolved_component_hashes(model_info),
        "weights_hash": (model_info or {}).get("weights_hash"),
        "label_observed_at": label.get("label_observed_at"),
        "local_capture_ev": label.get("local_capture_evidence_id"),
        "provider": label.get("provider"),
        "vendor_content_hash": label.get("content_hash"),
        "vendor_published_at": label.get("vendor_published_at"),
        "local_capture_content_hash": label.get("content_hash"),
        "adjustment_version": label.get("adjustment_version"),
        "calc": calculation_version,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]


def evaluate(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
             model_info=None, evaluator_version=schemas.EVALUATOR_VERSION,
             calculation_version=schemas.CALCULATION_VERSION, fixture_mode=False):
    # 14.0b P0-01：正式评估强制服务端产物溯源；仅隔离 fixture 测试可用非正式模式。
    require_artifact_provenance = not fixture_mode
    v = validator.validate(prediction_event_id, label_id, expected_symbol=expected_symbol,
                           expected_horizon=expected_horizon,
                           model_info=(model_info if fixture_mode else None),
                           fixture_mode=fixture_mode,
                           require_artifact_provenance=require_artifact_provenance)
    event = v.get("event") or {}
    label = v.get("label") or {}
    mi = v.get("model_info") or {}

    # P1-02：证据指纹（同证据幂等；证据变化→新记录）
    fp = _evidence_fingerprint(prediction_event_id, event, label, mi, calculation_version)
    attempt = "att-" + hashlib.sha256((fp + "|" + str(evaluator_version)).encode("utf-8")).hexdigest()[:16]
    eid = repository.make_evaluation_id(prediction_event_id, label_id, evaluator_version, fp, calculation_version)

    rec = schemas.empty_record()
    rec.update({
        "evaluation_id": eid,
        "prediction_event_id": prediction_event_id,
        "label_id": label_id,
        "symbol": event.get("symbol") or label.get("symbol"),
        "horizon": event.get("horizon") or label.get("horizon"),
        "model_name": mi.get("model_name"),
        "model_version": mi.get("model_version"),
        "model_artifact_id": mi.get("model_artifact_id"),
        "model_training_cutoff": mi.get("training_cutoff"),
        "training_dataset_fingerprint": mi.get("training_dataset_fingerprint"),
        "artifact_purpose": mi.get("artifact_purpose"),
        "feature_version": event.get("feature_version") or mi.get("feature_version"),
        "feature_schema_version": mi.get("feature_schema_version"),
        "calibration_version": event.get("calibration_version"),
        "prediction_started_at": event.get("prediction_started_at"),
        "prediction_completed_at": event.get("prediction_completed_at"),
        "prediction_cutoff": event.get("prediction_cutoff"),
        "prediction_distribution_json": event.get("pred_distribution_json"),
        "prediction_input_snapshot_id": event.get("input_data_snapshot_id"),
        "feature_snapshot_id": event.get("feature_snapshot_id"),
        "label_date": label.get("anchor_date"),
        "label_target_date": label.get("target_date"),
        "label_available_at": label.get("label_available_at"),
        "label_observed_at": label.get("label_observed_at"),
        "label_maturity_status": label.get("label_status"),
        "actual_data_snapshot_id": label.get("snapshot_id"),
        "actual_data_content_hash": label.get("price_data_version"),
        "actual_provider": label.get("provider"),
        "actual_vendor_evidence_id": label.get("vendor_evidence_id"),
        "actual_local_capture_evidence_id": label.get("local_capture_evidence_id"),
        "actual_ohlc_json": json.dumps({k: label.get("target_" + k) for k in _TARGETS}),
        "actual_path_metrics_json": json.dumps({
            "path_min_return_from_entry": label.get("path_min_return_from_entry"),
            "path_max_return_from_entry": label.get("path_max_return_from_entry"),
        }),
        "pit_status": v.get("evidence_mode"),
        "label_status": label.get("label_status"),
        "eligibility_status": v.get("eligibility_status"),
        "eligibility_reasons_json": json.dumps(v.get("eligibility_reasons") or []),
        "validation_evidence_json": json.dumps({
            "evidence_mode": v.get("evidence_mode"),
            "label_availability_source": v.get("label_availability_source"),
            "training_cutoff": mi.get("training_cutoff"),
            "prediction_cutoff": event.get("prediction_cutoff"),
        }),
        "evidence_fingerprint": fp,
        "evaluation_attempt_id": attempt,
        "evidence_revision": 1,
        "calculation_version": calculation_version,
        "evaluator_version": evaluator_version,
        "is_test_fixture": 1 if v.get("is_test_fixture") else 0,
        "sample_date": label.get("target_date") or label.get("anchor_date"),
    })

    if v.get("eligibility_status") != schemas.ELIGIBLE:
        rec["evaluation_status"] = schemas.EVAL_NOT_EVALUATED
        rec["oos_status"] = schemas.OOS_BLOCKED
        return repository.save_evaluation(rec)

    dist = pe.get_event_distribution(event) or {}
    rec.update(_metrics_from_distribution(dist, label))
    rec["evaluation_status"] = schemas.EVAL_EVALUATED
    rec["oos_status"] = schemas.OOS_VALID
    rec["label_status"] = "mature"
    return repository.save_evaluation(rec)
