"""增量13.9/14.0/14.0b · OOS 样本准入验证器
（P0-01 状态协议 + P0-04 严格时间 + P0-02 服务端模型产物溯源 + 14.0b 正式门禁加固）。

原则：**不信任调用方传入的 oos_status / pit_status / label_maturity_status / eligible / model_info**。
服务器端重读重算：prediction_events / classify_evidence_mode / model_artifact_registry / phase1_store。

14.0b 加固：
- 正式模式（require_artifact_provenance=True）：
  * 事件必须有 model_artifact_id，服务端反查真实产物；缺产物 → BLOCKED。
  * **显式 model_type（ML/STATISTICAL/ENSEMBLE）** 决定规则，不靠字段是否为空推断。
  * artifact_purpose 白名单：只接受 production，其余全部 BLOCKED。
  * 特征版本/Feature Schema/Source Data Snapshot 必须从服务端 Feature Snapshot 核验。
- 非正式（fixture_mode / require=False）：保留旧宽松路径，供**明确隔离的测试工具**使用。
"""
from __future__ import annotations

import datetime as _dt
import json

from .. import prediction_events as pe
from .. import phase1_store as ps
from .. import timeutil
from .. import event_status
from .. import model_artifact_registry as mar
from . import schemas


def _strict_ts(x):
    """严格时间解析：返回 (ok, aware_datetime)。epoch→UTC；字符串必须带时区；否则不可验证。"""
    if x is None or isinstance(x, bool):
        return False, None
    if isinstance(x, (int, float)):
        try:
            return True, _dt.datetime.fromtimestamp(float(x), tz=_dt.timezone.utc)
        except Exception:
            return False, None
    s = str(x).strip()
    if not s:
        return False, None
    try:
        dt = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return False, None
    if dt.tzinfo is None:
        return False, None
    return True, dt


def _json_list(x):
    if not x:
        return None
    try:
        return json.loads(x)
    except Exception:
        return None


def _resolve_model_evidence(event, model_info, require_artifact_provenance):
    """返回 (resolved_model_info, block_reasons, reject_reasons)。

    事件带 model_artifact_id → 服务端反查（权威，忽略调用方 model_info）。
    否则：require → BLOCK；不 require → 沿用调用方 model_info（隔离的测试路径）。
    """
    block, reject = [], []
    aid = str(event.get("model_artifact_id") or "").strip()
    if aid:
        art = mar.get_artifact(aid)
        if not art:
            block.append("model_artifact_not_found(%s)" % aid)
            return {}, block, reject
        if str(art.get("model_name") or "") != str(event.get("model_name") or ""):
            reject.append("artifact_model_name_mismatch(%s!=%s)"
                          % (art.get("model_name"), event.get("model_name")))
        if str(art.get("model_version") or "") != str(event.get("model_version") or ""):
            reject.append("artifact_model_version_mismatch(%s!=%s)"
                          % (art.get("model_version"), event.get("model_version")))
        if event.get("feature_version") and art.get("feature_version") \
                and str(event.get("feature_version")) != str(art.get("feature_version")):
            block.append("artifact_feature_version_mismatch(%s!=%s)"
                         % (art.get("feature_version"), event.get("feature_version")))
        if not mar.is_valid_status(art.get("status")):
            block.append("artifact_status_invalid(%s)" % art.get("status"))
        comp_ids = _json_list(art.get("component_artifact_ids_json"))
        resolved = {
            "model_name": art.get("model_name"),
            "model_version": art.get("model_version"),
            "model_family": art.get("model_family"),
            "model_type": art.get("model_type"),
            "provenance_policy": art.get("provenance_policy"),
            "feature_version": art.get("feature_version"),
            "feature_schema_version": art.get("feature_schema_version"),
            "artifact_purpose": art.get("artifact_purpose"),
            "artifact_content_hash": art.get("artifact_content_hash"),
            "training_cutoff": art.get("training_cutoff"),
            "training_dataset_fingerprint": art.get("training_dataset_fingerprint"),
            "training_data_available_at": art.get("training_data_available_at"),
            "is_statistical_baseline": (str(art.get("model_type") or "").upper() == "STATISTICAL"),
            "is_ensemble": (str(art.get("model_type") or "").upper() == "ENSEMBLE"),
            "algorithm_version": art.get("algorithm_version"),
            "parameters_hash": art.get("parameters_hash"),
            "components": comp_ids,
            "weights_version": art.get("weights_version"),
            "weights_hash": art.get("weights_hash"),
            "ensemble_algorithm_version": art.get("ensemble_algorithm_version"),
            "artifact_source": "server_registry",
            "model_artifact_id": aid,
        }
        return resolved, block, reject
    if require_artifact_provenance:
        block.append("model_artifact_id_missing")
        return {}, block, reject
    return model_info, block, reject


def _verify_feature_snapshot(event, model_info):
    """P0-04：从服务端 Feature Snapshot 核验 特征版本/Schema/来源数据快照绑定。"""
    issues = []
    fid = str(event.get("feature_snapshot_id") or "").strip()
    if not fid:
        return ["feature_snapshot_id_missing"]
    fs = ps.get_feature_snapshot(fid)
    if not fs:
        return ["feature_snapshot_not_found(%s)" % fid]
    if str(fs.get("symbol") or "") != str(event.get("symbol") or ""):
        issues.append("feature_snapshot_symbol_mismatch")
    if str(fs.get("source_data_snapshot_id") or "") != str(event.get("input_data_snapshot_id") or ""):
        issues.append("feature_snapshot_source_data_mismatch")
    efv = event.get("feature_version")
    sfv = fs.get("feature_version")
    if not str(efv or "").strip():
        issues.append("event_feature_version_missing")
    elif sfv and str(efv) != str(sfv):
        issues.append("feature_version_mismatch(event=%s,snapshot=%s)" % (efv, sfv))
    art_fv = model_info.get("feature_version")
    if art_fv and sfv and str(art_fv) != str(sfv):
        issues.append("artifact_feature_version_vs_snapshot_mismatch")
    art_fsv = model_info.get("feature_schema_version")
    sfsv = fs.get("feature_schema_version")
    if not str(art_fsv or "").strip():
        issues.append("artifact_feature_schema_version_missing")
    elif sfsv and str(art_fsv) != str(sfsv):
        issues.append("feature_schema_version_mismatch(artifact=%s,snapshot=%s)" % (art_fsv, sfsv))
    return issues


def _strict_formal_model_checks(event, model_info, pred_cut, pcut_ok):
    """正式模式：按显式 model_type 严格核验；purpose 白名单；特征快照服务端核验。"""
    block, reject = [], []
    purpose = model_info.get("artifact_purpose")
    if str(purpose or "").strip().lower() != "production":
        block.append("artifact_not_production_purpose(%s)" % purpose)
    mv = str(model_info.get("model_version") or "").strip()
    if not mv or mv.lower() == "unknown":
        block.append("model_version_invalid(%s)" % model_info.get("model_version"))
    mt = str(model_info.get("model_type") or "").strip().upper()
    if mt == "ML":
        tc = model_info.get("training_cutoff")
        fp = model_info.get("training_dataset_fingerprint")
        ph = model_info.get("parameters_hash")
        fv = model_info.get("feature_version")
        if not tc:
            block.append("model_training_cutoff_missing")
        if not fp:
            block.append("model_training_fingerprint_missing")
        if not ph:
            block.append("model_parameters_hash_missing")
        if not fv:
            block.append("model_feature_version_missing")
        tc_ok, tc_dt = _strict_ts(tc)
        if tc and not tc_ok:
            block.append("training_cutoff_unparseable_or_naive(%s)" % tc)
        if tc_ok and pcut_ok and tc_dt >= pred_cut:
            reject.append("model_training_cutoff_not_before_prediction(%s>=%s)"
                          % (tc, event.get("prediction_cutoff")))
        tda = model_info.get("training_data_available_at")
        if tda:
            tda_ok, tda_dt = _strict_ts(tda)
            if not tda_ok:
                block.append("training_data_available_at_unparseable_or_naive(%s)" % tda)
            elif tc_ok and tda_dt > tc_dt:
                reject.append("training_data_available_after_training_cutoff")
    elif mt == "STATISTICAL":
        if not str(model_info.get("algorithm_version") or "").strip():
            block.append("baseline_algorithm_version_missing")
        if not str(model_info.get("parameters_hash") or "").strip():
            block.append("baseline_parameters_hash_missing")
        if not str(model_info.get("feature_version") or "").strip():
            block.append("feature_version_missing")
        # 统计模型不要求 ML 训练截止（不虚构）；输入快照绑定由 _verify_feature_snapshot 核验
    elif mt == "ENSEMBLE":
        comps = model_info.get("components")
        vals = list(comps.values()) if isinstance(comps, dict) else (comps if isinstance(comps, list) else [])
        if not vals:
            block.append("ensemble_components_missing")
        else:
            for cid in vals:
                if not mar.get_artifact(cid):
                    block.append("ensemble_component_not_found(%s)" % cid)
        if not str(model_info.get("weights_version") or "").strip():
            block.append("ensemble_weights_version_missing")
        if not str(model_info.get("weights_hash") or "").strip():
            block.append("ensemble_weights_hash_missing")
        if not str(model_info.get("ensemble_algorithm_version") or "").strip():
            block.append("ensemble_algorithm_version_missing")
    else:
        block.append("model_type_missing_or_unknown(%s)" % model_info.get("model_type"))

    block.extend(_verify_feature_snapshot(event, model_info))
    return block, reject


def _verdict(status, reasons, event, label, emode, model_info=None, fixture_mode=False):
    label = label or {}
    event = event or {}
    model_info = model_info or {}
    return {
        "eligibility_status": status,
        "eligibility_reasons": list(reasons or []),
        "evidence_mode": emode,
        "event": event,
        "label": label,
        "model_info": model_info,
        "label_available_at": label.get("label_available_at"),
        "label_availability_source": label.get("label_availability_source"),
        "is_test_fixture": bool(fixture_mode or model_info.get("is_test_fixture")
                                or event.get("is_test_fixture")),
    }


def validate(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
             model_info=None, fixture_mode=False, require_artifact_provenance=False) -> dict:
    model_info = model_info or {}
    reasons_block, reasons_reject = [], []

    event = pe.get_prediction_event(prediction_event_id)
    if not event:
        return _verdict(schemas.REJECTED, ["prediction_event_missing"], None, None, None)
    label = ps.get_multitarget_label(label_id)
    if not label:
        return _verdict(schemas.REJECTED, ["label_missing"], event, None, None)

    sym = str(event.get("symbol") or "")
    hor = str(event.get("horizon") or "")

    if expected_symbol is not None and str(expected_symbol) != sym:
        reasons_reject.append("symbol_mismatch_expected(%s!=%s)" % (expected_symbol, sym))
    if str(label.get("symbol") or "") != sym:
        reasons_reject.append("label_symbol_mismatch(%s!=%s)" % (label.get("symbol"), sym))
    if expected_horizon is not None and str(expected_horizon) != hor:
        reasons_reject.append("horizon_mismatch_expected(%s!=%s)" % (expected_horizon, hor))
    if str(label.get("horizon") or "") != hor:
        reasons_reject.append("label_horizon_mismatch(%s!=%s)" % (label.get("horizon"), hor))

    pstatus = event.get("prediction_status")
    if event_status.is_failed_status(pstatus):
        reasons_block.append("prediction_failed(%s)" % pstatus)
    elif not event_status.is_producible_status(pstatus):
        reasons_block.append("prediction_status_invalid(%s)" % pstatus)
    if not pe.get_event_distribution(event):
        reasons_block.append("pred_distribution_missing")
    if not str(event.get("input_data_snapshot_id") or "").strip() or \
            not str(event.get("feature_snapshot_id") or "").strip():
        reasons_block.append("snapshot_ids_missing")

    pcut_ok, pred_cut = _strict_ts(event.get("prediction_cutoff"))
    if not pcut_ok:
        reasons_block.append("prediction_cutoff_unparseable_or_naive(%s)" % event.get("prediction_cutoff"))
    st_ok, pred_start = _strict_ts(event.get("prediction_started_at"))
    ct_ok, pred_done = _strict_ts(event.get("prediction_completed_at"))
    if not st_ok:
        reasons_block.append("prediction_started_at_unparseable_or_naive")
    if not ct_ok:
        reasons_block.append("prediction_completed_at_unparseable_or_naive")
    if st_ok and ct_ok and pred_done < pred_start:
        reasons_reject.append("prediction_completed_before_started")

    mode = pe.classify_evidence_mode(event) or {}
    emode = mode.get("mode")
    if emode != schemas.EVIDENCE_STRICT:
        if emode == schemas.EVIDENCE_LIVE:
            reasons_block.append("pit_not_strict_only_live_observed")
        else:
            issues = mode.get("issues") or []
            tail = (": " + ",".join(map(str, issues[:6]))) if issues else ""
            reasons_block.append("pit_not_strict(%s%s)" % (emode, tail))

    resolved_mi, art_block, art_reject = _resolve_model_evidence(event, model_info, require_artifact_provenance)
    reasons_block.extend(art_block)
    reasons_reject.extend(art_reject)
    model_info = resolved_mi

    if require_artifact_provenance:
        fb, fr = _strict_formal_model_checks(event, model_info, pred_cut, pcut_ok)
        reasons_block.extend(fb)
        reasons_reject.extend(fr)
    else:
        # 非正式（隔离测试）路径：保留旧宽松校验（基于调用方 model_info）
        purpose = model_info.get("artifact_purpose")
        if not purpose:
            reasons_block.append("model_artifact_purpose_missing")
        elif str(purpose).lower() in {"fixture", "backtest", "synthetic", "test"}:
            reasons_block.append("model_not_production_purpose(%s)" % purpose)
        if not str(model_info.get("model_version") or "").strip():
            reasons_block.append("model_version_missing")
        if model_info.get("is_statistical_baseline"):
            if not str(model_info.get("algorithm_version") or "").strip():
                reasons_block.append("baseline_algorithm_version_missing")
            if not (model_info.get("parameters_hash") or model_info.get("parameters")):
                reasons_block.append("baseline_parameters_hash_missing")
        else:
            tc = model_info.get("training_cutoff")
            fp = model_info.get("training_dataset_fingerprint")
            if not tc:
                reasons_block.append("model_training_cutoff_missing")
            if not fp:
                reasons_block.append("model_training_fingerprint_missing")
            tc_ok, tc_dt = _strict_ts(tc)
            if tc and not tc_ok:
                reasons_block.append("training_cutoff_unparseable_or_naive(%s)" % tc)
            if tc_ok and pcut_ok and tc_dt >= pred_cut:
                reasons_reject.append("model_training_cutoff_not_before_prediction(%s>=%s)"
                                      % (tc, event.get("prediction_cutoff")))
            tda = model_info.get("training_data_available_at")
            if tda:
                tda_ok, tda_dt = _strict_ts(tda)
                if not tda_ok:
                    reasons_block.append("training_data_available_at_unparseable_or_naive(%s)" % tda)
                elif tc_ok and tda_dt > tc_dt:
                    reasons_reject.append("training_data_available_after_training_cutoff")
        if model_info.get("is_ensemble"):
            if not model_info.get("components"):
                reasons_block.append("ensemble_components_missing")
            if not (model_info.get("weights_version") or model_info.get("weights_json")):
                reasons_block.append("ensemble_weights_missing")

    # 标签验证
    if str(label.get("label_status") or "") != "mature":
        reasons_reject.append("label_not_mature(%s)" % label.get("label_status"))
    for k in ("symbol", "anchor_date", "horizon", "target_date"):
        if not str(label.get(k) or "").strip():
            reasons_block.append("label_field_missing(%s)" % k)
    if not (label.get("calculation_version") or label.get("calculation_rule_version")):
        reasons_block.append("label_calculation_version_missing")
    actual_ev = label.get("vendor_evidence_id") or label.get("data_vintage_id")
    if not actual_ev:
        reasons_block.append("label_actual_evidence_missing")

    lat = label.get("label_available_at")
    src = label.get("label_availability_source")
    lat_ok, lat_dt = _strict_ts(lat)
    if not lat:
        reasons_block.append("label_available_at_missing")
    elif not lat_ok:
        reasons_block.append("label_available_at_unparseable_or_naive(%s)" % lat)
    if src not in ("vendor_published_at", "local_capture_observed"):
        reasons_block.append("label_available_at_unverified_source(%s)" % src)

    lobj = label.get("label_observed_at")
    if lobj:
        lo_ok, lo_dt = _strict_ts(lobj)
        if not lo_ok:
            reasons_block.append("label_observed_at_unparseable_or_naive(%s)" % lobj)
        elif pcut_ok and lo_dt < pred_cut:
            reasons_reject.append("label_observed_before_prediction_cutoff")

    if pcut_ok and lat_ok and pred_cut >= lat_dt:
        reasons_reject.append("prediction_cutoff_not_before_label_available(%s>=%s)"
                              % (event.get("prediction_cutoff"), lat))

    if reasons_reject:
        status = schemas.REJECTED
    elif reasons_block:
        status = schemas.BLOCKED
    else:
        status = schemas.ELIGIBLE
    return _verdict(status, reasons_reject + reasons_block, event, label, emode,
                    model_info, fixture_mode)
