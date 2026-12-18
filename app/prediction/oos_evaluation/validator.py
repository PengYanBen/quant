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
        _hash_status, _resolved_hash = mar.resolve_artifact_hash_status(art)
        if _hash_status == "legacy_unverified":
            block.append("artifact_content_hash_legacy_unverified(%s)" % aid)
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
            "artifact_content_hash": (_resolved_hash or art.get("artifact_content_hash")),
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
    """P0-04：从服务端 Feature Snapshot 核验 特征版本/Schema/来源数据快照绑定。

    14.0c：Feature Snapshot 的 feature_version / feature_schema_version **必须存在**（NULL→BLOCK），
    并显式要求 event/artifact/snapshot 三者版本与 schema 完全一致；禁止因 snapshot 字段为空而跳过比较。
    """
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

    efv = str(event.get("feature_version") or "").strip()
    sfv = str(fs.get("feature_version") or "").strip()
    art_fv = str(model_info.get("feature_version") or "").strip()
    art_fsv = str(model_info.get("feature_schema_version") or "").strip()
    sfsv = str(fs.get("feature_schema_version") or "").strip()

    if not efv:
        issues.append("event_feature_version_missing")
    if not sfv:
        issues.append("feature_snapshot_feature_version_null")
    if not art_fv:
        issues.append("artifact_feature_version_missing")
    if not sfsv:
        issues.append("feature_snapshot_feature_schema_version_null")
    if not art_fsv:
        issues.append("artifact_feature_schema_version_missing")

    if efv and sfv and efv != sfv:
        issues.append("feature_version_mismatch(event=%s,snapshot=%s)" % (efv, sfv))
    if art_fv and sfv and art_fv != sfv:
        issues.append("artifact_feature_version_vs_snapshot_mismatch")
    if art_fsv and sfsv and art_fsv != sfsv:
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
        if not tda:
            block.append("model_training_data_available_at_missing")
        else:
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
                cart = mar.get_artifact(cid)
                if not cart:
                    block.append("ensemble_component_not_found(%s)" % cid)
                    continue
                if not mar.is_valid_status(cart.get("status")):
                    block.append("ensemble_component_status_invalid(%s=%s)" % (cid, cart.get("status")))
                if str(cart.get("artifact_purpose") or "").strip().lower() != "production":
                    block.append("ensemble_component_not_production(%s=%s)" % (cid, cart.get("artifact_purpose")))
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


def _verify_input_snapshot(event, pred_cut, pcut_ok):
    """P0-08：核验【预测输入快照】(event.input_data_snapshot_id)：若存在快照记录，
    校验 symbol 一致 + 无未来数据泄漏（data_asof <= 预测日）。与标签快照分别核验、互不要求哈希相等。"""
    issues = []
    ds_id = str(event.get("input_data_snapshot_id") or "").strip()
    if not ds_id:
        return ["input_data_snapshot_id_missing"]
    try:
        dsm = ps.get_data_snapshot(ds_id)
    except Exception:
        dsm = None
    if dsm is None:
        return issues  # 无快照记录：由 feature_snapshot.source_data_snapshot_id 绑定兜底（不新增硬门禁）
    if str(dsm.get("symbol") or "") != str(event.get("symbol") or ""):
        issues.append("input_snapshot_symbol_mismatch")
    data_asof = str(dsm.get("data_asof") or "")
    pred_date = None
    if pcut_ok and pred_cut is not None:
        try:
            pred_date = pred_cut.date().isoformat()
        except Exception:
            pred_date = None
    if data_asof and pred_date and data_asof > pred_date:
        issues.append("input_snapshot_future_data_leak(data_asof=%s>pred=%s)" % (data_asof, pred_date))
    return issues


def _verify_label_evidence_formal(label, event, pred_cut, pcut_ok):
    """P0-01 + P0-03：正式 OOS 必须从数据库重读标签证据并核验内容/时间关系。

    - vendor_vintage：get_vendor_vintage_evidence 重读，核验 verified / 字段匹配 / content_hash 与行情快照一致 /
      vendor_published_at<=label_available_at。
    - local_capture：get_local_capture_evidence + verify_local_capture_evidence 重算，核验字段/哈希/时间。
    - label_observed_at 必填且 > prediction_cutoff；label_available_at > prediction_cutoff。
    绝不使用 label JSON 自报 content_hash 作为权威；绝不把 Local Capture 当 STRICT_PIT 的 vendor 发布时间。
    """
    block, reject = [], []
    sym = str(event.get("symbol") or "")
    lat = label.get("label_available_at")
    lat_ok, lat_dt = _strict_ts(lat)

    lob = label.get("label_observed_at")
    lob_ok, lob_dt = _strict_ts(lob)
    if not lob:
        block.append("label_observed_at_missing")
    elif not lob_ok:
        block.append("label_observed_at_unparseable_or_naive(%s)" % lob)
    elif pcut_ok and lob_dt <= pred_cut:
        reject.append("label_observed_not_after_prediction_cutoff")

    src = str(label.get("label_availability_source") or "")
    v_evid = str(label.get("vendor_evidence_id") or "").strip()
    lc_evid = str(label.get("local_capture_evidence_id") or "").strip()
    ds_id = str(event.get("input_data_snapshot_id") or "").strip()
    pdv = label.get("price_data_version")
    # P0-08：标签内容哈希必须对照【标签自身的实际 OHLC 快照】(label.snapshot_id)，
    # 绝不能与【预测输入快照】(event.input_data_snapshot_id) 混为一谈（两者不要求哈希相等）。
    # P0-05：price_data_version 是版本标识(非 content_hash)；标签内容哈希必须对照标签自身 OHLC 快照，fail-closed。
    label_snap_id = str(label.get("snapshot_id") or "").strip()
    label_snap = None
    label_ref_hash = None
    if not label_snap_id:
        block.append("label_snapshot_id_missing")
    else:
        try:
            label_snap = ps.get_data_snapshot(label_snap_id)
        except Exception:
            label_snap = None
        if label_snap is None:
            block.append("label_snapshot_missing(%s)" % label_snap_id)
        else:
            if str(label_snap.get("symbol") or "") != str(label.get("symbol") or sym):
                block.append("label_snapshot_symbol_mismatch")
            label_ref_hash = str(label_snap.get("content_hash") or "").strip()
            if not label_ref_hash:
                block.append("label_snapshot_content_hash_missing")
            # P0-05：Label content_hash 必须存在（缺失即 BLOCKED，禁止因一方为空而跳过比较）
            label_ch = str(label.get("content_hash") or "").strip()
            if not label_ch:
                block.append("label_content_hash_missing")
            # 必须完全一致（双方均要求存在；缺失已分别 block，绝不静默跳过）
            if label_ch and label_ref_hash and label_ch != label_ref_hash:
                block.append("label_content_hash_vs_snapshot_mismatch")
            if label.get("adjustment_version") and label_snap.get("adjust_factor_version") \
                    and str(label.get("adjustment_version")) != str(label_snap.get("adjust_factor_version")):
                block.append("label_snapshot_adjustment_version_mismatch")
            if label.get("provider") and label_snap.get("source") \
                    and str(label.get("provider")) != str(label_snap.get("source")):
                block.append("label_snapshot_provider_mismatch")

    if not v_evid and not lc_evid:
        block.append("label_evidence_id_missing")
        return block, reject

    use_vendor = (src == "vendor_published_at") or (bool(v_evid) and not lc_evid)
    if use_vendor:
        provider = label.get("provider")
        dataset = label.get("dataset")
        data_vintage_id = str(label.get("data_vintage_id") or "").strip()
        vv = None
        try:
            if provider and dataset and sym and data_vintage_id:
                vv = ps.get_vendor_vintage_evidence(provider, dataset, sym, data_vintage_id)
        except Exception:
            vv = None
        if not vv:
            block.append("vendor_evidence_db_missing")
            return block, reject
        if str(vv.get("evidence_id") or "") != v_evid:
            block.append("vendor_evidence_id_mismatch")
        if str(vv.get("verification_status") or "").lower() != "verified":
            block.append("vendor_evidence_not_verified(%s)" % vv.get("verification_status"))
        if not vv.get("verified_at"):
            block.append("vendor_evidence_verified_at_missing")
        if str(vv.get("symbol") or "") != sym:
            block.append("vendor_evidence_symbol_mismatch")
        if provider and str(vv.get("provider") or "") != str(provider):
            block.append("vendor_evidence_provider_mismatch")
        if dataset and str(vv.get("dataset") or "") != str(dataset):
            block.append("vendor_evidence_dataset_mismatch")
        vhash = str(vv.get("content_hash") or "").strip()
        if not vhash:
            block.append("vendor_evidence_content_hash_missing")
        else:
            if label_ref_hash and vhash != label_ref_hash:
                block.append("vendor_evidence_content_hash_vs_label_snapshot_mismatch")
        if data_vintage_id and str(vv.get("data_vintage_id") or "") != data_vintage_id:
            block.append("vendor_evidence_data_vintage_mismatch")
        if label.get("adjustment_version") and vv.get("adjust_factor_version") \
                and str(label.get("adjustment_version")) != str(vv.get("adjust_factor_version")):
            block.append("adjustment_version_mismatch")
        vp_ok, vp_dt = _strict_ts(vv.get("vendor_published_at"))
        if not vp_ok:
            block.append("vendor_published_at_missing_or_naive")
        elif lat_ok and vp_dt > lat_dt:
            reject.append("vendor_published_after_label_available")
    else:
        lce = None
        try:
            lce = ps.get_local_capture_evidence(evidence_id=lc_evid) if lc_evid else None
        except Exception:
            lce = None
        if not lce:
            block.append("local_capture_evidence_db_missing")
            return block, reject
        try:
            vr = ps.verify_local_capture_evidence(lc_evid)
        except Exception as e:  # noqa
            vr = {"ok": False, "reasons": ["verify_error:%s" % type(e).__name__]}
        if not vr.get("ok"):
            block.append("local_capture_reverify_failed(%s)" % ",".join(map(str, vr.get("reasons") or [])))
        if str(lce.get("symbol") or "") != sym:
            block.append("local_capture_symbol_mismatch")
        if str(lce.get("verification_status") or "").lower() != "verified":
            block.append("local_capture_status_not_verified(%s)" % lce.get("verification_status"))
        lhash = lce.get("content_hash")
        if not lhash:
            block.append("local_capture_content_hash_missing")
        else:
            if label_ref_hash and str(lhash) != str(label_ref_hash):
                block.append("local_capture_content_hash_vs_label_snapshot_mismatch")
            # P0-05：price_data_version 是数据版本标识，≠ content_hash，禁止直接比较（已彻底移除该误判逻辑）
        cap_ok, _ = _strict_ts(lce.get("captured_at"))
        if not cap_ok:
            block.append("local_capture_captured_at_missing_or_naive")
        if src != "local_capture_observed":
            block.append("local_capture_source_inconsistent(%s)" % src)
        # 正式 OOS 要求 STRICT vendor 发布时间证据；Local Capture 证明力仅限采集时刻之后，绝不可认定为 STRICT_PIT
        block.append("local_capture_not_eligible_for_strict_pit")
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

    if require_artifact_provenance:
        _lb_block, _lb_reject = _verify_label_evidence_formal(label, event, pred_cut, pcut_ok)
        reasons_block.extend(_lb_block)
        reasons_reject.extend(_lb_reject)
        reasons_block.extend(_verify_input_snapshot(event, pred_cut, pcut_ok))

    # 标签验证
    if str(label.get("label_status") or "") != "mature":
        reasons_reject.append("label_not_mature(%s)" % label.get("label_status"))
    for k in ("symbol", "anchor_date", "horizon", "target_date"):
        if not str(label.get(k) or "").strip():
            reasons_block.append("label_field_missing(%s)" % k)
    if not (label.get("calculation_version") or label.get("calculation_rule_version")):
        reasons_block.append("label_calculation_version_missing")
    actual_ev = (label.get("vendor_evidence_id") or label.get("data_vintage_id")
                 or label.get("local_capture_evidence_id"))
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
