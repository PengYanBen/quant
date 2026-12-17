"""增量13.9 · OOS 样本准入验证器（P0-01 状态协议统一 + P0-04 时间严格 fail-closed）。

原则：**不信任调用方传入的 oos_status / pit_status / label_maturity_status / eligible**。
所有关键事实一律服务器端重读并重算：
  - 预测事件：prediction_events.get_prediction_event（真实存在、status、分布、cutoff、快照）；
  - Strict PIT：prediction_events.classify_evidence_mode（DB 重算，不信事件自报字符串）；
  - 标签：phase1_store.get_multitarget_label（成熟度、字段、证据、可用时间）。

P0-01：状态使用统一 event_status 协议（含 "produced"），且合法状态仍需分布+快照齐全。
P0-04：所有关键时间必须可解析且带时区，不可解析/无时区 → BLOCKED；时间比较绝不因 None 跳过。
任何关键时间/证据无法验证 → BLOCKED（fail-closed），绝不放宽。
"""
from __future__ import annotations

import datetime as _dt

from .. import prediction_events as pe
from .. import phase1_store as ps
from .. import timeutil
from .. import event_status
from . import schemas


def _strict_ts(x):
    """严格时间解析：返回 (ok, aware_datetime)。

    - epoch 数字 → 视为 UTC（明确时区，不猜测）；
    - 字符串 → fromisoformat（支持 Z）；**必须带时区**，否则视为不可验证；
    - 不可解析/空/无时区 → (False, None)。
    """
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
        return False, None  # 无时区，不猜测
    return True, dt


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
             model_info=None, fixture_mode=False) -> dict:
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

    # ---- 身份匹配（REJECT：明确不合法）----
    if expected_symbol is not None and str(expected_symbol) != sym:
        reasons_reject.append("symbol_mismatch_expected(%s!=%s)" % (expected_symbol, sym))
    if str(label.get("symbol") or "") != sym:
        reasons_reject.append("label_symbol_mismatch(%s!=%s)" % (label.get("symbol"), sym))
    if expected_horizon is not None and str(expected_horizon) != hor:
        reasons_reject.append("horizon_mismatch_expected(%s!=%s)" % (expected_horizon, hor))
    if str(label.get("horizon") or "") != hor:
        reasons_reject.append("label_horizon_mismatch(%s!=%s)" % (label.get("horizon"), hor))

    # ---- P0-01：预测事件状态协议（统一 event_status；失败状态明确拒绝）----
    pstatus = event.get("prediction_status")
    if event_status.is_failed_status(pstatus):
        reasons_block.append("prediction_failed(%s)" % pstatus)
    elif not event_status.is_producible_status(pstatus):
        reasons_block.append("prediction_status_invalid(%s)" % pstatus)
    # 合法状态仍需分布+快照齐全（不允许仅靠白名单放行）
    if not pe.get_event_distribution(event):
        reasons_block.append("pred_distribution_missing")
    if not str(event.get("input_data_snapshot_id") or "").strip() or \
            not str(event.get("feature_snapshot_id") or "").strip():
        reasons_block.append("snapshot_ids_missing")

    # ---- P0-04：严格时间（预测时间字段）----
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

    # ---- Strict PIT 重算（不信事件字符串）----
    mode = pe.classify_evidence_mode(event) or {}
    emode = mode.get("mode")
    if emode != schemas.EVIDENCE_STRICT:
        if emode == schemas.EVIDENCE_LIVE:
            reasons_block.append("pit_not_strict_only_live_observed")
        else:
            issues = mode.get("issues") or []
            tail = (": " + ",".join(map(str, issues[:6]))) if issues else ""
            reasons_block.append("pit_not_strict(%s%s)" % (emode, tail))

    # ---- 模型 OOS 追溯 ----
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
        # 训练数据可用时间不得晚于训练截止
        tda = model_info.get("training_data_available_at")
        if tda:
            tda_ok, tda_dt = _strict_ts(tda)
            if not tda_ok:
                reasons_block.append("training_data_available_at_unparseable_or_naive(%s)" % tda)
            elif tc_ok and tda_dt > tc_dt:
                reasons_reject.append("training_data_available_after_training_cutoff")

    # ---- Ensemble：必须可追溯组件与权重 ----
    if model_info.get("is_ensemble"):
        if not model_info.get("components"):
            reasons_block.append("ensemble_components_missing")
        if not (model_info.get("weights_version") or model_info.get("weights_json")):
            reasons_block.append("ensemble_weights_missing")

    # ---- 标签验证 ----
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

    # label_available_at 必须来自可信来源（P0-01-A / P0-03），且 P0-04 严格可解析带时区
    lat = label.get("label_available_at")
    src = label.get("label_availability_source")
    lat_ok, lat_dt = _strict_ts(lat)
    if not lat:
        reasons_block.append("label_available_at_missing")
    elif not lat_ok:
        reasons_block.append("label_available_at_unparseable_or_naive(%s)" % lat)
    if src not in ("vendor_published_at", "local_capture_observed"):
        reasons_block.append("label_available_at_unverified_source(%s)" % src)

    # label_observed_at（若有）必须是真实观测且不早于预测截止
    lobj = label.get("label_observed_at")
    if lobj:
        lo_ok, lo_dt = _strict_ts(lobj)
        if not lo_ok:
            reasons_block.append("label_observed_at_unparseable_or_naive(%s)" % lobj)
        elif pcut_ok and lo_dt < pred_cut:
            reasons_reject.append("label_observed_before_prediction_cutoff")

    # ---- 时间顺序：prediction_cutoff < label_available_at（严格，两方可解析才比较，否则已 block）----
    if pcut_ok and lat_ok and pred_cut >= lat_dt:
        reasons_reject.append("prediction_cutoff_not_before_label_available(%s>=%s)"
                              % (event.get("prediction_cutoff"), lat))

    # ---- 汇总 ----
    if reasons_reject:
        status = schemas.REJECTED
    elif reasons_block:
        status = schemas.BLOCKED
    else:
        status = schemas.ELIGIBLE
    return _verdict(status, reasons_reject + reasons_block, event, label, emode,
                    model_info, fixture_mode)
