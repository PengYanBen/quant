"""增量13.8 · OOS 样本准入验证器。

原则：**不信任调用方传入的 oos_status / pit_status / label_maturity_status / eligible**。
所有关键事实一律服务器端重读并重算：
  - 预测事件：prediction_events.get_prediction_event（真实存在、status、分布、cutoff、快照）；
  - Strict PIT：prediction_events.classify_evidence_mode（DB 重算，不信事件自报字符串）；
  - 标签：phase1_store.get_multitarget_label（成熟度、字段、证据、可用时间）。
任何关键时间/证据无法验证 → BLOCKED（fail-closed），绝不放宽。
"""
from __future__ import annotations

from .. import prediction_events as pe
from .. import phase1_store as ps
from .. import timeutil
from . import schemas

_VALID_PRED_STATUS = {"ok", "done", "valid", "success", "completed", "ready"}


def _aware(x):
    try:
        return timeutil.to_aware(x)
    except Exception:
        return None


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


def _is_pos_int(x):
    """严格正整数：仅接受 int（排除 bool）、且 >0；不做 int() 强制转换（1.5/True/"3" 一律 False）。"""
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _statistical_identity_reasons(event, model_info):
    """统计基线可信算法身份校验（无持久制品）。返回缺失/不一致项列表（增量15.2.1 边界严格化）。

    要求（任一不满足即 BLOCKED，不伪造 artifact_id）：
      1) algorithm_version 独立存在（以 algo_metadata 为准）；
      2) code_hash 独立存在且格式有效（baseline.py 文件 SHA-256 截断，见 baseline.code_hash）；
      3) input_data_snapshot_id / feature_version / horizon 存在；
      4) algo_metadata.horizon 必须独立存在，且等于 event.horizon；
      5) event.horizon 必须为已注册周期；不得因预期交易日数无法解析而跳过验证；
      6) algo_metadata.horizon_days 必须为严格正整数，且等于该周期 trading_days；
      7) seed / mc_sims 必须为严格整数（拒绝 bool、非整数浮点、0/负数、非法字符串）；
      8) event.model_version 前缀必须 == 算法核心版本（完整版 mc_path_v2_h3 vs 核心 mc_path_v2）。
    """
    import re as _re
    event = event or {}
    model_info = model_info or {}
    meta = pe.get_event_algo_meta(event) or {}
    reasons = []
    # 1) algorithm_version 独立存在（以 algo_metadata 为准，不回退 model_version 冒充核心版本）
    alg = str(meta.get("algorithm_version") or "").strip()
    if not alg:
        reasons.append("baseline_algorithm_version_missing")
    # 2) code_hash 独立存在且格式有效
    ch = str(meta.get("code_hash") or "").strip()
    if not ch:
        reasons.append("baseline_code_identity_missing")
    elif not _re.fullmatch(r"[0-9a-fA-F]{8,64}", ch):
        reasons.append("baseline_code_identity_invalid_format")
    # 3) 输入数据快照 / 特征版本 / 事件周期
    if not str(event.get("input_data_snapshot_id") or "").strip():
        reasons.append("baseline_input_data_snapshot_missing")
    if not str(event.get("feature_version") or "").strip():
        reasons.append("baseline_feature_version_missing")
    ev_h = str(event.get("horizon") or "").strip()
    if not ev_h:
        reasons.append("baseline_horizon_missing")
    # 4) algo_metadata.horizon 必须独立存在，且与事件周期一致（缺失即 BLOCKED）
    mh = str(meta.get("horizon") or "").strip()
    if not mh:
        reasons.append("baseline_algorithm_horizon_missing")
    elif ev_h and mh != ev_h:
        reasons.append("baseline_horizon_mismatch(meta=%s,event=%s)" % (mh, ev_h))
    # 5) event.horizon 必须为已注册周期；解析交易日数，不得因解析失败而跳过验证
    exp_days = None
    if ev_h:
        try:
            from .. import horizons as _hz
            _c = _hz.get_horizon(ev_h)
            if _c is None:
                reasons.append("baseline_horizon_unregistered(%s)" % ev_h)
            else:
                exp_days = int(_c.get("trading_days"))
        except Exception:
            reasons.append("baseline_horizon_unregistered_or_unresolvable(%s)" % ev_h)
    # 6) horizon_days 严格正整数，且与周期 trading_days 完全一致
    mdays = meta.get("horizon_days")
    if mdays is None:
        reasons.append("baseline_horizon_days_missing")
    elif not _is_pos_int(mdays):
        reasons.append("baseline_horizon_days_invalid(type=%s)" % type(mdays).__name__)
    elif exp_days is not None and int(mdays) != exp_days:
        reasons.append("baseline_horizon_days_mismatch(meta=%s,expected=%s)" % (mdays, exp_days))
    # 7) seed / mc_sims 严格整数（seed 允许任意 int 但拒绝 bool/浮点/字符串；mc_sims 必须正整数）
    seed = meta.get("seed")
    if not (isinstance(seed, int) and not isinstance(seed, bool)):
        reasons.append("baseline_seed_missing_or_invalid(type=%s)" % type(seed).__name__)
    mc = meta.get("mc_sims")
    if mc is None:
        reasons.append("baseline_mc_sims_missing")
    elif not _is_pos_int(mc):
        reasons.append("baseline_mc_sims_invalid(type=%s)" % type(mc).__name__)
    # 8) event.model_version 前缀必须 == 算法核心版本
    mv = str(event.get("model_version") or "").strip()
    if not mv:
        reasons.append("baseline_model_version_missing")
    elif alg and not mv.startswith(alg):
        reasons.append("baseline_model_version_inconsistent(model_version=%s,algorithm_version=%s)" % (mv, alg))
    return reasons


def validate(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
             model_info=None, artifact_id=None, fixture_mode=False) -> dict:
    model_info = model_info or {}
    reasons_block, reasons_reject = [], []

    # ---- P0-05（增量13.9）：按 artifact_id 从可信注册表重读模型身份（不信任调用方身份字段）----
    trusted_artifact = None
    artifact_verified = False
    _aid = artifact_id or model_info.get("artifact_id") or model_info.get("model_artifact_id")
    if _aid:
        try:
            from ..models import artifact_registry as _ar
            trusted_artifact = _ar.get_artifact(_aid)
        except Exception:
            trusted_artifact = None
        if not trusted_artifact:
            reasons_block.append("model_artifact_not_registered(%s)" % _aid)
        else:
            artifact_verified = True
            # 客户端伪造检测：调用方也提供的身份字段若与注册表不一致 → REJECT
            for _f in ("model_name", "model_version", "training_cutoff",
                       "training_dataset_fingerprint", "artifact_purpose"):
                _cv = model_info.get(_f)
                _tv = trusted_artifact.get(_f)
                if _cv not in (None, "") and _tv not in (None, "") and str(_cv) != str(_tv):
                    reasons_reject.append(
                        "artifact_identity_mismatch(%s:caller=%s,registry=%s)" % (_f, _cv, _tv))
            # 用可信记录覆盖身份字段（后续追溯一律以注册表为准）
            model_info = dict(model_info)
            for _f in ("model_name", "model_version", "algorithm_version", "training_cutoff",
                       "training_dataset_fingerprint", "artifact_purpose",
                       "feature_version", "feature_schema_version"):
                if trusted_artifact.get(_f) not in (None, ""):
                    model_info[_f] = trusted_artifact.get(_f)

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

    # ---- 预测事件完整性（BLOCK：无法验证）----
    if str(event.get("prediction_status") or "").lower() not in _VALID_PRED_STATUS:
        reasons_block.append("prediction_status_invalid(%s)" % event.get("prediction_status"))
    if not pe.get_event_distribution(event):
        reasons_block.append("pred_distribution_missing")
    if not str(event.get("prediction_cutoff") or "").strip():
        reasons_block.append("prediction_cutoff_missing")
    if not str(event.get("input_data_snapshot_id") or "").strip() or \
            not str(event.get("feature_snapshot_id") or "").strip():
        reasons_block.append("snapshot_ids_missing")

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

    # ---- 模型 OOS 追溯（持久化制品 vs 统计基线算法身份，增量15.1 P0-02）----
    from ..models import artifact_registry as _ar_purpose
    pred_cut = _aware(event.get("prediction_cutoff"))
    _ident_type = (model_info.get("model_identity_type") or pe.get_event_identity_type(event)
                   or ("STATISTICAL_ALGORITHM" if model_info.get("is_statistical_baseline")
                       else "PERSISTED_MODEL_ARTIFACT"))
    _identity = {"identity_type": _ident_type, "identity_ok": True, "identity_reasons": []}
    if _ident_type == "STATISTICAL_ALGORITHM":
        _id_reasons = _statistical_identity_reasons(event, model_info)
        if _id_reasons:
            reasons_block.extend(_id_reasons)
            _identity["identity_ok"] = False
            _identity["identity_reasons"] = _id_reasons
        _purpose = model_info.get("artifact_purpose") or "production"
        if not _ar_purpose.is_production_purpose(_purpose):
            reasons_block.append("model_not_production_purpose(%s)" % _purpose)
            _identity["identity_ok"] = False
        model_info = dict(model_info)
        model_info["is_statistical_baseline"] = True
        model_info["algorithm_version"] = (model_info.get("algorithm_version")
                                           or (pe.get_event_algo_meta(event) or {}).get("algorithm_version")
                                           or event.get("model_version"))
    else:
        purpose = model_info.get("artifact_purpose")
        if not purpose:
            reasons_block.append("model_artifact_purpose_missing")
        elif not _ar_purpose.is_production_purpose(purpose):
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
            tca = _aware(tc)
            if tca is not None and pred_cut is not None and tca >= pred_cut:
                reasons_reject.append("model_training_cutoff_not_before_prediction(%s>=%s)"
                                      % (tc, event.get("prediction_cutoff")))

    # ---- Ensemble：必须可追溯组件与权重，不因组件有记录就自动通过 ----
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

    # P0-01-A：label_available_at 必须来自可信供应商发布时间 / 可核验采集（显式来源），
    # 不得用交易日 15:00 / 00:00 之类名义时间冒充。
    lat = label.get("label_available_at")
    src = label.get("label_availability_source")
    if not lat:
        reasons_block.append("label_available_at_missing")
    elif src not in ("vendor_published_at", "local_capture_observed"):
        reasons_block.append("label_available_at_unverified_source(%s)" % src)

    # ---- 时间顺序：prediction_cutoff < label_available_at ----
    lat_a = _aware(lat)
    if pred_cut is not None and lat_a is not None and pred_cut >= lat_a:
        reasons_reject.append("prediction_cutoff_not_before_label_available(%s>=%s)"
                              % (event.get("prediction_cutoff"), lat))

    # ---- 汇总 ----
    if reasons_reject:
        status = schemas.REJECTED
    elif reasons_block:
        status = schemas.BLOCKED
    else:
        status = schemas.ELIGIBLE
    _v = _verdict(status, reasons_reject + reasons_block, event, label, emode,
                  model_info, fixture_mode)
    _v["identity"] = _identity
    _v["artifact_verified"] = artifact_verified
    _v["artifact_id"] = ((trusted_artifact or {}).get("artifact_id") if trusted_artifact
                         else (_aid or None))
    _v["trusted_artifact"] = trusted_artifact
    return _v
