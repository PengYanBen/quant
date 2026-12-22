"""Increment 26 / 26.1 决策 MVP — 归一化「验证等级」(evidence_grade)。

把先前散落在 evidence_mode / readiness / decision_basis / calibration_status / oos_status
里的证据，收敛为决策输出上的**单一验证等级**，诚实区分四种状态：

- ``VERIFIED_OOS``        真实验前向 OOS：forward OOS **合格样本数 ≥ 阈值** 且 **校准已验证** 且**身份完整**。
                          ELIGIBLE=0 时**绝不**出现（fail-closed）。
- ``WALK_FORWARD``        仅有 walk-forward 研究回测证据（研究级，**不等于**正式前向 OOS）。
- ``UNCALIBRATED_NOMINAL``有**有效名义预测分位分布**（P10..P90 存在/有限/单调），但无 OOS/校准证据。
- ``CANNOT_VERIFY``       无可验证证据（含 fixture / 合成样本 / 无有效分布）。

设计原则：fail-closed——缺证据一律降级，绝不把缺失当已验证；fixture 一律 CANNOT_VERIFY。

Increment 26.1 修正：
- P0-01：校准证据查询改为**完整身份**（require_full_identity=True），必须同时匹配 symbol/horizon/
  model_name/model_version/artifact_id/feature_version/calibration_version/method/method_version；
  任一关键身份缺失/不匹配 → 校准 None（fail-closed），**绝不**用其他模型/周期/制品的校准证据；
  身份不完整时**绝不**能返回 VERIFIED_OOS。
- P1-01：``has_nominal_dist`` 默认 False；只有真实、有效的分位分布（``is_valid_distribution``）才可
  UNCALIBRATED_NOMINAL。空/缺失/无效分布 → CANNOT_VERIFY。
"""
from __future__ import annotations

VERIFIED_OOS = "VERIFIED_OOS"
WALK_FORWARD = "WALK_FORWARD"
UNCALIBRATED_NOMINAL = "UNCALIBRATED_NOMINAL"
CANNOT_VERIFY = "CANNOT_VERIFY"

ALL_GRADES = (VERIFIED_OOS, WALK_FORWARD, UNCALIBRATED_NOMINAL, CANNOT_VERIFY)
# 由强到弱（用于展示层"取最强可用证据"，不用于把弱证据升格）
_RANK = {VERIFIED_OOS: 3, WALK_FORWARD: 2, UNCALIBRATED_NOMINAL: 1, CANNOT_VERIFY: 0}

MIN_OOS_SAMPLES = 20

# 校准完整身份必需字段（P0-01）：不含则不得使用校准证据、不得 VERIFIED_OOS
_IDENTITY_FIELDS = ("symbol", "horizon", "model_name", "model_version", "artifact_id",
                    "feature_version", "calibration_version", "method", "method_version")

_QKEYS = ("p10", "p25", "p50", "p75", "p90")


def _coerce_int(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _finite(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def is_valid_distribution(dist) -> bool:
    """P1-01：真实有效的名义分位分布校验。dist = {p10,p25,p50,p75,p90}。

    要求：五个分位**全部存在**、可解析为**有限**数值、且**单调不减**（p10≤p25≤p50≤p75≤p90），
    且 p50>0。任一不满足 → False（→ 不得 UNCALIBRATED_NOMINAL）。
    """
    if not isinstance(dist, dict):
        return False
    vals = []
    for k in _QKEYS:
        if k not in dist:
            return False
        f = _finite(dist.get(k))
        if f is None:
            return False
        vals.append(f)
    if any(vals[i] > vals[i + 1] + 1e-9 for i in range(len(vals) - 1)):
        return False
    return vals[2] > 0  # p50


def identity_complete(identity) -> bool:
    ident = identity or {}
    return all(ident.get(k) not in (None, "") for k in _IDENTITY_FIELDS)


def classify_verification_grade(*, forward_oos=None, walk_forward=None, calibration=None,
                                has_nominal_dist=False, is_fixture=False,
                                identity_complete=True) -> dict:
    """纯分类器。返回 ``{grade, reasons, inputs}``。

    - forward_oos : ``{eligible_count, min_samples, status}``
    - walk_forward: ``{available, sample_count, mae}``
    - calibration : ``{validated: bool}``（仅当完整身份命中才可能 validated=True）
    - has_nominal_dist : bool —— 只应由调用方基于**有效分位分布**（is_valid_distribution）置 True
    - identity_complete : bool —— 校准完整身份是否齐备；False 时不得 VERIFIED_OOS
    """
    fwd = forward_oos or {}
    n = _coerce_int(fwd.get("eligible_count"), 0)
    mn = _coerce_int(fwd.get("min_samples"), MIN_OOS_SAMPLES) or MIN_OOS_SAMPLES
    cal_validated = bool((calibration or {}).get("validated"))
    wf = walk_forward or {}
    wf_avail = bool(wf.get("available")) and _coerce_int(wf.get("sample_count"), 0) > 0

    inputs = {"forward_oos_eligible_count": n, "min_samples": mn,
              "calibration_validated": cal_validated, "identity_complete": bool(identity_complete),
              "walk_forward_available": wf_avail, "has_nominal_dist": bool(has_nominal_dist),
              "is_fixture": bool(is_fixture)}

    if is_fixture:
        return {"grade": CANNOT_VERIFY, "reasons": ["fixture_or_synthetic_excluded"], "inputs": inputs}

    # VERIFIED_OOS：样本足 + 校准已验证 + 身份完整（三者缺一不可）
    if n >= mn and cal_validated and identity_complete:
        return {"grade": VERIFIED_OOS,
                "reasons": ["forward_oos_eligible>=%d_and_calibration_validated_and_identity_complete" % mn],
                "inputs": inputs}

    reasons = []
    if n <= 0:
        reasons.append("forward_oos_eligible=0")
    elif n < mn:
        reasons.append("forward_oos_samples_insufficient(%d<%d)" % (n, mn))
    else:
        reasons.append("forward_oos_eligible_but_calibration_not_validated")
    if cal_validated and not identity_complete:
        reasons.append("calibration_present_but_identity_incomplete")

    if wf_avail:
        return {"grade": WALK_FORWARD,
                "reasons": reasons + ["walk_forward_research_evidence_present"],
                "inputs": inputs}
    if has_nominal_dist:
        return {"grade": UNCALIBRATED_NOMINAL,
                "reasons": reasons + ["valid_nominal_distribution_without_validated_oos_calibration"],
                "inputs": inputs}
    return {"grade": CANNOT_VERIFY, "reasons": reasons + ["no_verifiable_evidence"], "inputs": inputs}


def strongest_grade(grades) -> str:
    """取一组等级里"最强"的一个（仅用于展示层汇总，不把弱证据升格为强证据）。"""
    best = CANNOT_VERIFY
    for g in (grades or []):
        if _RANK.get(g, -1) > _RANK.get(best, -1):
            best = g
    return best


def grade_for_model(symbol, horizon, model_name, model_version, feature_version=None,
                    calibration_version=None, artifact_id=None, method=None, method_version=None,
                    walk_forward=None, has_nominal_dist=False, is_fixture=False,
                    min_samples=MIN_OOS_SAMPLES) -> dict:
    """从真实存储读取信号并按**完整身份**分类（运行时用；任一异常→CANNOT_VERIFY，绝不虚构）。

    forward OOS 来自 ``oos_evaluation.aggregation_service.aggregate``（只聚合 ELIGIBLE 真实样本）；
    校准来自 ``calibration.store.get_calibration_evidence``，**必须完整身份命中**（require_full_identity=True）。

    P0-01：identity 缺任一关键字段 → 校准查询返回 None（fail-closed），且 identity_complete=False
           → 绝不 VERIFIED_OOS。
    P1-01：has_nominal_dist 默认 False，仅当调用方确认存在**有效分位分布**才可置 True。
    """
    ident = {"symbol": symbol, "horizon": horizon, "model_name": model_name,
             "model_version": model_version, "artifact_id": artifact_id,
             "feature_version": feature_version, "calibration_version": calibration_version,
             "method": method, "method_version": method_version}
    try:
        from ..oos_evaluation import aggregation_service as agg
        res = agg.aggregate(symbol=symbol, horizon=horizon, model_name=model_name,
                            model_version=model_version, feature_version=feature_version,
                            calibration_version=calibration_version, model_artifact_id=artifact_id,
                            min_samples=min_samples, include_fixtures=False)
        forward_oos = {"eligible_count": res.get("sample_count"),
                       "min_samples": res.get("min_samples") or min_samples,
                       "status": res.get("status")}
    except Exception:
        forward_oos = {"eligible_count": 0, "min_samples": min_samples, "status": "BLOCKED"}

    calibration = None
    try:
        from ..calibration import store as cal_store
        # P0-01：完整身份匹配（require_full_identity=True 为默认，绝不省略条件）
        calibration = cal_store.get_calibration_evidence(
            symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
            artifact_id=artifact_id, feature_version=feature_version,
            calibration_version=calibration_version, method=method, method_version=method_version,
            require_full_identity=True)
    except Exception:
        calibration = None

    return classify_verification_grade(
        forward_oos=forward_oos, walk_forward=walk_forward, calibration=calibration,
        has_nominal_dist=has_nominal_dist, is_fixture=is_fixture,
        identity_complete=identity_complete(ident))


def validate_oos_provenance(prov) -> bool:
    """P1-02(26.3)：校验 OOS 来源证明是否**真实且身份完整**（fail-closed）。

    要求：source=='oos_aggregation'、status=='OK'、sample_count>=MIN_OOS_SAMPLES、sample_period 非空、
    eligibility=='ELIGIBLE'、include_fixtures is False；
    identity 含非空 symbol/horizon/model_name/model_version/**artifact_id/feature_version**（完整身份）；
    若携带真实聚合证据 agg_model_versions/agg_feature_versions，则必须与身份 model_version/feature_version 对应。
    """
    if not isinstance(prov, dict):
        return False
    if prov.get("source") != "oos_aggregation" or prov.get("status") != "OK":
        return False
    try:
        sc = int(prov.get("sample_count"))
    except (TypeError, ValueError):
        return False
    if sc < MIN_OOS_SAMPLES:
        return False
    if not prov.get("sample_period"):
        return False
    if prov.get("eligibility") != "ELIGIBLE" or prov.get("include_fixtures") is not False:
        return False
    ident = prov.get("identity") or {}
    for k in ("symbol", "horizon", "model_name", "model_version", "artifact_id", "feature_version"):
        if ident.get(k) in (None, ""):
            return False
    # P1-01(26.3.1)：聚合证据必须存在、非空、且与身份精确对应（None 不再视为可选证据）
    mv = prov.get("agg_model_versions")
    if not isinstance(mv, (list, tuple)) or len(mv) == 0:
        return False
    try:
        _mvs = [str(x) for x in mv]
    except TypeError:
        return False
    if str(ident.get("model_version")) not in _mvs:
        return False
    fvv = prov.get("agg_feature_versions")
    if not isinstance(fvv, (list, tuple)) or len(fvv) == 0:
        return False
    try:
        _fvs = [str(x) for x in fvv]
    except TypeError:
        return False
    if str(ident.get("feature_version")) not in _fvs:
        return False
    return True
