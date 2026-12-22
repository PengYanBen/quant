"""Increment 26 决策 MVP — 归一化「验证等级」(evidence_grade)。

把先前散落在 evidence_mode / readiness / decision_basis / calibration_status / oos_status
里的证据，收敛为决策输出上的**单一验证等级**，诚实区分四种状态：

- ``VERIFIED_OOS``        真实验前向 OOS：forward OOS **合格样本数 ≥ 阈值** 且 **校准已验证**。
                          ELIGIBLE=0 时**绝不**出现（fail-closed）。
- ``WALK_FORWARD``        仅有 walk-forward 研究回测证据（研究级，**不等于**正式前向 OOS）。
- ``UNCALIBRATED_NOMINAL``有可用名义预测分位分布，但无 OOS/校准证据（未校准的名义估算）。
- ``CANNOT_VERIFY``       无可验证证据（含 fixture / 合成样本）。

设计原则：fail-closed——缺证据一律降级，绝不把缺失当已验证；fixture 一律 CANNOT_VERIFY。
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


def _coerce_int(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def classify_verification_grade(*, forward_oos=None, walk_forward=None, calibration=None,
                                has_nominal_dist=False, is_fixture=False) -> dict:
    """纯分类器。返回 ``{grade, reasons, inputs}``。

    参数
    ----
    forward_oos : dict | None   来自 aggregation_service.aggregate 的关键字段
                ``{eligible_count, min_samples, status}``（eligible_count = ELIGIBLE 真实样本数）。
    walk_forward: dict | None   研究级 walk-forward 证据 ``{available, sample_count, mae}``。
    calibration : dict | None   来自 calibration.store.get_calibration_evidence，``validated`` 布尔。
    has_nominal_dist : bool     是否存在可用的名义预测分位分布（统计基线/事件分布）。
    is_fixture : bool           是否夹具/合成样本（一律不可验证）。
    """
    fwd = forward_oos or {}
    n = _coerce_int(fwd.get("eligible_count"), 0)
    mn = _coerce_int(fwd.get("min_samples"), MIN_OOS_SAMPLES) or MIN_OOS_SAMPLES
    cal_validated = bool((calibration or {}).get("validated"))
    wf = walk_forward or {}
    wf_avail = bool(wf.get("available")) and _coerce_int(wf.get("sample_count"), 0) > 0

    inputs = {"forward_oos_eligible_count": n, "min_samples": mn,
              "calibration_validated": cal_validated,
              "walk_forward_available": wf_avail, "has_nominal_dist": bool(has_nominal_dist),
              "is_fixture": bool(is_fixture)}

    if is_fixture:
        return {"grade": CANNOT_VERIFY, "reasons": ["fixture_or_synthetic_excluded"], "inputs": inputs}

    if n >= mn and cal_validated:
        return {"grade": VERIFIED_OOS,
                "reasons": ["forward_oos_eligible>=%d_and_calibration_validated" % mn],
                "inputs": inputs}

    reasons = []
    if n <= 0:
        reasons.append("forward_oos_eligible=0")
    elif n < mn:
        reasons.append("forward_oos_samples_insufficient(%d<%d)" % (n, mn))
    else:  # n >= mn but calibration not validated
        reasons.append("forward_oos_eligible_but_calibration_not_validated")

    if wf_avail:
        return {"grade": WALK_FORWARD,
                "reasons": reasons + ["walk_forward_research_evidence_present"],
                "inputs": inputs}
    if has_nominal_dist:
        return {"grade": UNCALIBRATED_NOMINAL,
                "reasons": reasons + ["nominal_distribution_without_validated_oos_calibration"],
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
                    walk_forward=None, has_nominal_dist=True, is_fixture=False,
                    min_samples=MIN_OOS_SAMPLES) -> dict:
    """从真实存储读取信号并分类（运行时用；任一异常→CANNOT_VERIFY，绝不虚构）。

    forward OOS 来自 ``oos_evaluation.aggregation_service.aggregate``（只聚合 ELIGIBLE 真实样本）；
    校准来自 ``calibration.store.get_calibration_evidence``（require_full_identity=False 读取但不放宽）。
    """
    try:
        from ..oos_evaluation import aggregation_service as agg
        res = agg.aggregate(symbol=symbol, horizon=horizon, model_name=model_name,
                            model_version=model_version, feature_version=feature_version,
                            calibration_version=calibration_version,
                            min_samples=min_samples, include_fixtures=False)
        forward_oos = {"eligible_count": res.get("sample_count"),
                       "min_samples": res.get("min_samples") or min_samples,
                       "status": res.get("status")}
    except Exception:
        forward_oos = {"eligible_count": 0, "min_samples": min_samples, "status": "BLOCKED"}

    calibration = None
    try:
        from ..calibration import store as cal_store
        calibration = cal_store.get_calibration_evidence(
            symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
            artifact_id=artifact_id, feature_version=feature_version,
            calibration_version=calibration_version, method=method, method_version=method_version,
            require_full_identity=False)
    except Exception:
        calibration = None

    return classify_verification_grade(forward_oos=forward_oos, walk_forward=walk_forward,
                                       calibration=calibration, has_nominal_dist=has_nominal_dist,
                                       is_fixture=is_fixture)
