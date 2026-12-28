"""增量13.2 风险分析（risk_analyzer）：MAE/MFE/波动/风险收益比/校准 + P0-04 证据质量校验。

P0-04：正式决策必须要求 MAE/MFE 具备完整来源信息（mae_horizon / mae_source / sample_count /
sample_period / oos_status / label_maturity_status / pit_qualification / calculation_version）。
- T+1 MAE 不得替代 T+3/T+5（mae_horizon 必须等于当前 horizon）；
- 历史回填 / 训练集内 / 合成数据不得冒充 OOS（mae_source 必须 oos 且 oos_status 有效）；
- 缺失来源/周期/成熟度/OOS 资格时，正式决策（require_provenance=True）必须降级 INSUFFICIENT；
- MAE（持有路径最大不利变动）与 MFE（最大有利变动）分开；P10 终点收益 ≠ 持有期 MAE（分属不同字段）。
默认 require_provenance=False 仅做基础校验（无 MAE → INSUFFICIENT），供内部估算；正式/API 传 True。
"""
from __future__ import annotations

from .formulas import _bad_number
from .schemas import DECISION_OK, DECISION_INSUFFICIENT

_OOS_SOURCES = {"oos", "out_of_sample", "walk_forward", "strict_pit_oos", "expanding_window_oos"}
_BAD_SOURCES = {"historical_backfill", "backfill", "in_sample", "synthetic", "historical_non_pit", "fixture"}
_MATURE = {"mature", "matured"}


def _provenance_check(hpred, horizon):
    """P0-04：返回 (ok, issues, provenance_dict)。"""
    issues = []
    prov = {
        "mae_horizon": hpred.get("mae_horizon"),
        "mae_source": hpred.get("mae_source"),
        "mfe_source": hpred.get("mfe_source"),
        "sample_count": hpred.get("mae_sample_count", hpred.get("sample_count")),
        "sample_period": hpred.get("mae_sample_period", hpred.get("sample_period")),
        "oos_status": hpred.get("mae_oos_status", hpred.get("oos_status")),
        "label_maturity_status": hpred.get("label_maturity_status"),
        "pit_qualification": hpred.get("mae_pit_qualification", hpred.get("pit_qualification")),
        "calculation_version": hpred.get("mae_calculation_version", hpred.get("calculation_version")),
    }
    # 周期必须匹配（T+1 MAE 不得用于 T+3/T+5）
    if prov["mae_horizon"] is None:
        issues.append("mae_horizon_missing")
    elif str(prov["mae_horizon"]) != str(horizon):
        issues.append("mae_horizon_mismatch(%s!=%s)" % (prov["mae_horizon"], horizon))
    # 来源必须 OOS（不得回填/训练内/合成冒充）
    src = prov["mae_source"]
    if src is None:
        issues.append("mae_source_missing")
    elif str(src).lower() in _BAD_SOURCES or str(src).lower() not in _OOS_SOURCES:
        issues.append("mae_source_not_oos(%s)" % src)
    # 样本量/时间范围/成熟度/资格/版本
    if prov["sample_count"] is None or _bad_number(prov["sample_count"]):
        issues.append("sample_count_missing")
    if not str(prov["sample_period"] or "").strip():
        issues.append("sample_period_missing")
    if str(prov["oos_status"] or "").lower() not in ("valid", "oos_validated", "pass", "passed"):
        issues.append("oos_status_not_valid(%s)" % prov["oos_status"])
    if str(prov["label_maturity_status"] or "").lower() not in _MATURE:
        issues.append("label_not_mature(%s)" % prov["label_maturity_status"])
    if not str(prov["pit_qualification"] or "").strip():
        issues.append("pit_qualification_missing")
    if not str(prov["calculation_version"] or "").strip():
        issues.append("calculation_version_missing")
    return (len(issues) == 0), issues, prov


def analyze(hpred: dict, risk_params: dict | None = None, require_provenance: bool = False) -> dict:
    """输入单周期预测 + 风险参数，输出风险画像。"""
    rp = risk_params or {}
    reasons = []
    mae = hpred.get("expected_mae")
    mfe = hpred.get("expected_mfe")
    p10 = hpred.get("p10"); p50 = hpred.get("p50"); p90 = hpred.get("p90")
    horizon = hpred.get("horizon")

    # P0（本轮）：把真实 OOS MAE 风险分位真正接入止损/买入求解。
    # 仅当 risk_params 显式指定 mae_quantile(p50/p75/p90/p95) 时使用风险分位；否则沿用平均 MAE(legacy，标记非分位)。
    # 指定了分位但样本不足/计算版本不一致/分位缺失 → 不退回平均 MAE，而是 INSUFFICIENT（fail-closed）。
    _qre = hpred.get("mae_risk_stats")
    _q_req = rp.get("mae_quantile")
    _q = str(_q_req).strip().lower() if _q_req is not None else None
    mae_quantile_used = None
    mae_quantile_value = None
    if _q in ("p50", "p75", "p90", "p95"):
        if not isinstance(_qre, dict) or not _qre:
            reasons.append("mae_risk_quantile_unavailable")
            mae = None
        elif _qre.get("version_consistent") is False:
            reasons.append("mae_calculation_version_inconsistent")
            mae = None
        elif _qre.get("identity_consistent") is False:
            reasons.append("mae_identity_or_artifact_inconsistent")
            mae = None
        elif not _qre.get("quantile_reliable"):
            reasons.append("mae_quantile_insufficient_samples")
            mae = None
        elif _qre.get(_q) is None or _bad_number(_qre.get(_q)):
            reasons.append("mae_quantile_missing(%s)" % _q)
            mae = None
        else:
            mae_quantile_used = _q
            mae_quantile_value = float(_qre.get(_q))
            mae = mae_quantile_value
    elif _q_req is not None:
        reasons.append("mae_quantile_invalid(%s)" % _q_req)

    if (mae is None or _bad_number(mae)) and not reasons:
        reasons.append("mae_evidence_missing")

    prov_ok, prov_issues, provenance = _provenance_check(hpred, horizon)
    if require_provenance and not prov_ok:
        reasons.extend(prov_issues)

    # P0（本轮）：MAE 分位自身计算版本必须与正式来源证明版本完全一致；缺失/不一致 → INSUFFICIENT，
    # 绝不退回平均 MAE 冒充分位。
    if mae_quantile_used:
        _qv = _qre.get("calculation_version") if isinstance(_qre, dict) else None
        _pv = provenance.get("calculation_version")
        if (not str(_qv or "").strip()) or (not str(_pv or "").strip()) or str(_qv) != str(_pv):
            reasons.append("mae_quantile_version_mismatch(qv=%s,pv=%s)" % (_qv, _pv))
            mae_quantile_used = None
            mae_quantile_value = None
            mae = None

    # 波动率（持有期）
    vol = rp.get("volatility")
    vol_source = "provided"
    if vol is None or _bad_number(vol):
        if not any(_bad_number(x) for x in (p10, p50, p90)) and float(p50) > 0:
            vol = max(0.0, (float(p90) - float(p10)) / (2.0 * float(p50)))
            vol_source = "quantile_spread_approx"
        else:
            vol = None
            vol_source = "unknown"

    rr = None
    if mfe is not None and mae is not None and not _bad_number(mfe) and not _bad_number(mae) and abs(float(mae)) > 0:
        rr = round(float(mfe) / abs(float(mae)), 4)

    status = DECISION_INSUFFICIENT if reasons else DECISION_OK
    return {
        "status": status, "reasons": reasons,
        "mae": (None if _bad_number(mae) else float(mae)),
        "mfe": (None if _bad_number(mfe) else float(mfe)),
        "mae_quantile_used": mae_quantile_used,
        "mae_quantile_value": mae_quantile_value,
        "mae_is_risk_quantile": mae_quantile_used is not None,
        "mae_sample_count": (int(_qre.get("sample_count"))
                             if (mae_quantile_used and isinstance(_qre, dict)
                                 and _qre.get("sample_count") is not None)
                             else provenance.get("sample_count")),
        "mae_sample_period": ((_qre.get("sample_period") if isinstance(_qre, dict) else None)
                              if mae_quantile_used else provenance.get("sample_period")),
        "mae_calculation_version": ((_qre.get("calculation_version") if isinstance(_qre, dict) else None)
                                    if mae_quantile_used else provenance.get("calculation_version")),
        "volatility": vol, "volatility_source": vol_source,
        "risk_reward_ratio": rr,
        "max_adverse_change": (None if _bad_number(mae) else -abs(float(mae))),
        "gap_risk": rp.get("gap_ratio"),
        "max_acceptable_loss_ratio": rp.get("max_acceptable_loss_ratio"),
        "calibration_reliability": hpred.get("calibration_status"),
        "model_disagreement": hpred.get("model_disagreement"),
        "market_state": hpred.get("market_state"),
        # P0-04：证据来源与资格（每个风险指标可追溯）
        "provenance": provenance,
        "provenance_ok": prov_ok,
        "provenance_issues": prov_issues,
        "label_semantics": {"mae": "持有路径最大不利变动", "mfe": "持有路径最大有利变动",
                            "p10": "持有期终点悲观情景收益（≠MAE）"},
    }
