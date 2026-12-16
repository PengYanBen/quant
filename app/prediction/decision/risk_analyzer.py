"""增量13 风险分析（risk_analyzer）：MAE/MFE/波动/风险收益比/校准可靠性。

关键：MAE 缺失时返回 INSUFFICIENT_EVIDENCE，**绝不用 0 冒充真实风险**（P1-01 精神）。
"""
from __future__ import annotations

from .formulas import _bad_number
from .schemas import DECISION_OK, DECISION_INSUFFICIENT


def analyze(hpred: dict, risk_params: dict | None = None) -> dict:
    """输入单周期预测 + 风险参数，输出风险画像。"""
    rp = risk_params or {}
    reasons = []
    mae = hpred.get("expected_mae")
    mfe = hpred.get("expected_mfe")
    p10 = hpred.get("p10"); p50 = hpred.get("p50"); p90 = hpred.get("p90")

    if mae is None or _bad_number(mae):
        reasons.append("mae_evidence_missing")   # 无真实持有期 MAE → 不做风险判断

    # 波动率（持有期）：优先用显式传入；否则用分位宽度近似（不伪造，明确来源）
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
        "volatility": vol, "volatility_source": vol_source,
        "risk_reward_ratio": rr,
        "max_adverse_change": (None if _bad_number(mae) else -abs(float(mae))),
        "gap_risk": rp.get("gap_ratio"),
        "max_acceptable_loss_ratio": rp.get("max_acceptable_loss_ratio"),
        "calibration_reliability": hpred.get("calibration_status"),
        "model_disagreement": hpred.get("model_disagreement"),
        "market_state": hpred.get("market_state"),
    }
