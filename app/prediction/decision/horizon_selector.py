"""增量13.1 P0-01/P1-01 多周期选择（horizon_selector）。

P0-01（硬约束）：正式推荐候选必须 ``status == DECISION_OK`` 且买入求解 ``READY``。
- ESTIMATE_ONLY 只能进入「模拟候选列表」，绝不进入正式推荐；
- BLOCKED / INSUFFICIENT_EVIDENCE / NA 一律淘汰，并逐周期给出淘汰原因；
- 若无合格周期 → ``recommended = None``，不勉强推荐；
- 最终选中的周期与 ``decision_service`` 判定的正式资格保持一致（只看 status==OK）。

P1-01（结构化评价，非单纯 P50 最高）：候选携带分位、覆盖率、样本外 MAE/MFE、P50 误差、
下行风险、风险收益比、成本后净收益、最大回撤、样本量/成熟度、市场状态、模型分歧、校准状态等字段；
评分是对「当前可用证据」的**实验性综合打分**——真实样本不足时**不宣称是已验证最优周期**。
"""
from __future__ import annotations

from .schemas import HORIZON_ORDER, DECISION_OK

_ESTIMATE_ONLY = "ESTIMATE_ONLY"
_SCORING_VERSION = "experimental_heuristic_v2"


def _score(c: dict) -> float:
    """实验性综合评分（对当前可用证据加权，非经验证最优化）。

    缺字段（None）自动跳过，绝不把缺失当成 0 收益/0 风险来伪造。
    """
    def _num(x):
        try:
            if x is None:
                return None
            return float(x)
        except (TypeError, ValueError):
            return None

    s = 0.0
    nr = _num(c.get("net_return"))
    rr = _num(c.get("net_rr"))
    bear = _num(c.get("bearish_net"))
    rel = _num(c.get("reliability"))
    md = _num(c.get("max_drawdown"))
    p50e = _num(c.get("p50_error"))
    dis = _num(c.get("model_disagreement"))
    cov = _num(c.get("coverage"))

    if nr is not None:
        s += nr
    if rr is not None:
        s += 0.10 * min(rr, 5.0)
    if rel is not None:
        s += 0.02 * min(rel / 200.0, 1.0)
    if bear is not None:
        s -= 0.5 * abs(min(0.0, bear))
    if md is not None:
        s -= 0.3 * abs(md)
    if p50e is not None:
        s -= 1.0 * abs(p50e)
    if dis is not None:
        s -= 0.2 * abs(dis)
    if cov is not None:
        s += 0.05 * min(max(cov, 0.0), 1.0)
    return round(s, 6)


def select(horizon_results: dict) -> dict:
    """输入 {horizon: {status, buy_status, net_return, net_rr, bearish_net, reliability, ...}}。

    输出 {recommended, ranking, simulated_candidates, rejected, reason, scoring}。
    """
    formal, simulated, rejected = [], [], []
    for h, r in (horizon_results or {}).items():
        r = r or {}
        status = r.get("status")
        buy_status = r.get("buy_status")
        nr = r.get("net_return")

        if status == DECISION_OK and buy_status == "READY" and nr is not None:
            formal.append({
                "horizon": h,
                "score": _score(r),
                "net_return": nr,
                "net_rr": r.get("net_rr"),
                "bearish_net": r.get("bearish_net"),
                "reliability": r.get("reliability"),
                # P1-01 结构化证据（可选，缺失为 None）
                "quantiles": r.get("quantiles"),
                "coverage": r.get("coverage"),
                "oos_mae": r.get("oos_mae"),
                "oos_mfe": r.get("oos_mfe"),
                "p50_error": r.get("p50_error"),
                "p10_downside": r.get("p10_downside"),
                "max_drawdown": r.get("max_drawdown"),
                "sample_count": r.get("reliability"),
                "market_state": r.get("market_state"),
                "model_disagreement": r.get("model_disagreement"),
                "calibration_status": r.get("calibration_status"),
                # Section 4 结构化周期评价（缺失为 None）
                "quantile_coverage": r.get("quantile_coverage", r.get("coverage")),
                "p10_realized_coverage": r.get("p10_realized_coverage"),
                "p90_realized_coverage": r.get("p90_realized_coverage"),
                "p50_prediction_error": r.get("p50_prediction_error", r.get("p50_error")),
                "loss_probability": r.get("loss_probability"),
                "mature_sample_count": r.get("mature_sample_count"),
                "oos_sample_count": r.get("oos_sample_count"),
                "market_regime": r.get("market_regime", r.get("market_state")),
                "confidence_interval": r.get("confidence_interval"),
            })
        elif buy_status == _ESTIMATE_ONLY or status == _ESTIMATE_ONLY:
            simulated.append({"horizon": h, "net_return": nr,
                              "reason": "estimate_only: 仅模拟候选，不进入正式推荐"})
            rejected.append({"horizon": h, "status": status,
                             "reason": "estimate_only: 仅为模拟测算（成本/规则证据或订单规模未确认），"
                                       "不能作为正式推荐"})
        else:
            rejected.append({"horizon": h, "status": status,
                             "reason": r.get("reason") or ("status=%s 非正式合格(需 OK)" % status)})

    order = {h: i for i, h in enumerate(HORIZON_ORDER)}
    formal.sort(key=lambda x: (-x["score"], order.get(x["horizon"], 99)))

    if not formal:
        return {
            "recommended": None,
            "ranking": [],
            "simulated_candidates": simulated,
            "rejected": rejected,
            "reason": "no_formally_qualified_horizon: 无 status==OK 且买入 READY 的周期，"
                      "按规则不勉强推荐",
            "scoring": _SCORING_VERSION,
        }
    return {
        "recommended": formal[0]["horizon"],
        "ranking": formal,
        "simulated_candidates": simulated,
        "rejected": rejected,
        "reason": "仅 status==OK 且买入 READY 的周期可作为正式推荐；按"
                  "（净收益+风险收益比+可靠性-悲观损失-回撤-P50误差-模型分歧+覆盖率）实验性综合评分排序，"
                  "真实样本不足时不得视为已验证最优周期。",
        "scoring": _SCORING_VERSION,
    }
