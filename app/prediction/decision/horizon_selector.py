"""增量13 多周期选择（horizon_selector）：综合收益/风险/可靠性/成本择周期。

不简单选择 P50 收益最高的周期——需综合风险收益比、悲观损失、预测可靠性。
"""
from __future__ import annotations

from .schemas import HORIZON_ORDER


def select(horizon_results: dict) -> dict:
    """输入 {horizon: {buy_status, net_return, net_rr, bearish_net, reliability}}，输出排序与推荐。"""
    cands = []
    for h, r in (horizon_results or {}).items():
        nr = r.get("net_return")
        if r.get("buy_status") not in ("READY", "ESTIMATE_ONLY") or nr is None:
            continue
        rr = r.get("net_rr")
        bear = r.get("bearish_net")
        rel = r.get("reliability") or 0
        try:
            score = (float(nr) * 1.0
                     + 0.10 * min(float(rr) if rr is not None else 0.0, 5.0)
                     + 0.02 * min(float(rel or 0) / 200.0, 1.0)
                     - 0.5 * abs(min(0.0, float(bear) if bear is not None else 0.0)))
        except Exception:
            score = 0.0
        cands.append({"horizon": h, "score": round(score, 6), "net_return": nr,
                      "net_rr": rr, "bearish_net": bear})
    order = {h: i for i, h in enumerate(HORIZON_ORDER)}
    cands.sort(key=lambda x: (-x["score"], order.get(x["horizon"], 99)))
    if not cands:
        return {"recommended": None, "ranking": [], "reason": "no_feasible_horizon"}
    return {
        "recommended": cands[0]["horizon"],
        "ranking": cands,
        "reason": "按 净收益 + 风险收益比 + 预测可靠性 - 悲观损失 综合评分排序（非单纯 P50 最高）；"
                  "未推荐周期因收益/风险/可执行性不占优。",
    }
