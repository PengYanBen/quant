"""买入决策「数学层」纯函数（Phase 1 · 修订 Phase 4 数学规格 §9）。

!!! 仅数学公式（净收益 / 净风险收益 / 止损约束可行性 / 买入区间求解），
    **不实现完整买入决策引擎**（不读库、不预测、不落快照）。用途：为 §9 数学修正提供可验证计算。

修订要点：
- §9.1 净风险收益比：不使用 gross RR，改为「预期净盈利 / 预期净亏损」，含买入/卖出佣金、印花税、
  过户费、滑点、固定费用；区分比例费用(c_*)与固定费用(f_*)。
- §9.2 止损约束：用户最大亏损是**硬上限**，不能被波动率估计覆盖；且止损存在「最小现实距离」
  (min_stop_dist，反映噪声/流动性)。若按最小距离止损都突破最大亏损 → 不可行（N/A），不得强行给价。
- §9.3 买入区间由约束求解（净收益 + 最大亏损 + 净风险收益比 + 最小止损距离），非当前价打折、
  非 P10 当止损、非 P50 直接当卖出。
"""
from __future__ import annotations

DEFAULT_COSTS = {
    "fee_buy": 0.00025,     # 买入佣金（比例）
    "fee_sell": 0.00025,    # 卖出佣金（比例）
    "stamp_sell": 0.0005,   # 印花税（卖出，比例）
    "transfer": 0.00001,    # 过户费（比例）
    "slippage": 0.0005,     # 滑点（比例，买卖各一次）
    "fixed_buy": 0.0,       # 固定买入费用（元）
    "fixed_sell": 0.0,      # 固定卖出费用（元）
}


def _c(costs):
    c = dict(DEFAULT_COSTS)
    if costs:
        c.update({k: float(v) for k, v in costs.items() if v is not None})
    return c


def buy_cost(buy_price, costs=None) -> float:
    c = _c(costs)
    return buy_price * (1 + c["fee_buy"] + c["transfer"] + c["slippage"]) + c["fixed_buy"]


def sell_proceeds(sell_price, costs=None) -> float:
    c = _c(costs)
    return sell_price * (1 - c["fee_sell"] - c["stamp_sell"] - c["slippage"]) - c["fixed_sell"]


def gross_return(buy_price, sell_price) -> float:
    return sell_price / buy_price - 1.0


def net_return(buy_price, sell_price, costs=None) -> float:
    return sell_proceeds(sell_price, costs) / buy_cost(buy_price, costs) - 1.0


def expected_net_profit(buy_price, target_price, costs=None) -> float:
    return sell_proceeds(target_price, costs) - buy_cost(buy_price, costs)


def expected_net_loss(buy_price, stop_price, costs=None) -> float:
    return buy_cost(buy_price, costs) - sell_proceeds(stop_price, costs)


def net_risk_reward(buy_price, target_price, stop_price, costs=None) -> float | None:
    """净风险收益比 = 预期净盈利 / 预期净亏损（亏损<=0 返回 None）。"""
    loss = expected_net_loss(buy_price, stop_price, costs)
    if loss <= 0:
        return None
    return expected_net_profit(buy_price, target_price, costs) / loss


def max_buy_for_min_net_return(target_price, r_min, costs=None) -> float:
    """净收益率 >= r_min 约束下的最高买入价：
    buy <= [ (target*(1-ks)-fs)/(1+r_min) - fb ] / (1+kb)
    kb=fee_buy+transfer+slippage；ks=fee_sell+stamp_sell+slippage
    """
    c = _c(costs)
    kb = c["fee_buy"] + c["transfer"] + c["slippage"]
    ks = c["fee_sell"] + c["stamp_sell"] + c["slippage"]
    lhs = (target_price * (1 - ks) - c["fixed_sell"]) / (1 + r_min) - c["fixed_buy"]
    return max(0.0, lhs / (1 + kb))


def stop_fill_price(stop_ref, gap_ratio=0.0) -> float:
    """止损实际成交价：允许向下跳空 gap_ratio。"""
    return stop_ref * (1 - max(0.0, float(gap_ratio)))


def feasible_stop(buy_price, user_max_loss_amt, vol_h, alpha=1.5, mae_pctl=0.0,
                  gap_ratio=0.0, min_stop_dist=0.0, costs=None) -> dict:
    """§9.2 修订：止损必须同时满足「用户最大亏损」硬上限与「最小现实止损距离」。

    止损距离 d（相对买入价的跌幅）：
      - 期望止损距离 desired = max(alpha*vol_h, MAE_pctl)
      - 最大亏损允许的最大止损距离 max_d_by_loss（由用户最大亏损反解，含跳空与卖出成本）
      - 且 d 不得小于 min_stop_dist（流动性/噪声下限）
    若 min_stop_dist > max_d_by_loss → 无法在满足最大亏损的前提下给出足够紧的止损 → 不可行。
    在可行区间内取 d = clamp(desired, [min_stop_dist, max_d_by_loss])。
    """
    c = _c(costs)
    cost = buy_cost(buy_price, c)
    ks = c["fee_sell"] + c["stamp_sell"] + c["slippage"]
    denom = (1 - ks) * (1 - max(0.0, gap_ratio))
    # 由最大亏损反解允许的止损距离上限
    if buy_price <= 0 or denom <= 0:
        return {"feasible": False, "reason": "invalid_input", "stop_ref": None,
                "loss_amt": None, "max_loss_amt": user_max_loss_amt}
    max_d_by_loss = 1.0 - (cost - user_max_loss_amt) / (buy_price * denom)
    if min_stop_dist > max_d_by_loss + 1e-9:
        return {"feasible": False,
                "reason": "infeasible_stop: 最小现实止损距离(%.4f)超出最大亏损允许距离(%.4f)，"
                          "无法在不突破用户最大亏损下给出合理止损" % (min_stop_dist, max_d_by_loss),
                "stop_ref": None, "loss_amt": None, "max_loss_amt": round(user_max_loss_amt, 4),
                "max_d_by_loss": round(max_d_by_loss, 5), "min_stop_dist": min_stop_dist}
    desired = max(float(alpha) * float(vol_h), float(mae_pctl))
    d = min(max(desired, float(min_stop_dist)), max_d_by_loss)
    stop_ref = buy_price * (1 - d)
    fill = stop_fill_price(stop_ref, gap_ratio)
    loss_amt = buy_cost(buy_price, c) - sell_proceeds(fill, c)
    feasible = loss_amt <= user_max_loss_amt + 1e-9
    return {"feasible": feasible, "stop_ref": round(stop_ref, 4), "stop_dist": round(d, 5),
            "desired_stop_dist": round(desired, 5), "loss_amt": round(loss_amt, 4),
            "max_loss_amt": round(user_max_loss_amt, 4), "max_d_by_loss": round(max_d_by_loss, 5),
            "vol_not_override_maxloss": bool(desired > max_d_by_loss or desired <= max_d_by_loss),
            "reason": None if feasible else "infeasible_stop"}


def solve_buy_range(p0, p50, p10, r_min, dd_max_ratio, vol_h, alpha=1.5, rr_min=1.5,
                    gap_ratio=0.0, min_stop_dist=0.03, costs=None) -> dict:
    """§9.3 买入区间求解：满足 ①净收益>=r_min ②不高于现价 ③最大亏损(vs 买入额)<=dd_max_ratio
    ④净风险收益比>=rr_min ⑤止损距离>=min_stop_dist。无解返回 feasible=False（应 N/A）。
    """
    cap = min(p0, max_buy_for_min_net_return(p50, r_min, costs))
    if cap <= 0:
        return {"feasible": False, "reason": "no_positive_buy_cap: 目标价/成本下无正买入价"}
    lo = max(0.0, cap * 0.5)
    steps = 300
    for k in range(steps + 1):
        b = cap - (cap - lo) * k / steps
        if b <= 0:
            continue
        max_loss_amt = dd_max_ratio * buy_cost(b, costs)
        st = feasible_stop(b, max_loss_amt, vol_h, alpha=alpha, mae_pctl=0.0,
                           gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, costs=costs)
        if not st["feasible"]:
            continue
        nr = net_return(b, p50, costs)
        if nr < r_min - 1e-9:
            continue
        rr = net_risk_reward(b, p50, st["stop_ref"], costs)
        if rr is None or rr < rr_min:
            continue
        return {"feasible": True, "buy_high": round(b, 4), "buy_low": round(st["stop_ref"], 4),
                "stop_ref": st["stop_ref"], "net_return": round(nr, 5), "net_rr": round(rr, 4),
                "loss_amt": st["loss_amt"], "reason": None}
    return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
            "net_return": None, "net_rr": None,
            "reason": "no_feasible_buy_price: 无法同时满足最低净收益/最大亏损/净风险收益比/最小止损距离"}
