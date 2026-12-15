"""LEGACY 比例成本纯函数（P1-02 隔离模块）。

!!! 本模块为**历史兼容**保留的「按单价比例」成本函数。**禁止被任何生产决策模块导入**。
    正式决策必须使用 ``app.prediction.decision.formulas`` 中的订单级 TradingCostConfig 模型。
    仅测试/历史对照可导入本模块。

第三轮 P1-02 要求：旧比例成本函数迁移到独立 legacy 模块，且不被生产模块导入。
"""
from __future__ import annotations

DEFAULT_COSTS = {
    "fee_buy": 0.00025, "fee_sell": 0.00025, "stamp_sell": 0.0005, "transfer": 0.00001,
    "slippage": 0.0005, "fixed_buy": 0.0, "fixed_sell": 0.0,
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


def net_risk_reward(buy_price, target_price, stop_price, costs=None):
    loss = expected_net_loss(buy_price, stop_price, costs)
    if loss <= 0:
        return None
    return expected_net_profit(buy_price, target_price, costs) / loss


def max_buy_for_min_net_return(target_price, r_min, costs=None) -> float:
    c = _c(costs)
    kb = c["fee_buy"] + c["transfer"] + c["slippage"]
    ks = c["fee_sell"] + c["stamp_sell"] + c["slippage"]
    lhs = (target_price * (1 - ks) - c["fixed_sell"]) / (1 + r_min) - c["fixed_buy"]
    return max(0.0, lhs / (1 + kb))


def stop_fill_price(stop_ref, gap_ratio=0.0) -> float:
    return stop_ref * (1 - max(0.0, float(gap_ratio)))


def feasible_stop(buy_price, user_max_loss_amt, vol_h, alpha=1.5, mae_pctl=0.0,
                  gap_ratio=0.0, min_stop_dist=0.0, costs=None) -> dict:
    """legacy 比例成本止损。"""
    c = _c(costs)
    cost = buy_cost(buy_price, c)
    ks = c["fee_sell"] + c["stamp_sell"] + c["slippage"]
    denom = (1 - ks) * (1 - max(0.0, gap_ratio))
    if buy_price <= 0 or denom <= 0:
        return {"feasible": False, "reason": "invalid_input", "stop_ref": None,
                "loss_amt": None, "max_loss_amt": user_max_loss_amt}
    max_d_by_loss = 1.0 - (cost - user_max_loss_amt) / (buy_price * denom)
    if min_stop_dist > max_d_by_loss + 1e-9:
        return {"feasible": False,
                "reason": "infeasible_stop: 最小现实止损距离(%.4f)超出最大亏损允许距离(%.4f)" % (
                    min_stop_dist, max_d_by_loss),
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
            "reason": None if feasible else "infeasible_stop"}
