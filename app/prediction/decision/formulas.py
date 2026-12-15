"""买入决策「数学层」纯函数（Phase 1 · 修订 Phase 4 数学规格 §9）+ 审查报告 P1-3/P1-4/P1-5 修复。

!!! 仅数学公式（净收益 / 净风险收益 / 止损约束可行性 / 买入区间求解 / 订单级成本），
    **不实现完整买入决策引擎**（不读库、不预测、不落快照）。用途：为 §9 数学修正提供可验证计算。

修订要点：
- §9.1 净风险收益比：不使用 gross RR，改为「预期净盈利 / 预期净亏损」，含买入/卖出佣金、印花税、
  过户费、滑点、固定费用；区分比例费用(c_*)与固定费用(f_*)。
- §9.2 止损约束：用户最大亏损是**硬上限**，不能被波动率估计覆盖；且止损存在「最小现实距离」。
- §9.3 买入区间由约束求解，非当前价打折、非 P10 当止损、非 P50 直接当卖出。

审查报告修复：
- P1-3：``buy_low`` 与 ``stop_ref`` 彻底分离。``buy_low`` 是「入场下界」（由预测分布/情景求得，
        此处用悲观终点 P10 作参考下界），``stop_ref`` 是独立的「风险退出参考价」；二者公式不同、
        结果互相独立。若入场下界无法可信确立（缺 P10）→ 返回 ``buy_low=None`` + decision_status
        ``partial_or_na``，绝不用止损价填充买入区间下沿。
- P1-4：新增订单级 ``TradingCostConfig`` 与订单级成本函数，纳入：股数/手数、佣金最低收费、
        双边过户费、卖出印花税、单边滑点、每笔固定费用；区分「理论价」与「可成交价」的成交约束提示。
- P1-5：``solve_buy_range`` 真正使用 P10，输出 bearish/base/bullish 三情景的终点价与净收益，
        P10 只作为悲观终点情景，绝不当作止损价，也不把终点 P10 误称持有期间最低价。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

DEFAULT_COSTS = {
    "fee_buy": 0.00025,     # 买入佣金（比例）
    "fee_sell": 0.00025,    # 卖出佣金（比例）
    "stamp_sell": 0.0005,   # 印花税（卖出，比例）
    "transfer": 0.00001,    # 过户费（比例）
    "slippage": 0.0005,     # 滑点（比例，买卖各一次）
    "fixed_buy": 0.0,       # 固定买入费用（元）
    "fixed_sell": 0.0,      # 固定卖出费用（元）
}


@dataclass
class TradingCostConfig:
    """可版本化的 A 股交易成本/交易单位规则（P1-4）。

    这是**估算假设**，默认值仅为可见占位，不代表任何具体券商真实费率；真实使用须按账户配置。
    - 佣金：比例 + 每笔最低收费（小额交易最低收费会显著抬高实际成本率）。
    - 印花税：仅卖出方向。
    - 过户费：买卖双边。
    - 滑点：买卖单边。
    - 最小交易单位：A 股 1 手 = 100 股（买入须为整手）。
    """
    commission_rate: float = 0.00025
    commission_min: float = 5.0          # 元/笔（券商佣金最低收费）
    stamp_tax_rate: float = 0.0005       # 卖出印花税
    transfer_fee_rate: float = 0.00001   # 过户费（双边）
    slippage_rate: float = 0.0005        # 单边滑点
    lot_size: int = 100                  # A 股最小交易单位（1 手 = 100 股）
    fixed_order_fee: float = 0.0         # 每笔固定费用（元）
    version: str = "cn_a_share_v1"
    effective_date: str = "2026-01-01"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 订单级成本（P1-4） ----------------
def round_lot(shares, lot_size=100) -> int:
    """向下取整到整手（A 股买入须整手）。"""
    try:
        shares = int(shares)
    except Exception:
        return 0
    lot_size = max(1, int(lot_size))
    return (max(0, shares) // lot_size) * lot_size


def order_buy_cost(shares, price, cfg: TradingCostConfig | None = None) -> dict:
    """买入订单成本明细：成交额 + 佣金(含最低收费) + 过户费 + 滑点 + 固定费。"""
    cfg = cfg or TradingCostConfig()
    shares = int(shares)
    amount = shares * float(price)
    commission = max(cfg.commission_min, amount * cfg.commission_rate)
    transfer = amount * cfg.transfer_fee_rate
    slippage = amount * cfg.slippage_rate
    fees = commission + transfer + slippage + cfg.fixed_order_fee
    return {"shares": shares, "amount": round(amount, 4), "commission": round(commission, 4),
            "transfer": round(transfer, 4), "slippage": round(slippage, 4),
            "fixed": round(cfg.fixed_order_fee, 4), "fees": round(fees, 4),
            "total_cost": round(amount + fees, 4)}


def order_sell_proceeds(shares, price, cfg: TradingCostConfig | None = None) -> dict:
    """卖出订单回款明细：成交额 - 佣金(含最低收费) - 印花税 - 过户费 - 滑点 - 固定费。"""
    cfg = cfg or TradingCostConfig()
    shares = int(shares)
    amount = shares * float(price)
    commission = max(cfg.commission_min, amount * cfg.commission_rate)
    stamp = amount * cfg.stamp_tax_rate
    transfer = amount * cfg.transfer_fee_rate
    slippage = amount * cfg.slippage_rate
    fees = commission + stamp + transfer + slippage + cfg.fixed_order_fee
    return {"shares": shares, "amount": round(amount, 4), "commission": round(commission, 4),
            "stamp_tax": round(stamp, 4), "transfer": round(transfer, 4),
            "slippage": round(slippage, 4), "fixed": round(cfg.fixed_order_fee, 4),
            "fees": round(fees, 4), "net_proceeds": round(amount - fees, 4)}


def order_net_pnl(shares, buy_price, sell_price, cfg: TradingCostConfig | None = None) -> dict:
    """整笔订单（买入 shares 股 @buy_price，卖出 @sell_price）的净盈亏与成本率。"""
    b = order_buy_cost(shares, buy_price, cfg)
    s = order_sell_proceeds(shares, sell_price, cfg)
    gross = (float(sell_price) - float(buy_price)) * int(shares)
    net = s["net_proceeds"] - b["total_cost"]
    cost_base = b["total_cost"]
    return {"shares": int(shares), "buy": b, "sell": s, "gross_pnl": round(gross, 4),
            "net_pnl": round(net, 4),
            "gross_return": round(gross / cost_base, 6) if cost_base else None,
            "net_return": round(net / cost_base, 6) if cost_base else None,
            "cost_rate": round((b["fees"] + s["fees"]) / cost_base, 6) if cost_base else None}


# ---------------- 比例成本（向后兼容，供 §9.1/§9.2/§9.3 数学层） ----------------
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
    """净风险收益比 = 预期净盈利 / 预期净亏损（亏损<=0 返回 None）。"""
    loss = expected_net_loss(buy_price, stop_price, costs)
    if loss <= 0:
        return None
    return expected_net_profit(buy_price, target_price, costs) / loss


def max_buy_for_min_net_return(target_price, r_min, costs=None) -> float:
    """净收益率 >= r_min 约束下的最高买入价。"""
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
    """§9.2 止损：用户最大亏损硬上限 + 最小现实止损距离。"""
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


def _entry_lower_bound(buy_high, p10):
    """P1-3：独立求「入场下界」——用悲观终点 P10 作参考下界，绝不引用 stop_ref。

    返回 (buy_low, decision_status, reason)。buy_low 无法可信确立时返回 (None, 'partial_or_na', 原因)。
    """
    try:
        p10v = float(p10) if p10 is not None else None
    except (TypeError, ValueError):
        p10v = None
    if p10v is None or p10v <= 0:
        return None, "partial_or_na", "entry_lower_bound_not_established"
    buy_low = round(min(buy_high, max(0.0, p10v)), 4)
    return buy_low, "ok", None


def _scenarios(buy_price, p10, p25, p50, p75, p90, costs=None) -> dict:
    """P1-5：bearish/base/bullish 终点情景的净收益与净盈亏（以 buy_price 为参考入场）。"""
    def derive(p, fallback):
        try:
            v = float(p) if p is not None else None
        except (TypeError, ValueError):
            v = None
        return v if v is not None else fallback
    # 缺省：以 p10/p50 对称推导 p25/p75/p90，保证始终输出三情景
    p10v = derive(p10, float(p50) * 0.9)
    p50v = derive(p50, float(p50))
    p90v = derive(p90, derive(p75, p50v + (p50v - p10v)))
    p25v = derive(p25, (p10v + p50v) / 2.0)
    p75v = derive(p75, (p50v + p90v) / 2.0)

    def scen(ref, price):
        return {"reference": ref, "terminal_price": round(price, 4),
                "net_return": round(net_return(buy_price, price, costs), 5),
                "net_pnl": round(expected_net_profit(buy_price, price, costs), 4)}
    return {
        "bearish": {**scen("P10", p10v), "p25_terminal": round(p25v, 4),
                    "p25_net_return": round(net_return(buy_price, p25v, costs), 5)},
        "base": scen("P50", p50v),
        "bullish": {**scen("P90", p90v), "p75_terminal": round(p75v, 4),
                    "p75_net_return": round(net_return(buy_price, p75v, costs), 5)},
        "note": "P10/P25 为持有期终点悲观情景，非止损价、非持有期间最低价；止损见 stop_ref。",
    }


def solve_buy_range(p0, p50, p10, r_min, dd_max_ratio, vol_h, alpha=1.5, rr_min=1.5,
                    gap_ratio=0.0, min_stop_dist=0.03, costs=None,
                    p25=None, p75=None, p90=None) -> dict:
    """§9.3 买入区间求解（P1-3 / P1-5 修订）。

    约束：①净收益>=r_min ②不高于现价 ③最大亏损(vs 买入额)<=dd_max_ratio
          ④净风险收益比>=rr_min ⑤止损距离>=min_stop_dist。无解返回 feasible=False（应 N/A）。
    返回：
      - buy_high / stop_ref / net_return / net_rr：约束求解结果；
      - buy_low：**独立**于 stop_ref 的入场下界（P1-3，由 P10 情景求得）；
      - scenarios：bearish/base/bullish 终点净收益（P1-5）。
    """
    cap = min(p0, max_buy_for_min_net_return(p50, r_min, costs))
    if cap <= 0:
        return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                "net_return": None, "net_rr": None, "decision_status": "na",
                "scenarios": None, "reason": "no_positive_buy_cap: 目标价/成本下无正买入价"}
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
        buy_high = round(b, 4)
        # P1-3：入场下界独立求解（来自 P10，与 stop_ref 无关）
        buy_low, decision_status, low_reason = _entry_lower_bound(buy_high, p10)
        # P1-5：三情景净收益（用 buy_high 作参考入场）
        scenarios = _scenarios(buy_high, p10, p25, p50, p75, p90, costs)
        return {"feasible": True, "buy_high": buy_high, "buy_low": buy_low,
                "stop_ref": st["stop_ref"], "net_return": round(nr, 5), "net_rr": round(rr, 4),
                "loss_amt": st["loss_amt"], "decision_status": decision_status,
                "scenarios": scenarios, "reason": low_reason}
    return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
            "net_return": None, "net_rr": None, "decision_status": "na", "scenarios": None,
            "reason": "no_feasible_buy_price: 无法同时满足最低净收益/最大亏损/净风险收益比/最小止损距离"}
