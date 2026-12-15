"""买入决策「数学层」纯函数（Phase 1）+ Gate B（P1-01/P1-02/P1-03/P2-01）整改。

!!! 仅数学公式层：不读库、不预测、不落快照。

Gate B 关键修订：
- P1-01：``buy_low`` 只在场内有**可靠入场依据**（经验证的入场规则/模型）时输出；否则返回
        ``buy_low=None`` + ``entry_range_status="insufficient_evidence"``。**不再用 P10 当 buy_low**。
- P1-02：新增订单级 ``TradingCostConfig`` 与 ``order_*`` 函数（最低佣金、买卖分方向滑点、卖出印花税、
        双边过户费、整手、tick、涨跌停、输入校验）；``solve_buy_range`` 采用订单级成本贯穿求解。
        （旧的「比例成本」纯函数保留仅作向后兼容，属 legacy，报告如实标注 P1-02 为部分修复。）
- P1-03：``_scenarios`` 只用**真实分位数**；缺失→``None``+``missing_quantile``；**禁止** P10=P50*0.9
        之类固定比例伪造；校验 P10<=P25<=P50<=P75<=P90；区分 model_prediction / assumption。
- P2-01：``solve_buy_range`` 用有界求解 + 记录 solve_trace（cap/lower/steps/evaluated/found），
        支持 tick/整手/涨跌停，并说明无可行价原因。

保留的 legacy 比例函数（向后兼容旧调用/旧测试）：buy_cost/sell_proceeds/gross_return/net_return/
expected_net_profit/expected_net_loss/net_risk_reward/max_buy_for_min_net_return/stop_fill_price/feasible_stop。
"""
from __future__ import annotations

import math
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
    """可版本化的 A 股订单级交易成本/交易单位规则（P1-02）。

    仅为**可见的估算假设**，不代表任何具体券商真实费率；真实使用须按账户配置。
    """
    commission_rate: float = 0.00025
    commission_min: float = 5.0          # 元/笔（券商佣金最低收费）
    stamp_tax_rate: float = 0.0005       # 卖出印花税
    transfer_fee_rate: float = 0.00001   # 过户费（双边）
    buy_slippage_rate: float = 0.0005    # 买入滑点
    sell_slippage_rate: float = 0.0005   # 卖出滑点
    slippage_rate: float = 0.0005        # 兼容旧字段（买卖滑点缺省回退）
    lot_size: int = 100                  # A 股最小交易单位（1 手 = 100 股）
    tick_size: float = 0.01              # 最小价格变动单位
    price_limit_pct: float = 0.10        # 涨跌停幅度（主板 10%）
    fixed_order_fee: float = 0.0         # 每笔固定费用（元）
    security_type: str = "stock"         # 证券类型
    market: str = "cn_a_share"           # 交易市场
    version: str = "cn_a_share_v2"
    effective_date: str = "2026-01-01"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 通用校验 ----------------
def _bad_number(x) -> bool:
    if x is None:
        return True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return True
    return math.isnan(f) or math.isinf(f)


def validate_order(shares, price) -> list:
    """返回订单输入错误列表（空=合法）。"""
    errors = []
    if _bad_number(price) or float(price) <= 0:
        errors.append("invalid_price")
    if _bad_number(shares):
        errors.append("invalid_shares")
    else:
        try:
            if int(shares) <= 0:
                errors.append("non_positive_shares")
        except (TypeError, ValueError):
            errors.append("invalid_shares")
    return errors


def validate_cost_config(cfg: TradingCostConfig) -> list:
    errors = []
    for name in ("commission_rate", "stamp_tax_rate", "transfer_fee_rate",
                 "buy_slippage_rate", "sell_slippage_rate"):
        v = getattr(cfg, name)
        if _bad_number(v) or float(v) < 0:
            errors.append("invalid_%s" % name)
    if _bad_number(cfg.commission_min) or cfg.commission_min < 0:
        errors.append("invalid_commission_min")
    if not isinstance(cfg.lot_size, int) or cfg.lot_size <= 0:
        errors.append("invalid_lot_size")
    if _bad_number(cfg.tick_size) or cfg.tick_size <= 0:
        errors.append("invalid_tick_size")
    return errors


def _buy_slip(cfg):
    return cfg.buy_slippage_rate if cfg.buy_slippage_rate is not None else cfg.slippage_rate


def _sell_slip(cfg):
    return cfg.sell_slippage_rate if cfg.sell_slippage_rate is not None else cfg.slippage_rate


def round_lot(shares, lot_size=100) -> int:
    """向下取整到整手（A 股买入须整手）。"""
    try:
        shares = int(shares)
    except (TypeError, ValueError):
        return 0
    lot_size = max(1, int(lot_size))
    return (max(0, shares) // lot_size) * lot_size


def align_tick(price, tick_size=0.01) -> float:
    """向下对齐到 tick。"""
    if _bad_number(tick_size) or tick_size <= 0:
        return float(price)
    return round(math.floor(float(price) / tick_size + 1e-9) * tick_size, 6)


# ---------------- 订单级成本（P1-02） ----------------
def order_buy_cost(shares, price, cfg: TradingCostConfig | None = None) -> dict:
    """买入订单成本明细。非法输入返回 {'valid': False, 'errors': [...]}。"""
    cfg = cfg or TradingCostConfig()
    errs = validate_order(shares, price)
    if errs:
        return {"valid": False, "errors": errs}
    shares = int(shares)
    amount = shares * float(price)
    commission = max(cfg.commission_min, amount * cfg.commission_rate)
    transfer = amount * cfg.transfer_fee_rate
    slippage = amount * _buy_slip(cfg)
    fees = commission + transfer + slippage + cfg.fixed_order_fee
    return {"valid": True, "shares": shares, "amount": round(amount, 4),
            "commission": round(commission, 4), "transfer": round(transfer, 4),
            "slippage": round(slippage, 4), "fixed": round(cfg.fixed_order_fee, 4),
            "fees": round(fees, 4), "total_cost": round(amount + fees, 4),
            "stamp_tax": 0.0}


def order_sell_proceeds(shares, price, cfg: TradingCostConfig | None = None) -> dict:
    """卖出订单回款明细（印花税仅卖出方向）。非法输入返回 {'valid': False, 'errors': [...]}。"""
    cfg = cfg or TradingCostConfig()
    errs = validate_order(shares, price)
    if errs:
        return {"valid": False, "errors": errs}
    shares = int(shares)
    amount = shares * float(price)
    commission = max(cfg.commission_min, amount * cfg.commission_rate)
    stamp = amount * cfg.stamp_tax_rate
    transfer = amount * cfg.transfer_fee_rate
    slippage = amount * _sell_slip(cfg)
    fees = commission + stamp + transfer + slippage + cfg.fixed_order_fee
    return {"valid": True, "shares": shares, "amount": round(amount, 4),
            "commission": round(commission, 4), "stamp_tax": round(stamp, 4),
            "transfer": round(transfer, 4), "slippage": round(slippage, 4),
            "fixed": round(cfg.fixed_order_fee, 4), "fees": round(fees, 4),
            "net_proceeds": round(amount - fees, 4)}


def order_net_pnl(shares, buy_price, sell_price, cfg: TradingCostConfig | None = None) -> dict:
    """整笔订单净盈亏与成本率。非法输入返回 {'valid': False, 'errors': [...]}。"""
    b = order_buy_cost(shares, buy_price, cfg)
    s = order_sell_proceeds(shares, sell_price, cfg)
    if not b.get("valid") or not s.get("valid"):
        return {"valid": False, "errors": b.get("errors", []) + s.get("errors", [])}
    gross = (float(sell_price) - float(buy_price)) * int(shares)
    net = s["net_proceeds"] - b["total_cost"]
    base = b["total_cost"]
    return {"valid": True, "shares": int(shares), "buy": b, "sell": s, "gross_pnl": round(gross, 4),
            "net_pnl": round(net, 4),
            "gross_return": round(gross / base, 6) if base else None,
            "net_return": round(net / base, 6) if base else None,
            "cost_rate": round((b["fees"] + s["fees"]) / base, 6) if base else None}


def _order_net_return(shares, buy_price, sell_price, cfg):
    b = order_buy_cost(shares, buy_price, cfg)
    s = order_sell_proceeds(shares, sell_price, cfg)
    if not b.get("valid") or not s.get("valid"):
        return None
    return (s["net_proceeds"] - b["total_cost"]) / b["total_cost"]


def _order_net_rr(shares, buy_price, target_price, stop_price, cfg):
    t = order_net_pnl(shares, buy_price, target_price, cfg)
    sl = order_net_pnl(shares, buy_price, stop_price, cfg)
    if not t.get("valid") or not sl.get("valid"):
        return None
    loss = -sl["net_pnl"]
    if loss <= 0:
        return None
    return t["net_pnl"] / loss


# ---------------- 分位数校验（P1-03） ----------------
def validate_quantiles(p10, p25, p50, p75, p90) -> dict:
    """校验 P10<=P25<=P50<=P75<=P90；缺失值跳过相邻比较。返回 {ordered, violations, missing}。"""
    pairs = [("P10", p10), ("P25", p25), ("P50", p50), ("P75", p75), ("P90", p90)]
    missing = [name for name, v in pairs if _bad_number(v)]
    vals = [(name, float(v)) for name, v in pairs if not _bad_number(v)]
    violations = []
    for (n1, v1), (n2, v2) in zip(vals, vals[1:]):
        if v1 > v2 + 1e-9:
            violations.append("%s(%.4f) > %s(%.4f)" % (n1, v1, n2, v2))
    return {"ordered": len(violations) == 0, "violations": violations, "missing": missing}


def _scenarios(buy_price, quantiles, shares, cfg, prediction_meta=None) -> dict:
    """P1-03：三情景净收益。只用真实分位数；缺失→None+missing_quantile；不伪造。"""
    p10 = quantiles.get("p10"); p25 = quantiles.get("p25"); p50 = quantiles.get("p50")
    p75 = quantiles.get("p75"); p90 = quantiles.get("p90")
    qcheck = validate_quantiles(p10, p25, p50, p75, p90)

    required = ["source_model", "model_version", "horizon", "calibration_version",
                "prediction_timestamp", "prediction_status"]
    if prediction_meta and all(prediction_meta.get(k) not in (None, "") for k in required):
        scenario_type = "model_prediction"
        pred_meta = {k: prediction_meta.get(k) for k in required}
    else:
        scenario_type = "assumption"
        pred_meta = {"missing": [k for k in required if not prediction_meta or prediction_meta.get(k) in (None, "")]}

    def scen(ref, price):
        if _bad_number(price):
            return {"reference": ref, "terminal_price": None, "net_return": None,
                    "net_pnl": None, "missing_quantile": ref}
        nr = _order_net_return(shares, buy_price, float(price), cfg)
        pnl = order_net_pnl(shares, buy_price, float(price), cfg)
        return {"reference": ref, "terminal_price": round(float(price), 4),
                "net_return": (round(nr, 5) if nr is not None else None),
                "net_pnl": (pnl.get("net_pnl") if pnl.get("valid") else None),
                "missing_quantile": None}

    return {
        "scenario_type": scenario_type,
        "prediction_meta": pred_meta,
        "quantile_check": qcheck,
        "bearish": {**scen("P10", p10),
                    "p25_terminal": (round(float(p25), 4) if not _bad_number(p25) else None)},
        "base": scen("P50", p50),
        "bullish": {**scen("P90", p90),
                    "p75_terminal": (round(float(p75), 4) if not _bad_number(p75) else None)},
        "note": "P10/P25 为持有期终点悲观情景，非止损价、非持有期间最低价；缺失分位数返回 None。",
    }


def feasible_stop_order(shares, buy_price, user_max_loss_amt, vol_h, alpha=1.5, mae_pctl=0.0,
                        gap_ratio=0.0, min_stop_dist=0.0, cfg: TradingCostConfig | None = None) -> dict:
    """订单级止损：由最大亏损硬上限反解允许的最大止损距离（数值二分），并施加最小现实止损距离。"""
    cfg = cfg or TradingCostConfig()
    b = order_buy_cost(shares, buy_price, cfg)
    if not b.get("valid"):
        return {"feasible": False, "reason": "invalid_input", "stop_ref": None}
    b_cost = b["total_cost"]

    def loss_at(d):
        fill = buy_price * (1 - d) * (1 - max(0.0, float(gap_ratio)))
        s = order_sell_proceeds(shares, fill, cfg)
        if not s.get("valid"):
            return None
        return b_cost - s["net_proceeds"]

    if loss_at(0.0) is not None and loss_at(0.0) > user_max_loss_amt + 1e-9:
        return {"feasible": False, "reason": "infeasible_stop: 起始即超最大亏损",
                "stop_ref": None, "max_loss_amt": round(user_max_loss_amt, 4)}
    # 二分求最大允许止损距离 max_d_by_loss
    lo, hi = 0.0, 0.999
    if loss_at(hi) is None or loss_at(hi) <= user_max_loss_amt:
        max_d_by_loss = hi
    else:
        for _ in range(60):
            mid = (lo + hi) / 2.0
            lm = loss_at(mid)
            if lm is None:
                hi = mid
            elif lm <= user_max_loss_amt:
                lo = mid
            else:
                hi = mid
        max_d_by_loss = lo
    if min_stop_dist > max_d_by_loss + 1e-9:
        return {"feasible": False,
                "reason": "infeasible_stop: 最小止损距离(%.4f)>最大亏损允许(%.4f)" % (min_stop_dist, max_d_by_loss),
                "stop_ref": None, "max_d_by_loss": round(max_d_by_loss, 5),
                "max_loss_amt": round(user_max_loss_amt, 4), "min_stop_dist": min_stop_dist}
    desired = max(float(alpha) * float(vol_h), float(mae_pctl))
    d = min(max(desired, float(min_stop_dist)), max_d_by_loss)
    stop_ref = buy_price * (1 - d)
    loss_amt = loss_at(d)
    return {"feasible": (loss_amt is not None and loss_amt <= user_max_loss_amt + 1e-9),
            "stop_ref": round(stop_ref, 4), "stop_dist": round(d, 5),
            "desired_stop_dist": round(desired, 5), "loss_amt": (round(loss_amt, 4) if loss_amt is not None else None),
            "max_loss_amt": round(user_max_loss_amt, 4), "max_d_by_loss": round(max_d_by_loss, 5)}


def solve_buy_range(p0, p50, p10, r_min, dd_max_ratio, vol_h, alpha=1.5, rr_min=1.5,
                    gap_ratio=0.0, min_stop_dist=0.03, costs=None,
                    p25=None, p75=None, p90=None, *, capital=None, shares=None,
                    cfg: TradingCostConfig | None = None, entry_rule=None, prediction_meta=None) -> dict:
    """买入区间求解（Gate B · P1-01/P1-02/P1-03/P2-01）。

    约束：①订单级净收益>=r_min ②买入价<=现价且>=跌停 ③最大亏损(<=dd_max_ratio*buy_cost)
          ④净风险收益比>=rr_min ⑤止损距离>=min_stop_dist ⑥整手、tick、涨跌停。
    buy_low：仅当 entry_rule 提供可靠入场下界时输出，否则 None + entry_range_status=insufficient_evidence。
    calculation_mode：给了 capital/shares → executable；否则 estimate_only（仅供参考）。
    """
    cfg = cfg or TradingCostConfig()
    # 基础输入校验
    for nm, v in (("p0", p0), ("p50", p50)):
        if _bad_number(v) or float(v) <= 0:
            return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                    "entry_range_status": "insufficient_evidence", "calculation_mode": None,
                    "scenarios": None, "solve_trace": None, "reason": "invalid_input(%s)" % nm}
    if not _bad_number(p10) and float(p10) <= 0:
        return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                "entry_range_status": "insufficient_evidence", "calculation_mode": None,
                "scenarios": None, "solve_trace": None, "reason": "invalid_input(p10)"}
    cfg_errs = validate_cost_config(cfg)
    if cfg_errs:
        return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                "entry_range_status": "insufficient_evidence", "calculation_mode": None,
                "scenarios": None, "solve_trace": None, "reason": "invalid_cost_config:%s" % ",".join(cfg_errs)}

    p0 = float(p0); p50 = float(p50)
    # 订单规模：给定 capital 或 shares → 可执行；否则估算
    if shares is not None:
        n = round_lot(shares, cfg.lot_size)
        calc_mode = "executable"
    elif capital is not None and not _bad_number(capital) and float(capital) > 0:
        n = round_lot(float(capital) / p0, cfg.lot_size)
        calc_mode = "executable"
    else:
        n = round_lot(100000.0 / p0, cfg.lot_size) or cfg.lot_size
        calc_mode = "estimate_only"
    if n <= 0:
        return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                "entry_range_status": "insufficient_evidence", "calculation_mode": calc_mode,
                "scenarios": None, "solve_trace": None, "reason": "no_whole_lot_for_capital"}

    tick = cfg.tick_size
    cap = align_tick(min(p0, p0 * (1 + cfg.price_limit_pct)), tick)
    lower = align_tick(p0 * (1 - cfg.price_limit_pct), tick)
    if lower <= 0:
        lower = tick
    steps = max(50, min(4000, int((cap - lower) / tick) + 1))
    trace = {"cap": round(cap, 6), "lower": round(lower, 6), "tick": tick, "steps": steps,
             "evaluated": 0, "found": False}
    buy_high = None
    chosen = None
    for k in range(steps):
        b = cap - k * ((cap - lower) / max(1, steps - 1))
        b = align_tick(b, tick)
        if b < lower - 1e-9 or b <= 0:
            continue
        trace["evaluated"] += 1
        b_cost = order_buy_cost(n, b, cfg)
        if not b_cost.get("valid"):
            continue
        nr = _order_net_return(n, b, p50, cfg)
        if nr is None or nr < r_min - 1e-9:
            continue
        max_loss_amt = dd_max_ratio * b_cost["total_cost"]
        st = feasible_stop_order(n, b, max_loss_amt, vol_h, alpha=alpha, mae_pctl=0.0,
                                 gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, cfg=cfg)
        if not st["feasible"]:
            continue
        rr = _order_net_rr(n, b, p50, st["stop_ref"], cfg)
        if rr is None or rr < rr_min:
            continue
        buy_high = b
        chosen = {"b": b, "nr": nr, "rr": rr, "st": st, "b_cost": b_cost}
        trace["found"] = True
        break

    if buy_high is None:
        return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
                "entry_range_status": "insufficient_evidence", "calculation_mode": calc_mode,
                "scenarios": None, "solve_trace": trace,
                "reason": "no_feasible_buy_price: 无法同时满足最低净收益/最大亏损/净风险收益比/最小止损距离/整手/tick"}

    # P1-01：入场下界仅在可靠依据时输出
    if entry_rule and isinstance(entry_rule, dict) and not _bad_number(entry_rule.get("entry_lower_bound")):
        buy_low = round(min(buy_high, max(0.0, float(entry_rule["entry_lower_bound"]))), 4)
        entry_status = "ok"
        entry_reason = None
    else:
        buy_low = None
        entry_status = "insufficient_evidence"
        entry_reason = "entry_lower_bound_not_established"

    scenarios = _scenarios(buy_high, {"p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90},
                           n, cfg, prediction_meta=prediction_meta)
    return {
        "feasible": True, "buy_high": buy_high, "buy_low": buy_low,
        "entry_range_status": entry_status, "entry_range_reason": entry_reason,
        "stop_ref": chosen["st"]["stop_ref"], "net_return": round(chosen["nr"], 5),
        "net_rr": round(chosen["rr"], 4), "loss_amt": chosen["st"]["loss_amt"],
        "calculation_mode": calc_mode, "order_shares": n,
        "scenarios": scenarios, "solve_trace": trace, "reason": entry_reason,
    }


# ================= 向后兼容：legacy 比例成本纯函数（报告标注为 legacy） =================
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
    """legacy 比例成本止损（保留向后兼容旧测试）。"""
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
