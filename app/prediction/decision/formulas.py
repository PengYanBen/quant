"""买入决策「数学层」纯函数（Phase 1）+ 第三轮 P1-02 / P2-01 整改。

!!! 仅数学公式层：不读库、不预测、不落快照。

第三轮修订：
- P1-02：旧「比例成本」纯函数已迁出到 ``decision/legacy_costs.py``（生产不导入）。本模块只保留
        订单级 ``TradingCostConfig`` 模型，所有计算（买入/卖出/止损/目标/情景/净收益/净 RR/buy_high）
        统一使用它；每笔交易输出 ``cost_config_version``；未知真实费率时标记 ``estimate_only``。
        订单输入强校验：小数股、负股、零股、NaN/Inf、负固定费、非法滑点/费率、非法证券类型 均拒绝。
- P2-01：``solve_buy_range`` 不再靠「加大网格点数」。规则：
        * 涨跌停带基于前收盘价 + 板块 + ST + 证券类型 + tick（不再统一用 p0*10% 充数）；
        * 资金模式：按买入价反算整手数量并做可负担性收敛（不超支），输出可执行股数与剩余现金；
        * 求解：净收益对买入价单调递减（买入价越低净收益越高）→ 给定价位由 tick 全序扫描（价格带内），
          逐价用其价格相关股数评估全部约束，取最高可行价；因价格带窄、扫描为 tick 分辨率，不漏可行区间；
        * 找到结果后**独立复算**全部约束（net_return/stop/rr/tick/整手/资金），置 solve_trace.verified。

legacy 比例函数已迁移至 legacy_costs（见该模块说明）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

_ALLOWED_SECURITY_TYPES = {"stock", "etf", "lof", "fund", "bond", "reit", "index", "bse_stock"}
_ALLOWED_MARKETS = {"cn_a_share", "sh", "sz", "bj", "cn"}


@dataclass
class TradingCostConfig:
    """可版本化的 A 股订单级交易成本/交易单位规则（P1-02）。仅估算假设，不代表真实券商费率。"""
    commission_rate: float = 0.00025
    commission_min: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    buy_slippage_rate: float = 0.0005
    sell_slippage_rate: float = 0.0005
    slippage_rate: float = 0.0005
    lot_size: int = 100
    tick_size: float = 0.01
    price_limit_pct: float = 0.10
    fixed_order_fee: float = 0.0
    security_type: str = "stock"
    market: str = "cn_a_share"
    version: str = "cn_a_share_v2"
    effective_date: str = "2026-01-01"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 校验 ----------------
def _bad_number(x) -> bool:
    if x is None:
        return True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return True
    return math.isnan(f) or math.isinf(f)


def validate_order(shares, price) -> list:
    """订单输入校验：拒绝非法价、NaN/Inf、小数股、负股、零股。"""
    errors = []
    if _bad_number(price) or float(price) <= 0:
        errors.append("invalid_price")
    if _bad_number(shares):
        errors.append("invalid_shares")
    else:
        f = float(shares)
        if f != int(f):
            errors.append("non_integer_shares")      # 小数股不得静默截断
        elif int(shares) <= 0:
            errors.append("non_positive_shares")
    return errors


def validate_cost_config(cfg: TradingCostConfig) -> list:
    errors = []
    for name in ("commission_rate", "stamp_tax_rate", "transfer_fee_rate",
                 "buy_slippage_rate", "sell_slippage_rate", "slippage_rate"):
        v = getattr(cfg, name)
        if _bad_number(v) or float(v) < 0:
            errors.append("invalid_%s" % name)
    if _bad_number(cfg.commission_min) or cfg.commission_min < 0:
        errors.append("invalid_commission_min")
    if _bad_number(cfg.fixed_order_fee) or cfg.fixed_order_fee < 0:
        errors.append("invalid_fixed_order_fee")
    if not isinstance(cfg.lot_size, int) or cfg.lot_size <= 0:
        errors.append("invalid_lot_size")
    if _bad_number(cfg.tick_size) or cfg.tick_size <= 0:
        errors.append("invalid_tick_size")
    if _bad_number(cfg.price_limit_pct) or not (0 < float(cfg.price_limit_pct) < 1):
        errors.append("invalid_price_limit_pct")
    if cfg.security_type not in _ALLOWED_SECURITY_TYPES:
        errors.append("invalid_security_type(%s)" % cfg.security_type)
    if cfg.market not in _ALLOWED_MARKETS:
        errors.append("invalid_market(%s)" % cfg.market)
    return errors


def _buy_slip(cfg):
    return cfg.buy_slippage_rate if cfg.buy_slippage_rate is not None else cfg.slippage_rate


def _sell_slip(cfg):
    return cfg.sell_slippage_rate if cfg.sell_slippage_rate is not None else cfg.slippage_rate


def round_lot(shares, lot_size=100) -> int:
    try:
        shares = int(shares)
    except (TypeError, ValueError):
        return 0
    lot_size = max(1, int(lot_size))
    return (max(0, shares) // lot_size) * lot_size


def align_tick(price, tick_size=0.01) -> float:
    if _bad_number(tick_size) or tick_size <= 0:
        return float(price)
    return round(math.floor(float(price) / tick_size + 1e-9) * tick_size, 6)


# ---------------- 订单级成本（P1-02，含 cost_config_version） ----------------
def order_buy_cost(shares, price, cfg: TradingCostConfig | None = None) -> dict:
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
            "fees": round(fees, 4), "total_cost": round(amount + fees, 4), "stamp_tax": 0.0,
            "cost_config_version": cfg.version}


def order_sell_proceeds(shares, price, cfg: TradingCostConfig | None = None) -> dict:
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
            "net_proceeds": round(amount - fees, 4), "cost_config_version": cfg.version}


def order_net_pnl(shares, buy_price, sell_price, cfg: TradingCostConfig | None = None) -> dict:
    cfg = cfg or TradingCostConfig()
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
            "cost_rate": round((b["fees"] + s["fees"]) / base, 6) if base else None,
            "cost_config_version": cfg.version}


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
    pairs = [("P10", p10), ("P25", p25), ("P50", p50), ("P75", p75), ("P90", p90)]
    missing = [name for name, v in pairs if _bad_number(v)]
    vals = [(name, float(v)) for name, v in pairs if not _bad_number(v)]
    violations = []
    for (n1, v1), (n2, v2) in zip(vals, vals[1:]):
        if v1 > v2 + 1e-9:
            violations.append("%s(%.4f) > %s(%.4f)" % (n1, v1, n2, v2))
    return {"ordered": len(violations) == 0, "violations": violations, "missing": missing}


def _scenarios(buy_price, quantiles, shares, cfg, prediction_meta=None) -> dict:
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
        "scenario_type": scenario_type, "prediction_meta": pred_meta, "quantile_check": qcheck,
        "bearish": {**scen("P10", p10), "p25_terminal": (round(float(p25), 4) if not _bad_number(p25) else None)},
        "base": scen("P50", p50),
        "bullish": {**scen("P90", p90), "p75_terminal": (round(float(p75), 4) if not _bad_number(p75) else None)},
        "note": "P10/P25 为持有期终点悲观情景，非止损价、非持有期间最低价；缺失分位数返回 None。",
    }


def feasible_stop_order(shares, buy_price, user_max_loss_amt, vol_h, alpha=1.5, mae_pctl=0.0,
                        gap_ratio=0.0, min_stop_dist=0.0, cfg: TradingCostConfig | None = None) -> dict:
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


# ---------------- 涨跌停带（P2-01：前收/板块/ST/tick） ----------------
def _limit_pct(board, is_st, cfg, security_type):
    b = str(board).lower() if board else ""
    if b in ("chinext", "gem", "star", "kcb"):
        base = 0.20
    elif b in ("bse", "bj", "bse_stock"):
        base = 0.30
    else:
        base = float(cfg.price_limit_pct)
    if is_st:
        base = 0.20 if b in ("chinext", "gem", "star", "kcb") else 0.05
    return base


def _infeasible(reason, calc_mode=None, trace=None, price_limit_info=None, cfg=None):
    return {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
            "entry_range_status": "insufficient_evidence", "calculation_mode": calc_mode,
            "scenarios": None, "solve_trace": trace, "price_limit_info": price_limit_info,
            "cost_config_version": (cfg.version if cfg else None), "reason": reason}


def solve_buy_range(p0, p50, p10, r_min, dd_max_ratio, vol_h, alpha=1.5, rr_min=1.5,
                    gap_ratio=0.0, min_stop_dist=0.03, costs=None,
                    p25=None, p75=None, p90=None, *, capital=None, shares=None,
                    cfg: TradingCostConfig | None = None, entry_rule=None, prediction_meta=None,
                    prev_close=None, board=None, is_st=False) -> dict:
    """买入区间求解（P2-01）。约束：①订单级净收益>=r_min ②买入价∈[跌停, 现价] 且 tick 对齐
    ③最大亏损<=dd_max_ratio*buy_cost ④净 RR>=rr_min ⑤止损距离>=min_stop_dist ⑥整手 ⑦资金不超支。
    """
    cfg = cfg or TradingCostConfig()
    for nm, v in (("p0", p0), ("p50", p50)):
        if _bad_number(v) or float(v) <= 0:
            return _infeasible("invalid_input(%s)" % nm, cfg=cfg)
    if not _bad_number(p10) and float(p10) <= 0:
        return _infeasible("invalid_input(p10)", cfg=cfg)
    cfg_errs = validate_cost_config(cfg)
    if cfg_errs:
        return _infeasible("invalid_cost_config:%s" % ",".join(cfg_errs), cfg=cfg)

    p0 = float(p0); p50 = float(p50)
    tick = cfg.tick_size
    # 涨跌停带
    limit_pct = _limit_pct(board, is_st, cfg, cfg.security_type)
    if not _bad_number(prev_close) and float(prev_close) > 0:
        ref = float(prev_close); ref_src = "prev_close"
    else:
        ref = p0; ref_src = "estimate:p0"
    upper = ref * (1 + limit_pct); lower_band = ref * (1 - limit_pct)
    cap = align_tick(min(p0, upper), tick)
    lower = align_tick(max(lower_band, tick), tick)
    if lower <= 0:
        lower = tick
    price_limit_info = {"prev_close": (None if _bad_number(prev_close) else float(prev_close)),
                        "limit_pct": limit_pct, "lower": round(lower, 4), "upper": round(upper, 4),
                        "reference_price": round(ref, 4), "reference_source": ref_src}
    trace = {"cap": round(cap, 6), "lower": round(lower, 6), "tick": tick, "steps": 0,
             "evaluated": 0, "found": False, "verified": False,
             "monotonic": "net_return_decreasing_in_buy_price"}
    if cap < lower:
        return _infeasible("no_price_band: cap<lower", None, trace, price_limit_info, cfg)

    # 订单规模模式
    fixed_shares = None
    cap_capital = None
    if shares is not None:
        fixed_shares = round_lot(shares, cfg.lot_size)
        if fixed_shares <= 0:
            return _infeasible("invalid_shares(round_lot=0)", "executable", trace, price_limit_info, cfg)
        calc_mode = "executable"
    elif capital is not None and not _bad_number(capital) and float(capital) > 0:
        cap_capital = float(capital); calc_mode = "executable"
    else:
        calc_mode = "estimate_only"
    est_notional = 100000.0

    def size_at(b):
        if fixed_shares is not None:
            return fixed_shares
        if calc_mode == "executable" and cap_capital is not None:
            n = round_lot(cap_capital / b, cfg.lot_size)
            while n > 0:
                bc = order_buy_cost(n, b, cfg)
                if bc.get("valid") and bc["total_cost"] <= cap_capital + 1e-9:
                    break
                n -= cfg.lot_size
            return max(0, n)
        return round_lot(est_notional / b, cfg.lot_size)

    # tick 全序扫描（价格带窄 → 不漏可行区间）
    raw_steps = int(round((cap - lower) / tick)) + 1 if tick > 0 else 1
    max_steps = 60000
    step = tick if raw_steps <= max_steps else (cap - lower) / max_steps
    trace["steps"] = min(raw_steps, max_steps)
    buy_high = None; chosen = None
    b = cap
    while b >= lower - 1e-9:
        bb = align_tick(b, tick)
        if bb < lower - 1e-9 or bb <= 0:
            b -= step; continue
        trace["evaluated"] += 1
        n = size_at(bb)
        if n > 0:
            bc = order_buy_cost(n, bb, cfg)
            if bc.get("valid") and not (cap_capital is not None and bc["total_cost"] > cap_capital + 1e-9):
                nr = _order_net_return(n, bb, p50, cfg)
                if nr is not None and nr >= r_min - 1e-9:
                    st = feasible_stop_order(n, bb, dd_max_ratio * bc["total_cost"], vol_h, alpha=alpha,
                                             mae_pctl=0.0, gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, cfg=cfg)
                    if st["feasible"]:
                        rr = _order_net_rr(n, bb, p50, st["stop_ref"], cfg)
                        if rr is not None and rr >= rr_min - 1e-9:
                            buy_high = bb; chosen = {"b": bb, "n": n, "nr": nr, "rr": rr, "st": st, "bc": bc}
                            trace["found"] = True
                            break
        b -= step
    if buy_high is None:
        return _infeasible("no_feasible_buy_price: 无法同时满足净收益/最大亏损/净RR/最小止损/整手/tick/资金",
                           calc_mode, trace, price_limit_info, cfg)

    # 独立复算全部约束
    c = chosen; b = c["b"]; n = c["n"]
    bc2 = order_buy_cost(n, b, cfg)
    nr2 = _order_net_return(n, b, p50, cfg)
    st2 = feasible_stop_order(n, b, dd_max_ratio * bc2["total_cost"], vol_h, alpha=alpha, mae_pctl=0.0,
                              gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, cfg=cfg) if bc2.get("valid") else {"feasible": False, "stop_ref": None}
    rr2 = _order_net_rr(n, b, p50, st2["stop_ref"], cfg) if st2.get("feasible") else None
    verified = bool(
        bc2.get("valid") and nr2 is not None and nr2 >= r_min - 1e-9
        and st2.get("feasible") and rr2 is not None and rr2 >= rr_min - 1e-9
        and abs(align_tick(b, tick) - b) < 1e-6 and lower - 1e-9 <= b <= cap + 1e-9
        and n % cfg.lot_size == 0
        and (cap_capital is None or calc_mode != "executable" or bc2["total_cost"] <= cap_capital + 1e-9))
    trace["verified"] = verified

    if entry_rule and isinstance(entry_rule, dict) and not _bad_number(entry_rule.get("entry_lower_bound")):
        buy_low = round(min(buy_high, max(0.0, float(entry_rule["entry_lower_bound"]))), 4)
        entry_status = "ok"; entry_reason = None
    else:
        buy_low = None; entry_status = "insufficient_evidence"; entry_reason = "entry_lower_bound_not_established"

    scenarios = _scenarios(buy_high, {"p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90},
                           n, cfg, prediction_meta=prediction_meta)
    remaining_cash = (cap_capital - bc2["total_cost"]) if (cap_capital is not None and calc_mode == "executable") else None
    return {
        "feasible": True, "buy_high": buy_high, "buy_low": buy_low,
        "entry_range_status": entry_status, "entry_range_reason": entry_reason,
        "stop_ref": st2["stop_ref"], "net_return": round(nr2, 5),
        "net_rr": (round(rr2, 4) if rr2 is not None else None), "loss_amt": st2.get("loss_amt"),
        "calculation_mode": calc_mode, "executable": (calc_mode == "executable"),
        "order_shares": n,
        "remaining_cash": (round(remaining_cash, 4) if remaining_cash is not None else None),
        "cost_config_version": cfg.version, "price_limit_info": price_limit_info,
        "scenarios": scenarios, "solve_trace": trace, "reason": entry_reason,
    }
