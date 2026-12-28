"""买入决策「数学层」纯函数 + 第四轮 P0-03 / P1-02 整改。

!!! 仅数学公式层：不读库、不预测、不落快照。

第四轮修订：
- P0-03 订单规模与成本真实性分离：
  * ``order_size_status`` ∈ {provided_shares, provided_capital, estimated_size, invalid_size}
  * ``cost_status`` ∈ {broker_verified, user_confirmed, user_configured, estimated_default, server_managed_default, missing}
  * ``executable`` 仅当「股数合法 + 资金足够 + 整手 + 真实成本已确认(broker_verified/user_configured)
    + 成本版本有效 + 市场规则确认 + 涨跌停规则确认 + tick 对齐 + 全部成本按真实配置计算」时才为 True。
    默认 TradingCostConfig 标记 estimated_default → 绝不可标记为 executable。
  * 小数股/负/零/NaN/Inf 在 round_lot 之前拒绝，不静默截断。
  * 每笔决策输出 cost_config_version/cost_status/commission/stamp_tax/transfer_fee/buy_slippage/sell_slippage/fixed_fee。
- P1-02 求解器 fail-closed：
  * 独立复算全部约束；``verified=False`` → 返回 feasible=False、buy_high=None、reason=solver_verification_failed。
  * tick 数超过上限 → solver_status="resolution_limit_exceeded"，不静默降采样仍宣称最优。

legacy 比例函数在 decision/legacy_costs.py（生产不导入）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

_ALLOWED_SECURITY_TYPES = {"stock", "etf", "lof", "fund", "bond", "reit", "index", "bse_stock"}
_ALLOWED_MARKETS = {"cn_a_share", "sh", "sz", "bj", "cn"}
# P0-01（增量13.9）：统一成本状态枚举，消除 server_managed_default 与数学层枚举的冲突。
#   broker_verified / user_confirmed  → 已核验（可参与“真实可执行”判定；券商核验与用户确认严格区分）
#   user_configured                   → user_confirmed 的历史别名（保留兼容，归入已核验）
#   server_managed_default            → 服务器版本化默认成本（估算，绝不可 executable）
#   estimated_default                 → 估算默认（不可 executable）
#   missing                           → 未配置
_ALLOWED_COST_STATUS = {"broker_verified", "user_confirmed", "user_configured",
                        "estimated_default", "server_managed_default", "missing"}
_VERIFIED_COST_STATUS = {"broker_verified", "user_confirmed", "user_configured"}


@dataclass
class TradingCostConfig:
    """可版本化的 A 股订单级交易成本/交易单位规则。默认=估算假设（estimated_default）。"""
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
    cost_status: str = "estimated_default"      # broker_verified / user_configured / estimated_default / missing

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MarketRuleEvidence:
    """P0-03：市场交易规则证据（真实、可追溯，非仅状态字符串）。"""
    exchange: str = ""
    board: str = ""
    security_type: str = "stock"
    st_status: str = ""
    listing_date: str = ""
    price_limit_rule_version: str = ""
    effective_date: str = ""
    data_source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TradingCostEvidence:
    """P0-03：券商/用户交易成本证据（真实费率来源，而非仅 cost_status 字符串）。"""
    broker_or_account_source: str = ""
    commission_rate: float | None = None
    commission_min: float | None = None
    stamp_tax_rate: float | None = None
    transfer_fee_rate: float | None = None
    buy_slippage_rate: float | None = None
    sell_slippage_rate: float | None = None
    config_version: str = ""
    effective_date: str = ""
    confirmed_status: str = ""   # broker_verified / user_confirmed

    def to_dict(self) -> dict:
        return asdict(self)


def _ev_dict(ev):
    if ev is None:
        return {}
    if hasattr(ev, "to_dict"):
        return ev.to_dict()
    return ev if isinstance(ev, dict) else {}


def market_rule_confirmed(ev) -> bool:
    """市场规则证据齐全（交易所/板块/涨跌停规则版本/生效日/来源）。"""
    d = _ev_dict(ev)
    return all(str(d.get(k) or "").strip() for k in
               ("exchange", "board", "price_limit_rule_version", "effective_date", "data_source"))


def cost_evidence_confirmed(ev) -> bool:
    """交易成本证据齐全（真实费率来源 + 确认状态 + 版本 + 费率）。"""
    d = _ev_dict(ev)
    if str(d.get("confirmed_status") or "") not in ("broker_verified", "user_confirmed"):
        return False
    if not str(d.get("config_version") or "").strip():
        return False
    # P0-03：必须提供真实费率来源（券商/账户），不能只有状态字符串
    if not str(d.get("broker_or_account_source") or "").strip():
        return False
    # P0-03：佣金比例 / 最低佣金 / 印花税 / 过户费 均为必填数值
    for k in ("commission_rate", "commission_min", "stamp_tax_rate", "transfer_fee_rate"):
        if d.get(k) is None or _bad_number(d.get(k)):
            return False
    return True


def cost_evidence_binding(ev, cfg) -> tuple:
    """P0-03：证据费率与实际计算所用 TradingCostConfig 逐项绑定校验。返回 (ok, issues)。

    规则：证据中「提供了」的数值型成本字段必须与 cfg 完全一致；effective_date 必须存在。
    证据未提供的字段不臆造（不参与绑定）。用于拒绝「证据对象与实际计费配置不一致」。
    """
    d = _ev_dict(ev)
    if not d:
        return False, ["no_cost_evidence"]
    issues = []
    if not str(d.get("effective_date") or "").strip():
        issues.append("effective_date_missing")
    for evk, cfgk in (("commission_rate", "commission_rate"), ("commission_min", "commission_min"),
                      ("stamp_tax_rate", "stamp_tax_rate"), ("transfer_fee_rate", "transfer_fee_rate"),
                      ("buy_slippage_rate", "buy_slippage_rate"), ("sell_slippage_rate", "sell_slippage_rate")):
        v = d.get(evk)
        if v is None:
            continue
        if _bad_number(v):
            issues.append("invalid_%s" % evk); continue
        cv = getattr(cfg, cfgk, None)
        if cv is None or _bad_number(cv) or abs(float(v) - float(cv)) > 1e-12:
            issues.append("mismatch_%s(evidence=%s,config=%s)" % (evk, v, cv))
    return (len(issues) == 0), issues


def market_rule_matches(ev, board, is_st, security_type="stock") -> tuple:
    """P0-03：市场规则证据与「实际参与计算」的板块/ST/证券类型绑定校验。返回 (ok, issues)。"""
    d = _ev_dict(ev)
    if not market_rule_confirmed(ev):
        return False, ["market_rule_evidence_missing"]
    issues = []
    if str(d.get("board") or "").strip().lower() != str(board or "").strip().lower():
        issues.append("board_mismatch(evidence=%s,calc=%s)" % (d.get("board"), board))
    if is_st and not str(d.get("st_status") or "").strip():
        issues.append("st_status_missing_for_st")
    st = str(d.get("st_status") or "").strip().lower()
    if st:
        ev_is_st = st in ("st", "*st", "yes", "true", "1")
        if ev_is_st != bool(is_st):
            issues.append("st_status_mismatch(evidence=%s,calc_is_st=%s)" % (d.get("st_status"), is_st))
    ev_sec = str(d.get("security_type") or "").strip().lower()
    if ev_sec and ev_sec != str(security_type or "").strip().lower():
        issues.append("security_type_mismatch(evidence=%s,calc=%s)" % (d.get("security_type"), security_type))
    return (len(issues) == 0), issues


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


def validate_shares_for_order(shares, lot_size) -> tuple:
    """在 round_lot 之前校验原始 shares（不静默截断/取整）。返回 (order_size_status, errors)。

    provided_shares 表示原始股数合法且为整手；非整手→invalid_size（除非调用方显式要求取整）。
    """
    if _bad_number(shares):
        return "invalid_size", ["invalid_shares"]
    f = float(shares)
    if f != int(f):
        return "invalid_size", ["non_integer_shares"]
    n = int(shares)
    if n <= 0:
        return "invalid_size", ["non_positive_shares"]
    if lot_size and n % int(lot_size) != 0:
        return "invalid_size", ["not_whole_lot(%d not multiple of %d)" % (n, int(lot_size))]
    return "provided_shares", []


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
    if cfg.cost_status not in _ALLOWED_COST_STATUS:
        errors.append("invalid_cost_status(%s)" % cfg.cost_status)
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


# ---------------- 订单级成本 ----------------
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
            "cost_config_version": cfg.version, "cost_status": cfg.cost_status}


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
            "net_proceeds": round(amount - fees, 4), "cost_config_version": cfg.version,
            "cost_status": cfg.cost_status}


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
            "cost_config_version": cfg.version, "cost_status": cfg.cost_status}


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


# ---------------- 分位数校验 ----------------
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


# ---------------- 涨跌停带 ----------------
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


def _infeasible(reason, calc_mode=None, trace=None, price_limit_info=None, cfg=None,
                order_size_status=None, solver_status=None, extra=None):
    d = {"feasible": False, "buy_high": None, "buy_low": None, "stop_ref": None,
         "entry_range_status": "insufficient_evidence", "calculation_mode": calc_mode,
         "executable": False, "scenarios": None, "solve_trace": trace,
         "price_limit_info": price_limit_info, "cost_config_version": (cfg.version if cfg else None),
         "cost_status": (cfg.cost_status if cfg else None),
         "order_size_status": order_size_status, "solver_status": solver_status, "reason": reason,
         "exit_plan": None, "decision_status": "BLOCKED"}
    if extra:
        d.update(extra)
    return d


_MAX_TICK_STEPS = 60000


def build_exit_plan(buy_price, quantiles, shares, cfg, stop_ref,
                    horizon_days=None, time_exit_date=None, trade_date=None) -> dict:
    """P0-04：由买入价 + 预测分位 + 成本，构建「卖出/退出」决策（不能只有买入区间）。

    - take_profit_1 = P75（较乐观终点情景）；take_profit_2 = P90（高分位终点情景）——
      它们是持有期「终点」情景目标价，不等于持有期间能触及的最高价，也不保证成交；
    - preferred_sell_price = P50（预测终点中位数）；
    - stop_loss_price = 求解器独立推导的 stop_ref（非用 P10 冒充）；
    - breakeven_sell_price = 覆盖双边成本后的保本卖出价；
    - 缺分位 → status=insufficient_evidence，绝不伪造推荐价。
    """
    p50 = quantiles.get("p50"); p75 = quantiles.get("p75"); p90 = quantiles.get("p90")
    plan = {"horizon_days": horizon_days, "time_exit_date": time_exit_date,
            "stop_loss_price": (round(float(stop_ref), 4) if not _bad_number(stop_ref) else None),
            "take_profit_1": None, "take_profit_2": None, "preferred_sell_price": None,
            "breakeven_sell_price": None, "status": "insufficient_evidence", "reasons": [],
            "note": "P75/P90 为持有期终点乐观/高分位情景，非持有期间最高价；止盈目标不保证成交。"}
    if shares and not _bad_number(buy_price) and int(shares) > 0:
        b = order_buy_cost(int(shares), float(buy_price), cfg)
        if b.get("valid"):
            # P1-03（增量15.1）：保本价必须用订单级真实成本求解（含卖出端 commission_min），
            # 不能只用比例近似（小金额/最低佣金下会算低，导致“保本价”实际净收益为负）。
            _c = cfg or TradingCostConfig()
            _tick = _c.tick_size if (_c.tick_size and not _bad_number(_c.tick_size)) else 0.01
            _n = int(shares)
            _total_buy = b["total_cost"]
            _frac = (float(_c.commission_rate) + float(_c.stamp_tax_rate)
                     + float(_c.transfer_fee_rate) + float(_sell_slip(_c)))
            _guess = _total_buy / (_n * max(1e-9, (1.0 - _frac)))
            _P = align_tick(_guess, _tick)
            if _P <= 0:
                _P = _tick

            def _sat(pp):
                _sp = order_sell_proceeds(_n, pp, _c)
                return bool(_sp.get("valid") and _sp.get("net_proceeds", -1e18) >= _total_buy - 1e-9)

            _g = 0
            while not _sat(_P) and _g < 200000:      # 向上找到满足成本约束的价格
                _P = round(_P + _tick, 6); _g += 1
            _g = 0
            while (_P - _tick) > 1e-9 and _sat(round(_P - _tick, 6)) and _g < 200000:  # 向下取最低合法 tick
                _P = round(_P - _tick, 6); _g += 1
            plan["breakeven_sell_price"] = round(_P, 4)
            _pnl = order_net_pnl(_n, float(buy_price), _P, _c)   # 独立复算
            plan["breakeven_recheck"] = {
                "sell_price": round(_P, 4), "net_pnl": _pnl.get("net_pnl"),
                "satisfies": bool(_pnl.get("valid") and _pnl.get("net_pnl") is not None
                                  and float(_pnl["net_pnl"]) >= -1e-6),
                "next_lower_tick_fails": (not _sat(round(_P - _tick, 6))) if (_P - _tick) > 1e-9 else True,
                "buy_total_cost": _total_buy, "tick": _tick,
            }
    plan["take_profit_1"] = (round(float(p75), 4) if not _bad_number(p75) else None)
    plan["take_profit_2"] = (round(float(p90), 4) if not _bad_number(p90) else None)
    plan["preferred_sell_price"] = (round(float(p50), 4) if not _bad_number(p50) else None)
    # P0-04：time_exit_date 优先由交易日历按 horizon 推导（trade_date 作为锚点）
    if time_exit_date is None and horizon_days is not None and trade_date is not None:
        try:
            from .. import trading_calendar as _tcal
            _te = _tcal.next_trading_day(str(trade_date), int(horizon_days))
            if _te:
                time_exit_date = _te
                plan["time_exit_date"] = _te
        except Exception:
            pass
    missing = []
    if plan["stop_loss_price"] is None: missing.append("stop_loss_price")
    if plan["preferred_sell_price"] is None: missing.append("preferred_sell_price(P50)")
    if plan["take_profit_1"] is None: missing.append("take_profit_1(P75)")
    if plan["take_profit_2"] is None: missing.append("take_profit_2(P90)")
    # P0-04：没有明确 horizon 或 time_exit 时不得 ready（避免无持有期退出规则的"可执行"）
    if horizon_days is None and not plan.get("time_exit_date"):
        missing.append("horizon_or_time_exit")
    if missing:
        plan["reasons"] = ["missing:%s" % m for m in missing]
    else:
        plan["status"] = "ready"
    return plan


def solve_buy_range(p0, p50, p10, r_min, dd_max_ratio, vol_h, alpha=1.5, rr_min=1.5,
                    gap_ratio=0.0, min_stop_dist=0.03, costs=None,
                    p25=None, p75=None, p90=None, *, capital=None, shares=None, mae_pctl=None,
                    cfg: TradingCostConfig | None = None, entry_rule=None, prediction_meta=None,
                    prev_close=None, board=None, is_st=False, allow_lot_rounding=False,
                    market_rule_evidence=None, cost_evidence=None, horizon_days=None, time_exit_date=None) -> dict:
    """买入区间求解（第四轮 P0-03 规模/成本真实性 + P1-02 fail-closed）。"""
    cfg = cfg or TradingCostConfig()
    cost_status = cfg.cost_status
    # 增量13 P1-01：真实持有期路径 MAE 纳入买入价/止损；缺失时不得假装 0（0 仅作 legacy 估算并显式标记）
    _mae_missing = (mae_pctl is None) or _bad_number(mae_pctl)
    _mae_eff = 0.0 if _mae_missing else max(0.0, float(mae_pctl))
    for nm, v in (("p0", p0), ("p50", p50)):
        if _bad_number(v) or float(v) <= 0:
            return _infeasible("invalid_input(%s)" % nm, cfg=cfg, order_size_status="invalid_size",
                               solver_status="invalid_input")
    if not _bad_number(p10) and float(p10) <= 0:
        return _infeasible("invalid_input(p10)", cfg=cfg, order_size_status="invalid_size",
                           solver_status="invalid_input")
    cfg_errs = validate_cost_config(cfg)
    if cfg_errs:
        return _infeasible("invalid_cost_config:%s" % ",".join(cfg_errs), cfg=cfg,
                           order_size_status="invalid_size", solver_status="invalid_config")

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
    _market_rule_confirmed = market_rule_confirmed(market_rule_evidence)
    _cost_evidence_confirmed = cost_evidence_confirmed(cost_evidence)
    # P0-03：把「证据对象」与「实际参与计算的规则/成本配置」绑定校验（拒绝只填字符串冒充证据）
    _market_rule_ok, _market_rule_issues = market_rule_matches(market_rule_evidence, board, is_st, cfg.security_type)
    _cost_binding_ok, _cost_binding_issues = (
        cost_evidence_binding(cost_evidence, cfg) if _cost_evidence_confirmed else (False, ["cost_evidence_unconfirmed"]))
    price_limit_confirmed = (ref_src == "prev_close") and _market_rule_confirmed
    price_limit_info = {"prev_close": (None if _bad_number(prev_close) else float(prev_close)),
                        "limit_pct": limit_pct, "lower": round(lower, 4), "upper": round(upper, 4),
                        "reference_price": round(ref, 4), "reference_source": ref_src,
                        "market_rule_confirmed": _market_rule_confirmed,
                        "price_limit_rules_confirmed": price_limit_confirmed}
    trace = {"cap": round(cap, 6), "lower": round(lower, 6), "tick": tick, "steps": 0,
             "evaluated": 0, "found": False, "verified": False,
             "rejection_counts": {}, "last_rejection": None,
             "monotonic": "net_return_decreasing_in_buy_price"}
    if cap < lower:
        return _infeasible("no_price_band: cap<lower", None, trace, price_limit_info, cfg,
                           solver_status="no_price_band")

    # 订单规模：原始 shares 先校验（不静默截断/取整）
    fixed_shares = None
    cap_capital = None
    if shares is not None:
        oss, s_err = validate_shares_for_order(shares, cfg.lot_size)
        if oss == "invalid_size":
            if allow_lot_rounding and not any("non_integer" in e or "invalid_shares" in e
                                              or "non_positive" in e for e in s_err):
                fixed_shares = round_lot(shares, cfg.lot_size)
                if fixed_shares <= 0:
                    return _infeasible("invalid_shares(round_lot=0)", "executable", trace,
                                       price_limit_info, cfg, order_size_status="invalid_size",
                                       solver_status="invalid_size")
                order_size_status = "provided_shares"
            else:
                return _infeasible("invalid_order_size:%s" % ",".join(s_err), "executable", trace,
                                   price_limit_info, cfg, order_size_status="invalid_size",
                                   solver_status="invalid_size")
        else:
            fixed_shares = int(shares); order_size_status = "provided_shares"
        calc_mode = "executable"
    elif capital is not None and not _bad_number(capital) and float(capital) > 0:
        cap_capital = float(capital); order_size_status = "provided_capital"; calc_mode = "executable"
    else:
        order_size_status = "estimated_size"; calc_mode = "estimate_only"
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

    raw_steps = int(round((cap - lower) / tick)) + 1 if tick > 0 else 1
    if raw_steps > _MAX_TICK_STEPS:
        # 不静默降采样后仍宣称最优 → 显式 resolution_limit_exceeded
        return _infeasible("resolution_limit_exceeded: 价格带 tick 数 %d > 上限 %d，拒绝宣称精确最优价"
                           % (raw_steps, _MAX_TICK_STEPS), calc_mode, trace, price_limit_info, cfg,
                           order_size_status=order_size_status, solver_status="resolution_limit_exceeded")
    step = tick
    trace["steps"] = raw_steps
    buy_high = None; chosen = None
    b = cap
    while b >= lower - 1e-9:
        bb = align_tick(b, tick)
        if bb < lower - 1e-9 or bb <= 0:
            b -= step; continue
        trace["evaluated"] += 1
        n = size_at(bb)
        rejection = None
        if n > 0:
            bc = order_buy_cost(n, bb, cfg)
            if bc.get("valid") and not (cap_capital is not None and bc["total_cost"] > cap_capital + 1e-9):
                nr = _order_net_return(n, bb, p50, cfg)
                if nr is not None and nr >= r_min - 1e-9:
                    st = feasible_stop_order(n, bb, dd_max_ratio * bc["total_cost"], vol_h, alpha=alpha,
                                             mae_pctl=_mae_eff, gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, cfg=cfg)
                    if st["feasible"]:
                        rr = _order_net_rr(n, bb, p50, st["stop_ref"], cfg)
                        if rr is not None and rr >= rr_min - 1e-9:
                            buy_high = bb; chosen = {"b": bb, "n": n, "nr": nr, "rr": rr, "st": st, "bc": bc}
                            trace["found"] = True
                            break
                        rejection = "net_rr_below_min"
                    else:
                        rejection = "stop_distance_or_max_loss_infeasible"
                else:
                    rejection = "p50_net_return_below_min"
            else:
                rejection = "order_cost_invalid_or_capital_exceeded"
        else:
            rejection = "zero_round_lot_shares"
        if rejection:
            counts = trace["rejection_counts"]
            counts[rejection] = int(counts.get(rejection, 0)) + 1
            trace["last_rejection"] = rejection
        b -= step
    if buy_high is None:
        return _infeasible("no_feasible_buy_price: 无法同时满足净收益/最大亏损/净RR/最小止损/整手/tick/资金",
                           calc_mode, trace, price_limit_info, cfg, order_size_status=order_size_status,
                           solver_status="no_feasible_buy_price")

    # 独立复算全部约束（fail-closed）
    c = chosen; b = c["b"]; n = c["n"]
    bc2 = order_buy_cost(n, b, cfg)
    nr2 = _order_net_return(n, b, p50, cfg)
    st2 = feasible_stop_order(n, b, dd_max_ratio * bc2["total_cost"], vol_h, alpha=alpha, mae_pctl=_mae_eff,
                              gap_ratio=gap_ratio, min_stop_dist=min_stop_dist, cfg=cfg) if bc2.get("valid") else {"feasible": False, "stop_ref": None}
    rr2 = _order_net_rr(n, b, p50, st2["stop_ref"], cfg) if st2.get("feasible") else None
    verified = bool(
        bc2.get("valid") and nr2 is not None and nr2 >= r_min - 1e-9
        and st2.get("feasible") and rr2 is not None and rr2 >= rr_min - 1e-9
        and abs(align_tick(b, tick) - b) < 1e-6 and lower - 1e-9 <= b <= cap + 1e-9
        and n % cfg.lot_size == 0
        and (cap_capital is None or calc_mode != "executable" or bc2["total_cost"] <= cap_capital + 1e-9))
    trace["verified"] = verified
    if not verified:
        return _infeasible("solver_verification_failed: 独立复算未通过，拒绝返回可行买入价",
                           calc_mode, trace, price_limit_info, cfg, order_size_status=order_size_status,
                           solver_status="solver_verification_failed")

    if entry_rule and isinstance(entry_rule, dict) and not _bad_number(entry_rule.get("entry_lower_bound")):
        buy_low = round(min(buy_high, max(0.0, float(entry_rule["entry_lower_bound"]))), 4)
        entry_status = "ok"; entry_reason = None
    else:
        buy_low = None; entry_status = "insufficient_evidence"; entry_reason = "entry_lower_bound_not_established"

    scenarios = _scenarios(buy_high, {"p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90},
                           n, cfg, prediction_meta=prediction_meta)
    remaining_cash = (cap_capital - bc2["total_cost"]) if (cap_capital is not None and calc_mode == "executable") else None
    # executable：仅当真实成本已确认 + 规模合法 + 资金足够 + 规则确认 + 复算通过
    _exe_reasons = []
    if calc_mode != "executable":
        _exe_reasons.append("not_executable_order_size")
    if order_size_status not in ("provided_shares", "provided_capital"):
        _exe_reasons.append("order_size_not_provided")
    if cost_status not in _VERIFIED_COST_STATUS:
        _exe_reasons.append("cost_status_not_verified(%s)" % cost_status)
    if not _market_rule_confirmed:
        _exe_reasons.append("market_rule_evidence_missing")
    elif not _market_rule_ok:
        _exe_reasons.append("market_rule_evidence_mismatch:%s" % ",".join(_market_rule_issues))
    if not _cost_evidence_confirmed:
        _exe_reasons.append("trading_cost_evidence_missing")
    elif not _cost_binding_ok:
        _exe_reasons.append("trading_cost_evidence_mismatch:%s" % ",".join(_cost_binding_issues))
    if buy_low is None:
        _exe_reasons.append("entry_lower_bound_not_established")
    if not verified:
        _exe_reasons.append("solver_verification_failed")
    # P0-02（本轮）：分离「正式可推荐(decision_ready)」与「实时执行资格(executable/LIVE)」。
    # 涨跌停合法下沿不再充当 entry；无经验证入场模型(validated_entry_low)时 buy_low=None → executable=False（不 LIVE_READY）；
    # 但成本/规则/规模/复算等正式证据齐备时，仍可作为 MAX_ACCEPTABLE_ONLY 的正式推荐参与周期选择与决策。
    _formal_ready = bool(
        calc_mode == "executable"
        and order_size_status in ("provided_shares", "provided_capital")
        and cost_status in _VERIFIED_COST_STATUS
        and price_limit_confirmed
        and _market_rule_ok and _cost_evidence_confirmed and _cost_binding_ok
        and verified)
    executable = bool(_formal_ready and buy_low is not None)
    sell = order_sell_proceeds(n, p50, cfg)
    return {
        "feasible": True, "buy_high": buy_high, "buy_low": buy_low,
        "entry_range_status": entry_status, "entry_range_reason": entry_reason,
        "stop_ref": st2["stop_ref"], "net_return": round(nr2, 5),
        "net_rr": (round(rr2, 4) if rr2 is not None else None), "loss_amt": st2.get("loss_amt"),
        "calculation_mode": calc_mode, "executable": executable,
        "decision_ready": _formal_ready,
        "execution_ready": executable,
        "market_rule_confirmed": _market_rule_confirmed,
        "cost_evidence_confirmed": _cost_evidence_confirmed,
        "executable_reasons": _exe_reasons,
        "order_size_status": order_size_status, "cost_status": cost_status,
        "mae_pctl_used": round(_mae_eff, 6), "mae_evidence_missing": _mae_missing,
        "solver_status": "ok",
        "order_shares": n,
        "remaining_cash": (round(remaining_cash, 4) if remaining_cash is not None else None),
        "cost_config_version": cfg.version, "price_limit_info": price_limit_info,
        "cost_breakdown": {
            "commission_buy": bc2.get("commission"), "commission_sell": sell.get("commission"),
            "stamp_tax": sell.get("stamp_tax"), "transfer_fee_buy": bc2.get("transfer"),
            "transfer_fee_sell": sell.get("transfer"), "buy_slippage": bc2.get("slippage"),
            "sell_slippage": sell.get("slippage"), "fixed_fee": bc2.get("fixed"),
        },
        "scenarios": scenarios, "solve_trace": trace, "reason": entry_reason,
        "exit_plan": build_exit_plan(buy_high, {"p50": p50, "p75": p75, "p90": p90}, n, cfg, st2["stop_ref"],
                                    horizon_days=horizon_days, time_exit_date=time_exit_date),
        "decision_status": ("READY" if _formal_ready else "ESTIMATE_ONLY"),
    }


# ===================== 增量34 · 分批卖出数学 + 证据门槛（P1） =====================
def build_exit_tranches(buy_price, shares, tranches, cfg: TradingCostConfig | None = None, *,
                        buy_date=None, sell_dates=None, board=None, is_st=False,
                        prev_close=None, limit_pct=None, gap_ratio=0.0):
    """P1 · 分批卖出计算：每档价格/股数/剩余/毛利润/成本/净利润 + 已实现收益 + 剩余持仓未实现状态。

    收益口径（明确，不得混淆）：
      - realized_net_profit：仅「已成交档位」净利润之和，不含剩余持仓。
      - realized_net_return_on_invested_cost = realized_net_profit / buy_total_cost
        —— 相对【整笔初始投入成本】的已实现收益率；remaining>0 时**不是**整笔持仓最终收益率。
      - remaining：remaining_shares / remaining_cost_basis / unrealized_pnl(None, 需当前市价) / unrealized_status。
    成交假设：档位价被「触及即按该价成交」的估算假设，**非真实成交**；fill_probability 未建模（None）。
    不得伪造成交概率或推荐分批比例（推荐比例见 research_exit_split_status，无真实 OOS 即 BLOCKED）。
    A 股规则：整手取整（末档含零股）；T+1（卖出日≤买入日→该档 t1_blocked）；涨跌停越界→unfillable；跳空仅记录。
    输入校验：空 tranches / ratio 非数/≤0/>1 / 非末档 ratio 之和>1 → status=invalid_input，不生成易误解数量。
    """
    cfg = cfg or TradingCostConfig()
    out = {"buy_price": (round(float(buy_price), 4) if not _bad_number(buy_price) else None),
           "total_shares": (int(shares) if not _bad_number(shares) else None),
           "tranches": [], "status": "ok", "reasons": [],
           "fill_assumption": "档位价被触及即按该价成交的估算假设（非真实成交）；fill_probability 未建模",
           "fill_probability": None,
           "board": board, "is_st": is_st, "gap_ratio": gap_ratio}
    if (_bad_number(buy_price) or float(buy_price) <= 0
            or _bad_number(shares) or int(shares) <= 0):
        out["status"] = "invalid_input"; out["reasons"] = ["invalid_input"]; return out
    tier_list = tranches or []
    if not isinstance(tier_list, list) or len(tier_list) == 0:
        out["status"] = "invalid_input"; out["reasons"] = ["empty_tranches"]; return out
    n = len(tier_list)
    nonlast_sum = 0.0
    for i, t in enumerate(tier_list):
        if not isinstance(t, dict):
            out["status"] = "invalid_input"; out["reasons"] = ["tranche_%d_not_object" % i]; return out
        if i == n - 1:
            continue
        r = t.get("ratio")
        if r is None or _bad_number(r) or float(r) <= 0 or float(r) > 1:
            out["status"] = "invalid_input"
            out["reasons"] = ["tranche_%d_invalid_ratio(%r)" % (i, r)]; return out
        nonlast_sum += float(r)
    if nonlast_sum > 1 + 1e-9:
        out["status"] = "invalid_input"
        out["reasons"] = ["nonlast_ratio_sum_exceeds_1(%.4f)" % nonlast_sum]; return out

    total = int(shares); buy_price = float(buy_price)
    bc = order_buy_cost(total, buy_price, cfg)
    if not bc.get("valid"):
        out["status"] = "invalid_cost"; out["reasons"] = bc.get("errors", []); return out
    buy_total = bc["total_cost"]
    out["buy_total_cost"] = buy_total

    try:
        lp = _limit_pct(board, is_st, cfg, cfg.security_type)
    except Exception:
        lp = float(limit_pct) if (limit_pct is not None and not _bad_number(limit_pct)) else cfg.price_limit_pct
    if limit_pct is not None and not _bad_number(limit_pct):
        lp = float(limit_pct)
    upper = (float(prev_close) * (1 + lp)) if (prev_close is not None and not _bad_number(prev_close)) else None
    lower = (float(prev_close) * (1 - lp)) if (prev_close is not None and not _bad_number(prev_close)) else None

    remaining = total
    for i, t in enumerate(tier_list):
        price = t.get("price"); ratio = t.get("ratio")
        if _bad_number(price) or float(price) <= 0:
            out["reasons"].append("tranche_%d_invalid_price" % i); continue
        price = align_tick(float(price), cfg.tick_size)
        if i == n - 1:
            s = remaining
        else:
            s = min(remaining, round_lot(max(0.0, total * float(ratio)), cfg.lot_size))
        s = int(s)
        if s <= 0:
            continue
        t1_blocked = False
        if buy_date is not None and sell_dates is not None and i < len(sell_dates) and sell_dates[i]:
            try:
                t1_blocked = str(sell_dates[i]) <= str(buy_date)
            except Exception:
                t1_blocked = False
        unfillable = bool(upper is not None and (price > upper + 1e-9 or price < lower - 1e-9))
        gross = round((price - buy_price) * s, 4)
        buy_cost_alloc = round(buy_total * (s / float(total)), 4) if total else 0.0
        if t1_blocked or unfillable:
            out["tranches"].append({
                "tier": i, "sell_price": round(price, 4), "shares": s,
                "remaining_after": remaining, "filled": False,
                "blocked_reason": ("t1_blocked" if t1_blocked else "price_outside_limit_band"),
                "gross_profit": None, "net_profit": None})
            continue
        sell = order_sell_proceeds(s, price, cfg)
        if not sell.get("valid"):
            out["tranches"].append({
                "tier": i, "sell_price": round(price, 4), "shares": s,
                "remaining_after": remaining, "filled": False,
                "blocked_reason": "invalid_sell(%s)" % (sell.get("errors"),),
                "gross_profit": None, "net_profit": None})
            continue
        net_tier = round(sell["net_proceeds"] - buy_cost_alloc, 4)
        remaining -= s
        out["tranches"].append({
            "tier": i, "sell_price": round(price, 4), "shares": s,
            "remaining_after": remaining, "filled": True,
            "gross_profit": gross, "net_profit": net_tier,
            "buy_cost_alloc": buy_cost_alloc, "net_proceeds": sell["net_proceeds"],
            "sell_fees": {"commission": sell["commission"], "stamp_tax": sell["stamp_tax"],
                          "transfer": sell["transfer"], "slippage": sell["slippage"],
                          "fixed": sell["fixed"]}})

    filled_shares = sum(t["shares"] for t in out["tranches"] if t.get("filled"))
    realized_net = round(sum((t.get("net_profit") or 0.0) for t in out["tranches"] if t.get("filled")), 4)
    remaining_cost_basis = round(buy_total * (remaining / float(total)), 4) if total else 0.0
    out["filled_shares"] = filled_shares
    out["remaining_shares"] = remaining
    out["realized_net_profit"] = realized_net
    out["realized_net_return_on_invested_cost"] = (round(realized_net / buy_total, 6) if buy_total else None)
    # 兼容字段（= 已实现部分；remaining>0 时非最终收益率，语义见 total_net_return_semantics）
    out["total_net_profit"] = realized_net
    out["total_net_return"] = out["realized_net_return_on_invested_cost"]
    out["total_net_return_semantics"] = ("realized_net_profit / buy_total_cost；仅已成交部分，"
                                         "remaining>0 时不是整笔持仓最终收益率")
    out["remaining"] = {
        "remaining_shares": remaining,
        "remaining_cost_basis": remaining_cost_basis,
        "unrealized_pnl": None,
        "unrealized_status": ("not_evaluated_needs_current_price" if remaining > 0 else "no_remaining"),
        "note": ("剩余持仓未实现盈亏需当前市价评估，本函数不并入已实现收益" if remaining > 0 else None),
    }
    out["final_position_status"] = ("fully_closed" if remaining == 0 else "partially_closed")
    out["max_adverse"] = None  # 需真实路径回放，未建模
    if filled_shares == 0:
        out["status"] = "blocked_unfilled"
    elif remaining > 0:
        out["status"] = "partial_filled"
    return out


def research_exit_split_status(has_real_oos_evidence=False, oos_sample_count=0):
    """P1 · 分批卖出比例的证据门槛：无足够真实 OOS 路径回放 → 不推荐具体比例（不伪造最优 50/50）。"""
    if (not has_real_oos_evidence) or int(oos_sample_count or 0) <= 0:
        return {"recommended_ratio": None, "status": "BLOCKED",
                "reason": "无足够真实 OOS 路径回放证据，不得伪造最优分批比例",
                "required_evidence": "真实前向 OOS『一次性 vs 分批』收益对比回放"}
    return {"recommended_ratio": None, "status": "INSUFFICIENT",
            "reason": "仅提供计算能力；正式推荐需专门 OOS 研究结论",
            "oos_sample_count": int(oos_sample_count)}
