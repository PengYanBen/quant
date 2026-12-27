"""Increment 16 — 真实成交模拟 + 交易策略 + 成本 + 基准（RESEARCH / HISTORICAL_REPLAY）。

设计原则（诚实、保守、可复现）：
  - 成交价来自「预测信息 + 明确策略规则」，绝不使用未来最低价/最高价作为买入价；
  - 真实约束：A股 T+1（买入日不可卖）、涨跌停（一字板不可成交）、停牌(volume==0 不可成交)、
    最小价格变动(tick)、整手(100股)、滑点、双边佣金+最低佣金+卖出印花税+过户费；
  - 同一交易日同时触及止盈与止损 → 保守按「止损先成交」处理并标记；
  - 达到期限未触发则时间退出（收盘价成交，停牌则回退到最近可交易日）；
  - 成本模型复用生产 app.prediction.decision.formulas.TradingCostConfig / order_* 函数，保证口径一致。

策略（每个 horizon）：
  策略A 预测区间买入：open∈[P10_close, 最高可接受买入价] 才买入；最高可接受买入价由 P50 终点价减去
        最低要求净收益 r_min 与双边成本反推。open 高于该价→放弃（不追高）；低于 P10→放弃（不在预测区间）。
  策略B 止盈：目标价 = P75 终点收盘；触及后卖出（保守按目标价成交）。
  策略C 止损：止损价 = P10 终点收盘；触及后卖出（跳空低开按更差的 open 成交）。
  策略D 时间退出：到持有期末端按收盘价卖出。
  （naive：预测平坦、无择时信息 → 其策略退化为「总是买入 + 时间退出」，即买入持有；如实报告。）
"""
from __future__ import annotations

from app.prediction.decision import formulas as F

STRATEGY_VERSION = "inc16_strat_v1"
R_MIN = 0.005  # 最低要求净收益（与生产 flat_threshold 对齐）


def default_cfg() -> "F.TradingCostConfig":
    return F.TradingCostConfig()


def _rate_factors(cfg):
    kb = cfg.commission_rate + cfg.transfer_fee_rate + cfg.buy_slippage_rate
    ks = cfg.commission_rate + cfg.stamp_tax_rate + cfg.transfer_fee_rate + cfg.sell_slippage_rate
    return kb, ks


def size_by_cash(cash: float, price: float, cfg) -> int:
    """按整手 + 现金上限计算可买股数（含买入成本，含最低佣金）。不足 1 手返回 0。"""
    if price <= 0:
        return 0
    lot = int(cfg.lot_size)
    max_lots = int(cash // (price * lot))
    while max_lots > 0:
        shares = max_lots * lot
        ob = F.order_buy_cost(shares, price, cfg)
        if ob.get("valid") and ob["total_cost"] <= cash + 1e-9:
            return shares
        max_lots -= 1
    return 0


def _limit_locked(high, low, ref, pct, tick, up=True):
    """一字涨/跌停判定：当日 high==low 且 价格触及 ref*(1±pct)。"""
    if high != low:
        return False
    if up:
        return high >= ref * (1.0 + pct) - tick - 1e-9
    return low <= ref * (1.0 - pct) + tick + 1e-9


def simulate_trade(d, t: int, h: int, pred_targets: dict, cur: float, rule,
                   cfg, cash: float, entry_filter: bool, use_tpsl: bool) -> dict:
    """对单个 (预测日 t, 周期 h) 模拟一笔交易。返回 dict（status=FILLED/NO_TRADE/NO_FILL/NO_EXIT）。"""
    n = len(d)
    e = t + 1
    if e >= n:
        return {"status": "NO_TRADE", "reason": "no_execution_bar"}
    tick = float(cfg.tick_size)
    lim_up = float(rule.limit_up_pct) if getattr(rule, "applies_limit", True) else 0.0
    lim_dn = float(rule.limit_down_pct) if getattr(rule, "applies_limit", True) else 0.0

    row_e = d.iloc[e]
    open_e = float(row_e["open"]); high_e = float(row_e["high"]); low_e = float(row_e["low"])
    vol_e = float(row_e["volume"])
    if vol_e <= 0:
        return {"status": "NO_FILL", "reason": "suspended_at_entry"}
    if _limit_locked(high_e, low_e, cur, lim_up, tick, up=True):
        return {"status": "NO_FILL", "reason": "limit_up_locked_at_entry"}

    # ---- 策略A：预测区间买入（入场过滤） ----
    if entry_filter:
        p50 = float(pred_targets["close"]["p50"]); p10 = float(pred_targets["close"]["p10"])
        kb, ks = _rate_factors(cfg)
        max_buy = p50 * (1 - ks) / (1 + R_MIN) / (1 + kb)
        buy_low = p10
        if open_e > max_buy + 1e-9:
            return {"status": "NO_TRADE", "reason": "open_above_max_buy", "max_buy": round(max_buy, 4), "open": open_e}
        if open_e < buy_low - 1e-9:
            return {"status": "NO_TRADE", "reason": "open_below_buy_range", "buy_low": round(buy_low, 4), "open": open_e}

    shares = size_by_cash(cash, open_e, cfg)
    if shares <= 0:
        return {"status": "NO_TRADE", "reason": "insufficient_cash", "open": open_e}
    buy = F.order_buy_cost(shares, open_e, cfg)
    if not buy.get("valid"):
        return {"status": "NO_TRADE", "reason": "buy_cost_invalid"}
    entry_cost = float(buy["total_cost"])

    tp_price = F.align_tick(float(pred_targets["close"]["p75"]), tick)
    stop_price = F.align_tick(float(pred_targets["close"]["p10"]), tick)

    # ---- 卖出窗口：T+1 最早 t+2；时间退出上限 max(t+h, t+2) ----
    exit_start = t + 2
    exit_deadline = max(t + h, t + 2)
    exit_j = None; exit_reason = None; exit_price = None

    if use_tpsl:
        for j in range(exit_start, min(exit_deadline, n - 1) + 1):
            row = d.iloc[j]
            vol_j = float(row["volume"])
            if vol_j <= 0:
                continue  # 停牌不可卖
            high_j = float(row["high"]); low_j = float(row["low"]); open_j = float(row["open"]); close_j = float(row["close"])
            prev_close_j = float(d.iloc[j - 1]["close"])
            if _limit_locked(high_j, low_j, prev_close_j, lim_dn, tick, up=False):
                continue  # 一字跌停无法卖出
            sl_hit = low_j <= stop_price + 1e-9
            tp_hit = high_j >= tp_price - 1e-9
            if sl_hit:
                # 保守：同日同时触及 → 止损优先；跳空低开按更差 open 成交
                fill = open_j if open_j <= stop_price else stop_price
                exit_j, exit_reason, exit_price = j, "SL", fill
                break
            elif tp_hit:
                fill = tp_price  # 保守：按目标价成交（不假设更好的跳空高开价）
                exit_j, exit_reason, exit_price = j, "TP", fill
                break

    if exit_j is None:
        # 策略D 时间退出：到期限收盘价；停牌回退到最近可交易日
        j = min(exit_deadline, n - 1)
        while j > e and float(d.iloc[j]["volume"]) <= 0:
            j -= 1
        if j <= e:
            return {"status": "NO_EXIT", "reason": "no_tradeable_exit_bar", "shares": shares}
        exit_j, exit_reason, exit_price = j, "TIME", float(d.iloc[j]["close"])

    sell = F.order_sell_proceeds(shares, exit_price, cfg)
    if not sell.get("valid"):
        return {"status": "NO_EXIT", "reason": "sell_cost_invalid", "shares": shares}
    proceeds = float(sell["net_proceeds"])
    net_pnl = proceeds - entry_cost
    net_return = net_pnl / entry_cost if entry_cost else 0.0
    gross_return = exit_price / open_e - 1.0
    return {
        "status": "FILLED",
        "entry_date": str(d.iloc[e]["date"])[:10],
        "entry_price": round(open_e, 4),
        "exit_date": str(d.iloc[exit_j]["date"])[:10],
        "exit_price": round(exit_price, 4),
        "exit_reason": exit_reason,
        "shares": int(shares),
        "entry_cost": round(entry_cost, 2),
        "proceeds": round(proceeds, 2),
        "gross_return": round(gross_return, 6),
        "net_return": round(net_return, 6),
        "net_pnl": round(net_pnl, 2),
        "fees_total": round(float(buy["fees"]) + float(sell["fees"]), 2),
        "hold_days": int(exit_j - e),
        "tp_price": tp_price, "stop_price": stop_price,
    }


def _quantile(values, q):
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 6)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return round(xs[lo] + (xs[hi] - xs[lo]) * frac, 6)


def aggregate_trades(trades: list[dict], rejections: dict, cash: float) -> dict:
    """聚合净收益指标。trades: FILLED 列表；rejections: {reason:count}。"""
    filled = [x for x in trades if x.get("status") == "FILLED"]
    n = len(filled)
    attempted = len(trades)
    out = {"n_trades": n, "n_samples": attempted,
           "unfilled_count": max(0, attempted - n),
           "fill_rate": (round(n / attempted, 4) if attempted else None),
           "unfilled_rate": (round((attempted - n) / attempted, 4) if attempted else None),
           "no_trade_reasons": rejections,
           "cash_scenario": cash}
    if n == 0:
        out["status"] = "NO_TRADES"
        out.update({"win_rate": None, "total_net_pnl": 0.0, "sum_net_return": 0.0,
                    "avg_net_return": None, "profit_factor": None, "max_single_loss": None,
                    "max_drawdown": None, "avg_hold_days": None, "capital_utilization": None,
                    "net_return_p10": None, "net_return_p50": None, "net_return_p90": None,
                    "net_pnl_p10": None, "net_pnl_p50": None, "net_pnl_p90": None})
        return out
    pnls = [x["net_pnl"] for x in filled]
    rets = [x["net_return"] for x in filled]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins); gross_loss = -sum(losses)
    # 最大回撤（按 entry_date 排序后的累计净盈亏）
    seq = sorted(filled, key=lambda x: x["entry_date"])
    cum = 0.0; peak = 0.0; mdd = 0.0
    for x in seq:
        cum += x["net_pnl"]; peak = max(peak, cum); mdd = max(mdd, peak - cum)
    out.update({
        "status": "OK",
        "win_rate": round(len(wins) / n, 4),
        "total_net_pnl": round(sum(pnls), 2),
        "sum_net_return": round(sum(rets), 6),
        "avg_net_return": round(sum(rets) / n, 6),
        "profit_factor": round(gross_win / gross_loss, 4) if gross_loss > 0 else None,
        "max_single_loss": round(min(pnls), 2),
        "max_drawdown": round(mdd, 2),
        "net_return_p10": _quantile(rets, 0.10),
        "net_return_p50": _quantile(rets, 0.50),
        "net_return_p90": _quantile(rets, 0.90),
        "net_pnl_p10": _quantile(pnls, 0.10),
        "net_pnl_p50": _quantile(pnls, 0.50),
        "net_pnl_p90": _quantile(pnls, 0.90),
        "avg_hold_days": round(sum(x["hold_days"] for x in filled) / n, 2),
        "capital_utilization": round(sum(x["entry_cost"] for x in filled) / (cash * n), 4),
        "avg_gross_return": round(sum(x["gross_return"] for x in filled) / n, 6),
        "exit_reason_counts": _count(x["exit_reason"] for x in filled),
    })
    return out


def _count(iterable):
    c = {}
    for x in iterable:
        c[x] = c.get(x, 0) + 1
    return c
