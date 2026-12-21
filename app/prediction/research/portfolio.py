"""Increment 16.1 — 真实组合权益曲线模拟器（RESEARCH / HISTORICAL_REPLAY）。

统一实现：
  - **真实成交价格**：使用未复权原始 OHLC（raw_panel），绝不拿 qfq 冒充成交价；
  - **路径止盈止损**：tp/stop 由「路径极值分位」推导（见 runner_v2），触发用保守同日先止损；
  - **公司行为**：现金分红入现金（短期红利税 20%）、送转对持仓股数与 tp/stop 同步调整；
  - **资金约束**：共享现金池，买入按可用现金整手，现金不足/达持仓上限→未成交（不重复使用现金）；
  - **T+1**：买入当日不可卖；**停牌(volume==0)** 不可成交；**一字涨/跌停** 不可成交；
  - **每日 mark-to-market**：现金 + 持仓市值 = 总权益，据此算真实最大回撤。
成本复用 decision.formulas（佣金/最低佣金/印花税/过户费/滑点/整手/tick）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.prediction.decision import formulas as F
from .. import trading_rules
from .execution import size_by_cash


def _limit_locked(high, low, ref, pct, tick, up=True):
    if pct is None or pct <= 0 or ref is None:
        return False
    if high != low:
        return False
    if up:
        return high >= ref * (1.0 + pct) - tick - 1e-9
    return low <= ref * (1.0 - pct) + tick + 1e-9


def _corp_on(actions, d):
    return [a for a in actions if a["ex_date"] == d]


class RawIndex:
    """把原始行情按 code -> {date -> row(dict)} 建索引，并提供全局交易日序列。"""
    def __init__(self, raw_panel: dict):
        self.by_code = {}
        dates = set()
        for code, df in raw_panel.items():
            d = {}
            for _, r in df.iterrows():
                ds = str(pd.Timestamp(r["date"]))[:10]
                d[ds] = {"open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
                         "close": float(r["close"]), "volume": float(r.get("volume", 0.0) or 0.0)}
                dates.add(ds)
            self.by_code[code] = d
        self.all_dates = sorted(dates)

    def bar(self, code, ds):
        return self.by_code.get(code, {}).get(ds)

    def prev_close(self, code, ds):
        day = self.by_code.get(code, {})
        prev = None
        for x in self.all_dates:
            if x >= ds:
                break
            if x in day:
                prev = day[x]["close"]
        return prev


def _eval_exit_day(bar, prev_close, tp, stop, cfg, tick, limit_down, deadline_hit):
    """判定当日是否退出。返回 (reason, fill) 或 (None,None)。保守：同日先止损。停牌/一字跌停不可卖→不退出。"""
    if bar is None or bar["volume"] <= 0:
        if deadline_hit:
            return ("TIME_SUSPENDED", None)   # 到期仍停牌 -> 无法成交，交由上层持有到可交易
        return (None, None)
    hi, lo, op, cl = bar["high"], bar["low"], bar["open"], bar["close"]
    if _limit_locked(hi, lo, prev_close, limit_down, tick, up=False) and deadline_hit:
        return ("TIME_LIMITDOWN", None)
    if stop is not None and lo <= stop + 1e-9:
        fill = op if op <= stop else stop
        return ("SL", fill)
    if tp is not None and hi >= tp - 1e-9:
        return ("TP", tp)
    if deadline_hit:
        return ("TIME", cl)
    return (None, None)


def resolve_order_exit(order, idx: RawIndex, corp_actions: dict, cfg, div_tax=0.20):
    """对单个订单（无资金约束，按标的最小单位）解析持有期退出，用于触发率评价。
    返回 {status, exit_reason, exit_date, exit_price, hold_days, gross_return, dividend_per_share}。"""
    code = order["code"]; entry_d = order["entry_date"]; deadline_d = order["deadline_date"]
    b = idx.bar(code, entry_d)
    if b is None or b["volume"] <= 0:
        return {"status": "NO_FILL", "reason": "suspended_or_missing_at_entry"}
    tick = float(cfg.tick_size)
    entry = float(order["entry_open_raw"])
    tp = order.get("tp"); stop = order.get("stop")
    acts = corp_actions.get(code, [])
    # 持有期交易日（不含买入日，T+1）
    days = [d for d in idx.all_dates if entry_d < d <= deadline_d]
    shares_mult = 1.0
    div_ps = 0.0
    for d in days:
        # 公司行为：除权日调整 tp/stop 与分红
        for a in _corp_on(acts, d):
            if a["share_multiplier"] != 1.0:
                if tp: tp = tp / a["share_multiplier"]
                if stop: stop = stop / a["share_multiplier"]
            div_ps += a["cash_per_share"] * (1 - div_tax) * shares_mult
            shares_mult *= a["share_multiplier"]
        bar = idx.bar(code, d)
        pc = idx.prev_close(code, d)
        rule = trading_rules.get_rule(code, trade_date=d, reference_price=(bar["close"] if bar else entry))
        reason, fill = _eval_exit_day(bar, pc, tp, stop, cfg, tick, rule.limit_down_pct,
                                      deadline_hit=(d == deadline_d))
        if reason in ("TP", "SL", "TIME"):
            gross = fill / entry - 1.0 + div_ps  # 含分红（近似，分红按买入价计）
            return {"status": "FILLED", "exit_reason": reason, "exit_date": d,
                    "exit_price": round(fill, 4), "hold_days": len([x for x in days if x <= d]),
                    "gross_return": round(gross, 6), "dividend_per_share": round(div_ps, 6),
                    "corp_mult": round(shares_mult, 6)}
        if reason in ("TIME_SUSPENDED", "TIME_LIMITDOWN"):
            # 到期不可卖，继续找后续可交易日
            continue
    # 到期仍未成交 -> 用最后可得收盘价
    last_bars = [d for d in days if idx.bar(code, d)]
    if last_bars:
        d = last_bars[-1]; fill = idx.bar(code, d)["close"]
        gross = fill / entry - 1.0 + div_ps
        return {"status": "FILLED", "exit_reason": "TIME_EOD", "exit_date": d,
                "exit_price": round(fill, 4), "hold_days": len(days),
                "gross_return": round(gross, 6), "dividend_per_share": round(div_ps, 6),
                "corp_mult": round(shares_mult, 6)}
    return {"status": "NO_EXIT", "reason": "no_tradeable_exit_bar"}


def simulate_portfolio(orders, raw_panel, corp_actions, cfg, initial_cash=30000.0,
                       max_positions=5, div_tax=0.20):
    """共享现金池的组合模拟。返回 {equity_curve, metrics, trades, unfilled, status}。"""
    idx = RawIndex(raw_panel)
    tick = float(cfg.tick_size)
    orders = [o for o in orders if o.get("entry_ok")]
    orders_sorted = sorted(orders, key=lambda o: (o["entry_date"], o["code"]))
    by_entry = {}
    for o in orders_sorted:
        by_entry.setdefault(o["entry_date"], []).append(o)
    if not orders:
        return {"status": "NO_TRADES", "equity_curve": [], "trades": [], "unfilled": 0,
                "metrics": {"status": "NO_TRADES", "note": "无任何入场信号（不做空/空仓=0，不代表盈利）"}}

    min_d = min(o["entry_date"] for o in orders)
    max_d = max(o["deadline_date"] for o in orders)
    timeline = [d for d in idx.all_dates if min_d <= d <= max_d]

    cash = float(initial_cash)
    positions = []          # list of dict
    closed = []
    last_close = {}
    equity_curve = []
    unfilled = {}
    processed = set()

    def _last_close(code, d):
        if code in last_close:
            return last_close[code]
        bar = idx.bar(code, d)
        return bar["close"] if bar else None

    for d in timeline:
        # 0) 更新 last_close（当日可得收盘）
        for code in raw_panel:
            bar = idx.bar(code, d)
            if bar:
                last_close[code] = bar["close"]
        # 1) 公司行为（对持仓）
        for pos in positions:
            for a in _corp_on(corp_actions.get(pos["code"], []), d):
                old_sh = pos["shares"]
                if a["share_multiplier"] != 1.0:
                    pos["shares"] = int(round(old_sh * a["share_multiplier"]))
                    if pos["tp"]: pos["tp"] = pos["tp"] / a["share_multiplier"]
                    if pos["stop"]: pos["stop"] = pos["stop"] / a["share_multiplier"]
                pos["div_cash"] += old_sh * a["cash_per_share"] * (1 - div_tax)
                cash += old_sh * a["cash_per_share"] * (1 - div_tax)
        # 2) 退出（T+1：d > entry_date；到 deadline 或触发）
        still = []
        for pos in positions:
            if d <= pos["entry_date"]:
                still.append(pos); continue   # T+1 当日不可卖
            bar = idx.bar(pos["code"], d)
            pc = idx.prev_close(pos["code"], d)
            rule = trading_rules.get_rule(pos["code"], trade_date=d, reference_price=(bar["close"] if bar else pos["entry_price"]))
            deadline_hit = (d >= pos["deadline_date"])
            reason, fill = _eval_exit_day(bar, pc, pos["tp"], pos["stop"], cfg, tick,
                                          rule.limit_down_pct, deadline_hit)
            if reason in ("TP", "SL", "TIME"):
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                realized = proceeds - pos["entry_cost"] + pos["div_cash"]
                closed.append({**{k: pos[k] for k in ("code", "strategy", "horizon", "entry_date",
                                                       "entry_price", "shares", "tp", "stop")},
                               "sample_id": pos.get("sample_id"), "prediction_date": pos.get("prediction_date"),
                               "exit_date": d, "exit_price": round(fill, 4), "exit_reason": reason,
                               "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
                               "div_cash": round(pos["div_cash"], 2),
                               "net_pnl": round(realized, 2),
                               "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
                               "hold_days": pos.get("hold_days_calc", 0)})
            else:
                if deadline_hit:
                    pos["deadline_date"] = d  # 到期不可卖，延后到下一可交易日再试
                still.append(pos)
        positions = still
        # 3) 入场（受现金 + 持仓上限约束）
        for o in by_entry.get(d, []):
            code = o["code"]
            if len(positions) >= max_positions:
                unfilled["position_limit"] = unfilled.get("position_limit", 0) + 1; continue
            bar = idx.bar(code, d)
            if bar is None or bar["volume"] <= 0:
                unfilled["suspended_entry"] = unfilled.get("suspended_entry", 0) + 1; continue
            pc = idx.prev_close(code, d)
            rule = trading_rules.get_rule(code, trade_date=d, reference_price=bar["close"])
            if _limit_locked(bar["high"], bar["low"], pc, rule.limit_up_pct, tick, up=True):
                unfilled["limit_up_locked"] = unfilled.get("limit_up_locked", 0) + 1; continue
            # 资金分配规则：每仓目标预算 = initial_cash / max_positions（等权），且不超过可用现金；
            # 若等权份额不足一手则用可用现金尝试（小额账户仍可下单，但绝不重复使用同一笔现金）。
            per_pos = initial_cash / max(1, max_positions)
            budget = min(cash, per_pos)
            shares = size_by_cash(budget, bar["open"], cfg)
            if shares <= 0 and cash >= bar["open"] * cfg.lot_size:
                shares = size_by_cash(cash, bar["open"], cfg)
            if shares <= 0:
                unfilled["insufficient_cash"] = unfilled.get("insufficient_cash", 0) + 1; continue
            cost = float(F.order_buy_cost(shares, bar["open"], cfg)["total_cost"])
            cash -= cost
            positions.append({"code": code, "strategy": o["strategy"], "horizon": o["horizon"],
                              "entry_date": d, "entry_price": bar["open"], "shares": int(shares),
                              "entry_cost": cost, "tp": o.get("tp"), "stop": o.get("stop"),
                              "deadline_date": o["deadline_date"], "div_cash": 0.0,
                              "sample_id": o.get("sample_id"), "prediction_date": o.get("prediction_date"),
                              "hold_days_calc": 0})
        # 4) mark-to-market
        holdings_value = 0.0
        invested = 0.0
        for pos in positions:
            lc = _last_close(pos["code"], d)
            if lc is not None:
                holdings_value += pos["shares"] * lc
            invested += pos["shares"] * pos["entry_price"]
        equity = cash + holdings_value
        equity_curve.append({"date": d, "cash": round(cash, 2), "holdings_value": round(holdings_value, 2),
                             "equity": round(equity, 2), "n_positions": len(positions),
                             "invested": round(invested, 2)})

    # 收尾：仍有持仓则按最后可得价平掉（EOD）
    for pos in positions:
        lc = _last_close(pos["code"], timeline[-1] if timeline else pos["entry_date"])
        if lc is None:
            continue
        proceeds = float(F.order_sell_proceeds(pos["shares"], lc, cfg)["net_proceeds"])
        cash += proceeds
        realized = proceeds - pos["entry_cost"] + pos["div_cash"]
        closed.append({"code": pos["code"], "strategy": pos["strategy"], "horizon": pos["horizon"],
                       "entry_date": pos["entry_date"], "entry_price": pos["entry_price"],
                       "exit_date": timeline[-1] if timeline else pos["entry_date"], "exit_price": round(lc, 4),
                       "exit_reason": "TIME_EOD", "shares": pos["shares"],
                       "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
                       "div_cash": round(pos["div_cash"], 2), "net_pnl": round(realized, 2),
                       "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
                       "hold_days": 0})

    metrics = _portfolio_metrics(equity_curve, closed, initial_cash, unfilled)
    return {"status": "OK", "equity_curve": equity_curve, "trades": closed,
            "unfilled": unfilled, "metrics": metrics}


def _portfolio_metrics(equity_curve, closed, initial_cash, unfilled):
    if not equity_curve:
        return {"status": "NO_EQUITY"}
    eq = np.array([x["equity"] for x in equity_curve], float)
    init = float(initial_cash)
    final = float(eq[-1])
    cum_ret = final / init - 1.0
    # 最大回撤 + 持续期
    peak = eq[0]; peak_i = 0; mdd = 0.0; mdd_peak_i = 0; mdd_trough_i = 0
    for i, v in enumerate(eq):
        if v > peak:
            peak = v; peak_i = i
        dd = peak - v
        if dd > mdd:
            mdd = dd; mdd_peak_i = peak_i; mdd_trough_i = i
    # 回撤持续到恢复
    recover_i = mdd_trough_i
    for i in range(mdd_trough_i, len(eq)):
        if eq[i] >= eq[mdd_peak_i]:
            recover_i = i; break
    else:
        recover_i = len(eq) - 1
    mdd_dur = recover_i - mdd_peak_i
    n = len(eq)
    annualized = None
    if n >= 20 and final > 0:
        annualized = (final / init) ** (252.0 / n) - 1.0
    pnls = [t["net_pnl"] for t in closed]
    wins = [p for p in pnls if p > 0]; losses = [p for p in pnls if p < 0]
    gw = sum(wins); gl = -sum(losses)
    util = float(np.mean([x["invested"] / init for x in equity_curve])) if equity_curve else 0.0
    return {
        "status": "OK" if closed else "NO_TRADES",
        "initial_cash": round(init, 2), "final_equity": round(final, 2),
        "cumulative_return": round(cum_ret, 6), "annualized_return": (round(annualized, 6) if annualized is not None else None),
        "max_drawdown": round(mdd, 2), "max_drawdown_pct": round(mdd / max(eq[mdd_peak_i], 1e-9), 6),
        "max_drawdown_duration_days": int(mdd_dur),
        "n_days": n, "n_trades": len(closed),
        "win_rate": round(len(wins) / len(closed), 4) if closed else None,
        "profit_factor": round(gw / gl, 4) if gl > 0 else None,
        "avg_trade_net_return": round(float(np.mean([t["net_return"] for t in closed])), 6) if closed else None,
        "total_realized_pnl": round(sum(pnls), 2),
        "capital_utilization": round(util, 4),
        "unfilled_total": int(sum(unfilled.values())), "unfilled_by_reason": dict(unfilled),
        "note": ("无成交，空仓=0 不代表盈利" if not closed else ""),
    }
