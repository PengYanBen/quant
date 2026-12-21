"""Increment 16.1 — 真实组合权益曲线模拟器（RESEARCH / HISTORICAL_REPLAY）。

统一实现：
  - **真实成交价格**：使用未复权原始 OHLC（raw_panel），绝不拿 qfq 冒充成交价；
  - **路径止盈止损**：tp/stop 由「路径极值分位」推导（见 runner_v2），触发用保守同日先止损；
  - **公司行为**：现金分红入现金（短期红利税 20%）、送转对持仓股数与 tp/stop 同步调整；
  - **资金约束**：共享现金池，买入按可用现金整手，现金不足/达持仓上限→未成交（不重复使用现金）；
  - **T+1**：买入当日不可卖；**停牌(volume==0)** 不可成交；**一字涨/跌停** 不可成交；
  - **每日 mark-to-market**：现金 + 持仓市值 = 总权益，据此算真实最大回撤。
成本复用 decision.formulas（佣金/最低佣金/印花税/过户费/滑点/整手/tick）。

Increment 16.1.1（P0-03 修正）
  - 修正「一字跌停仅在到期日检查」的漏洞：**所有卖出触发场景**（止损/止盈/到期/时间退出）统一先判可成交性；
    一字跌停或停牌时**不允许按止损价成交**，保留持仓并顺延到后续可交易日；恢复交易后按**当日真实开盘价 + 滑点**退出。
  - 到期日不可卖 → 继续持有，**不提前记作现金**；停牌期间持续保留持仓。
  - 明确记录：STOP_TRIGGERED / STOP_FILLED / STOP_FILLED_DELAYED / STOP_BLOCKED_LIMITDOWN / STOP_BLOCKED_SUSPENSION，
    以及止损触发但未成交的原因与延迟退出天数。
  - 每日权益曲线仍按「现金 + 持仓市值(MTM)」计算，正确反映未卖出持仓市值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.prediction.decision import formulas as F
from .. import trading_rules
from .execution import size_by_cash


def _limit_locked(high, low, ref, pct, tick, up=True):
    """一字涨/跌停判定：当日 high==low 且 价格触及 ref*(1±pct)。"""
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


def _tradable(bar, prev_close, tick, limit_down):
    """当日是否可交易（非停牌、非一字跌停）。"""
    if bar is None or bar.get("volume", 0) <= 0:
        return False
    if _limit_locked(bar["high"], bar["low"], prev_close, limit_down, tick, up=False):
        return False
    return True


def _eval_exit_day(bar, prev_close, tp, stop, cfg, tick, limit_down, deadline_hit):
    """判定当日是否退出。返回 dict {action, reason, fill, stop_triggered}。

    action ∈ {'NONE','SL','TP','TIME','BLOCKED'}：
      - BLOCKED：本应退出（止损触发或到期）但因**一字跌停 或 停牌**无法成交（必须保留持仓顺延）。
      - 关键修正：可成交性检查**与 deadline 无关**——任何一天一字跌停都不能成交。
    保守：同日同时触及止盈/止损 → 先止损。
    """
    if bar is None or bar.get("volume", 0) <= 0:
        # 停牌：当日不可交易
        if deadline_hit:
            return {"action": "BLOCKED", "reason": "SUSPENSION", "fill": None, "stop_triggered": False}
        return {"action": "NONE", "reason": "suspended_hold", "fill": None, "stop_triggered": False}
    hi, lo, op, cl = bar["high"], bar["low"], bar["open"], bar["close"]
    limit_locked_down = _limit_locked(hi, lo, prev_close, limit_down, tick, up=False)
    stop_hit = stop is not None and lo <= stop + 1e-9
    tp_hit = tp is not None and hi >= tp - 1e-9
    if limit_locked_down:
        # 一字跌停：无法卖出。若止损触发或到期 → BLOCKED（持仓顺延），绝不按止损价成交
        if stop_hit or deadline_hit:
            return {"action": "BLOCKED", "reason": "LIMITDOWN", "fill": None,
                    "stop_triggered": bool(stop_hit)}
        return {"action": "NONE", "reason": "limitdown_hold", "fill": None, "stop_triggered": False}
    if stop_hit:
        fill = op if op <= stop else stop
        return {"action": "SL", "reason": "SL", "fill": fill, "stop_triggered": True}
    if tp_hit:
        return {"action": "TP", "reason": "TP", "fill": tp, "stop_triggered": False}
    if deadline_hit:
        return {"action": "TIME", "reason": "TIME", "fill": cl, "stop_triggered": False}
    return {"action": "NONE", "reason": None, "fill": None, "stop_triggered": False}


def resolve_order_exit(order, idx: RawIndex, corp_actions: dict, cfg, div_tax=0.20):
    """对单个订单（无资金约束，按标的最小单位）解析持有期退出，用于触发率评价。

    与组合模拟采用**同一套**可成交性/顺延逻辑：一字跌停或停牌时止损不成交、顺延到后续可交易日；
    恢复后按当日开盘价（真实可成交价）退出。返回含 stop_status / blocked_reason / delay_days。
    """
    code = order["code"]; entry_d = order["entry_date"]; deadline_d = order["deadline_date"]
    b = idx.bar(code, entry_d)
    if b is None or b["volume"] <= 0:
        return {"status": "NO_FILL", "reason": "suspended_or_missing_at_entry"}
    tick = float(cfg.tick_size)
    entry = float(order["entry_open_raw"])
    tp = order.get("tp"); stop = order.get("stop")
    acts = corp_actions.get(code, [])
    days = [d for d in idx.all_dates if entry_d < d <= deadline_d]
    shares_mult = 1.0
    div_ps = 0.0
    stop_pending = False
    stop_trigger_date = None
    stop_blocked_reason = None
    for d in days:
        for a in _corp_on(acts, d):
            if a["share_multiplier"] != 1.0:
                if tp: tp = tp / a["share_multiplier"]
                if stop: stop = stop / a["share_multiplier"]
            div_ps += a["cash_per_share"] * (1 - div_tax) * shares_mult
            shares_mult *= a["share_multiplier"]
        bar = idx.bar(code, d)
        pc = idx.prev_close(code, d)
        rule = trading_rules.get_rule(code, trade_date=d, reference_price=(bar["close"] if bar else entry))
        deadline_hit = (d == deadline_d)
        hold_days = sum(1 for x in days if x <= d)
        # 止损已触发但此前被阻断：恢复可交易即以当日开盘价退出
        if stop_pending and _tradable(bar, pc, tick, rule.limit_down_pct):
            fill = bar["open"]
            gross = fill / entry - 1.0 + div_ps
            delay = sum(1 for x in idx.all_dates if stop_trigger_date and stop_trigger_date < x <= d)
            return {"status": "FILLED", "exit_reason": "SL", "exit_date": d, "exit_price": round(fill, 4),
                    "hold_days": hold_days, "gross_return": round(gross, 6),
                    "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6),
                    "stop_status": "STOP_FILLED_DELAYED", "blocked_reason": stop_blocked_reason,
                    "stop_trigger_date": stop_trigger_date, "delay_days": int(delay)}
        ev = _eval_exit_day(bar, pc, tp, stop, cfg, tick, rule.limit_down_pct, deadline_hit)
        if ev["action"] in ("TP", "SL", "TIME"):
            fill = ev["fill"]
            gross = fill / entry - 1.0 + div_ps
            r = {"status": "FILLED", "exit_reason": ev["action"], "exit_date": d,
                 "exit_price": round(fill, 4), "hold_days": hold_days, "gross_return": round(gross, 6),
                 "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6)}
            if ev["action"] == "SL":
                r["stop_status"] = "STOP_FILLED"
                r["blocked_reason"] = stop_blocked_reason if stop_pending else None
                r["delay_days"] = int(sum(1 for x in idx.all_dates
                                          if stop_trigger_date and stop_trigger_date < x <= d)) if stop_pending else 0
            else:
                r["stop_status"] = "NONE"; r["blocked_reason"] = None; r["delay_days"] = 0
            return r
        if ev["action"] == "BLOCKED":
            if ev.get("stop_triggered") or stop_pending:
                if not stop_pending:
                    stop_trigger_date = d
                stop_pending = True
                stop_blocked_reason = ev["reason"]
            continue
    # 到期/顺延后仍未能退出 -> 用最后可得收盘价兜底（仅用于触发率统计参考，不计入组合回撤）
    last_bars = [d for d in days if idx.bar(code, d)]
    if last_bars:
        d = last_bars[-1]; fill = idx.bar(code, d)["close"]
        gross = fill / entry - 1.0 + div_ps
        return {"status": "FILLED", "exit_reason": "TIME_EOD", "exit_date": d,
                "exit_price": round(fill, 4), "hold_days": len(days), "gross_return": round(gross, 6),
                "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6),
                "stop_status": ("STOP_BLOCKED_" + str(stop_blocked_reason)) if stop_pending else "NONE",
                "blocked_reason": stop_blocked_reason,
                "delay_days": int(sum(1 for x in idx.all_dates
                                      if stop_trigger_date and stop_trigger_date < x <= d)) if stop_pending else 0}
    return {"status": "NO_EXIT", "reason": "no_tradeable_exit_bar"}


def simulate_portfolio(orders, raw_panel, corp_actions, cfg, initial_cash=30000.0,
                       max_positions=5, div_tax=0.20, max_grace_days: int = 10):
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
    max_deadline = max(o["deadline_date"] for o in orders)
    # P0-03：允许到期后因一字跌停/停牌未卖出而顺延退出——时间轴向后延展 grace 个交易日
    _future = [x for x in idx.all_dates if x > max_deadline]
    _grace = _future[:max(0, int(max_grace_days))]
    max_d = _grace[-1] if _grace else max_deadline
    timeline = [d for d in idx.all_dates if min_d <= d <= max_d]

    cash = float(initial_cash)
    positions = []          # list of dict
    closed = []
    last_close = {}
    equity_curve = []
    unfilled = {}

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
        # 2) 退出（T+1：d > entry_date；到 deadline 或触发）—— 所有触发统一判可成交性
        still = []
        for pos in positions:
            if d <= pos["entry_date"]:
                still.append(pos); continue   # T+1 当日不可卖
            bar = idx.bar(pos["code"], d)
            pc = idx.prev_close(pos["code"], d)
            rule = trading_rules.get_rule(pos["code"], trade_date=d,
                                          reference_price=(bar["close"] if bar else pos["entry_price"]))
            lim_dn = rule.limit_down_pct
            deadline_hit = (d >= pos["deadline_date"])
            hold_days = sum(1 for x in idx.all_dates if pos["entry_date"] < x <= d)
            # 止损已触发但此前被跌停/停牌阻断：恢复可交易即按当日开盘价卖出（真实可成交价+滑点）
            if pos.get("stop_pending") and _tradable(bar, pc, tick, lim_dn):
                fill = bar["open"]
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                realized = proceeds - pos["entry_cost"] + pos["div_cash"]
                delay = sum(1 for x in idx.all_dates if pos.get("stop_trigger_date") and pos["stop_trigger_date"] < x <= d)
                closed.append({**{k: pos[k] for k in ("code", "strategy", "horizon", "entry_date",
                                                       "entry_price", "shares", "tp", "stop")},
                               "sample_id": pos.get("sample_id"), "prediction_date": pos.get("prediction_date"),
                               "exit_date": d, "exit_price": round(fill, 4), "exit_reason": "SL",
                               "stop_status": "STOP_FILLED_DELAYED",
                               "blocked_reason": pos.get("stop_blocked_reason"),
                               "stop_trigger_date": pos.get("stop_trigger_date"), "delay_days": int(delay),
                               "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
                               "div_cash": round(pos["div_cash"], 2), "net_pnl": round(realized, 2),
                               "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
                               "hold_days": hold_days})
                continue
            ev = _eval_exit_day(bar, pc, pos["tp"], pos["stop"], cfg, tick, lim_dn, deadline_hit)
            if ev["action"] in ("TP", "SL", "TIME"):
                fill = ev["fill"]
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                realized = proceeds - pos["entry_cost"] + pos["div_cash"]
                closed.append({**{k: pos[k] for k in ("code", "strategy", "horizon", "entry_date",
                                                       "entry_price", "shares", "tp", "stop")},
                               "sample_id": pos.get("sample_id"), "prediction_date": pos.get("prediction_date"),
                               "exit_date": d, "exit_price": round(fill, 4), "exit_reason": ev["action"],
                               "stop_status": ("STOP_FILLED" if ev["action"] == "SL" else "NONE"),
                               "blocked_reason": None, "delay_days": 0,
                               "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
                               "div_cash": round(pos["div_cash"], 2), "net_pnl": round(realized, 2),
                               "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
                               "hold_days": hold_days})
            elif ev["action"] == "BLOCKED":
                # 止损触发/到期但一字跌停或停牌 → 保留持仓，记录原因，继续后续交易日（到期也不提前记现金）
                if ev.get("stop_triggered") or pos.get("stop_pending"):
                    if not pos.get("stop_pending"):
                        pos["stop_trigger_date"] = d
                    pos["stop_pending"] = True
                    pos["stop_blocked_reason"] = ev["reason"]
                still.append(pos)
            else:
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
                              "hold_days_calc": 0, "stop_pending": False,
                              "stop_trigger_date": None, "stop_blocked_reason": None})
        # 4) mark-to-market（现金 + 持仓市值）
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

    # 收尾：仍有持仓则按最后可得价平掉（EOD；仅期末，记录 blocked 状态便于审计）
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
                       "stop_status": ("STOP_BLOCKED_" + str(pos.get("stop_blocked_reason")))
                       if pos.get("stop_pending") else "NONE",
                       "blocked_reason": pos.get("stop_blocked_reason"), "delay_days": 0,
                       "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
                       "div_cash": round(pos["div_cash"], 2), "net_pnl": round(realized, 2),
                       "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
                       "hold_days": 0})

    metrics = _portfolio_metrics(equity_curve, closed, initial_cash, unfilled)
    # 成交率与订单数（P1-06 报告需要）
    n_orders = len(orders_sorted)
    metrics["n_orders"] = n_orders
    metrics["fill_rate"] = round(len(closed) / n_orders, 4) if n_orders else None
    return {"status": "OK", "equity_curve": equity_curve, "trades": closed,
            "unfilled": unfilled, "metrics": metrics}


def _portfolio_metrics(equity_curve, closed, initial_cash, unfilled):
    if not equity_curve:
        return {"status": "NO_EQUITY"}
    eq = np.array([x["equity"] for x in equity_curve], float)
    init = float(initial_cash)
    final = float(eq[-1])
    cum_ret = final / init - 1.0
    peak = eq[0]; peak_i = 0; mdd = 0.0; mdd_peak_i = 0; mdd_trough_i = 0
    for i, v in enumerate(eq):
        if v > peak:
            peak = v; peak_i = i
        dd = peak - v
        if dd > mdd:
            mdd = dd; mdd_peak_i = peak_i; mdd_trough_i = i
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
    avg_positions = float(np.mean([x["n_positions"] for x in equity_curve])) if equity_curve else 0.0
    blocked_limitdown = sum(1 for t in closed if str(t.get("stop_status", "")).startswith("STOP_BLOCKED_LIMITDOWN"))
    blocked_suspension = sum(1 for t in closed if str(t.get("stop_status", "")).startswith("STOP_BLOCKED_SUSPENSION"))
    delayed = sum(1 for t in closed if t.get("stop_status") == "STOP_FILLED_DELAYED")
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
        "avg_positions": round(avg_positions, 3),
        "stop_blocked_limitdown_trades": blocked_limitdown,
        "stop_blocked_suspension_trades": blocked_suspension,
        "delayed_stop_fill_trades": delayed,
        "unfilled_total": int(sum(unfilled.values())), "unfilled_by_reason": dict(unfilled),
        "note": ("无成交，空仓=0 不代表盈利" if not closed else ""),
    }
