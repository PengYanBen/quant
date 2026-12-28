"""Increment 16.1 — 真实组合权益曲线模拟器（RESEARCH / HISTORICAL_REPLAY）。

统一实现：
  - **真实成交价格**：使用未复权原始 OHLC（raw_panel），绝不拿 qfq 冒充成交价；
  - **路径止盈止损**：tp/stop 由「路径极值分位」推导（见 runner_v2），触发用保守同日先止损；
  - **公司行为**：现金分红入现金（短期红利税 20%）、送转对持仓股数与 tp/stop 同步调整；
  - **资金约束**：共享现金池，买入按可用现金整手，现金不足/达持仓上限→未成交（不重复使用现金）；
  - **T+1**：买入当日不可卖；**停牌(volume==0)** 不可成交；**一字涨/跌停** 不可成交；
  - **每日 mark-to-market**：现金 + 持仓市值 = 总权益，据此算真实最大回撤。

Increment 16.1.2（P0-02 修正）
  - **删除无条件期末强制卖出**：研究结束仍未退出的持仓统一记 `OPEN_AT_END`，不假造成交；
    未平仓持仓继续以最后可得价 MTM 计入最终权益；**已实现 / 未实现收益分列**。
  - 若显式选择期末清算（liquidate_at_end=True），必须先经过同一套停牌/跌停/可成交检查，扣完整卖出成本，
    并在清算后追加一条最终权益记录，保证最终净资产与交易成本一致；仍无法成交者保留为 OPEN_AT_END。
  - `resolve_order_exit()` 的末日兜底不再冒充 FILLED：无法在窗口内成交时返回 `OPEN_AT_END`（仅估值参考）。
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


def _exrights_ref(prev_close, actions_today):
    """P0-01：除权除息日的涨跌停/可成交参考价须用「除权参考价」而非常规前收，
    否则 2:1 拆股(价格减半)会被误判为一字跌停、送转后也无法正常撮合。
    公式：ref = (prev_close - 现金分红) / share_multiplier （share_multiplier == 1 + 送转比例）。
    无公司行为时原样返回（对既有行为零影响）。"""
    if prev_close is None:
        return None
    ref = float(prev_close)
    for a in (actions_today or []):
        cash = float(a.get("cash_per_share") or 0.0)
        mult = float(a.get("share_multiplier") or 1.0) or 1.0
        ref = (ref - cash) / mult
    return ref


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

    action ∈ {'NONE','SL','TP','TIME','BLOCKED'}。可成交性检查与 deadline 无关。
    保守：同日同时触及止盈/止损 → 先止损。
    """
    if bar is None or bar.get("volume", 0) <= 0:
        if deadline_hit:
            return {"action": "BLOCKED", "reason": "SUSPENSION", "fill": None, "stop_triggered": False}
        return {"action": "NONE", "reason": "suspended_hold", "fill": None, "stop_triggered": False}
    hi, lo, op, cl = bar["high"], bar["low"], bar["open"], bar["close"]
    limit_locked_down = _limit_locked(hi, lo, prev_close, limit_down, tick, up=False)
    stop_hit = stop is not None and lo <= stop + 1e-9
    tp_hit = tp is not None and hi >= tp - 1e-9
    if limit_locked_down:
        if stop_hit or deadline_hit:
            return {"action": "BLOCKED", "reason": "LIMITDOWN", "fill": None, "stop_triggered": bool(stop_hit)}
        return {"action": "NONE", "reason": "limitdown_hold", "fill": None, "stop_triggered": False}
    if stop_hit:
        fill = op if op <= stop else stop
        return {"action": "SL", "reason": "SL", "fill": fill, "stop_triggered": True}
    if tp_hit:
        return {"action": "TP", "reason": "TP", "fill": tp, "stop_triggered": False}
    if deadline_hit:
        return {"action": "TIME", "reason": "TIME", "fill": cl, "stop_triggered": False}
    return {"action": "NONE", "reason": None, "fill": None, "stop_triggered": False}


def resolve_order_exit(order, idx: RawIndex, corp_actions: dict, cfg, div_tax=0.20, shares: int | None = None):
    """对单个订单（无资金约束，按标的最小单位）解析持有期退出，用于触发率/配对评价。

    与组合模拟采用**同一套**可成交性/顺延逻辑。无法在 `days` 窗口内成交时返回 `OPEN_AT_END`
    （含 valuation_price 仅作估值参考），**绝不冒充 FILLED**。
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
            _cash_ps = float(a.get("cash_per_share") or 0.0)
            if _cash_ps:
                if tp: tp = max(0.0, tp - _cash_ps)
                if stop: stop = max(0.0, stop - _cash_ps)
            div_ps += a["cash_per_share"] * (1 - div_tax) * shares_mult
            shares_mult *= a["share_multiplier"]
        bar = idx.bar(code, d)
        pc = _exrights_ref(idx.prev_close(code, d), _corp_on(acts, d))
        rule = trading_rules.get_rule(code, trade_date=d, reference_price=(bar["close"] if bar else entry))
        deadline_hit = (d == deadline_d)
        hold_days = sum(1 for x in days if x <= d)
        if stop_pending and _tradable(bar, pc, tick, rule.limit_down_pct):
            fill = bar["open"]
            gross = fill / entry - 1.0 + div_ps
            delay = sum(1 for x in idx.all_dates if stop_trigger_date and stop_trigger_date < x <= d)
            return {"status": "FILLED", "exit_reason": "SL", "exit_date": d, "exit_price": round(fill, 4),
                    "hold_days": hold_days, "gross_return": round(gross, 6),
                    "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6),
                    "exit_shares": (int(round(shares * shares_mult)) if shares is not None else None),
                    "stop_status": "STOP_FILLED_DELAYED", "blocked_reason": stop_blocked_reason,
                    "stop_trigger_date": stop_trigger_date, "delay_days": int(delay)}
        ev = _eval_exit_day(bar, pc, tp, stop, cfg, tick, rule.limit_down_pct, deadline_hit)
        if ev["action"] in ("TP", "SL", "TIME"):
            fill = ev["fill"]
            gross = fill / entry - 1.0 + div_ps
            r = {"status": "FILLED", "exit_reason": ev["action"], "exit_date": d,
                 "exit_price": round(fill, 4), "hold_days": hold_days, "gross_return": round(gross, 6),
                 "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6),
                 "exit_shares": (int(round(shares * shares_mult)) if shares is not None else None)}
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
    # 窗口内未能成交 → OPEN_AT_END（仅估值，不冒充成交）
    last_bars = [d for d in days if idx.bar(code, d)]
    val_price = idx.bar(code, last_bars[-1])["close"] if last_bars else entry
    gross_val = val_price / entry - 1.0 + div_ps
    return {"status": "OPEN_AT_END", "reason": "not_exited_within_window",
            "valuation_date": last_bars[-1] if last_bars else None,
            "valuation_price": round(val_price, 4), "gross_return_valuation": round(gross_val, 6),
            "dividend_per_share": round(div_ps, 6), "corp_mult": round(shares_mult, 6),
            "exit_shares": (int(round(shares * shares_mult)) if shares is not None else None),
            "stop_status": ("STOP_BLOCKED_" + str(stop_blocked_reason)) if stop_pending else "NONE",
            "blocked_reason": stop_blocked_reason,
            "delay_days": int(sum(1 for x in idx.all_dates
                                  if stop_trigger_date and stop_trigger_date < x <= d)) if stop_pending else 0}


def _close_record(pos, d, fill, reason, proceeds, hold_days, stop_status="NONE",
                  blocked_reason=None, delay_days=0, stop_trigger_date=None):
    realized = proceeds - pos["entry_cost"] + pos["div_cash"]
    return {**{k: pos[k] for k in ("code", "strategy", "horizon", "entry_date", "entry_price",
                                   "shares", "tp", "stop")},
            "sample_id": pos.get("sample_id"), "prediction_date": pos.get("prediction_date"),
            "entry_algorithm_version": pos.get("algorithm_version"),
            "entry_shares": pos.get("entry_shares"), "exit_shares": pos.get("shares"),
            "exit_date": d, "exit_price": round(fill, 4), "exit_reason": reason,
            "stop_status": stop_status, "blocked_reason": blocked_reason,
            "stop_trigger_date": stop_trigger_date, "delay_days": int(delay_days),
            "entry_cost": round(pos["entry_cost"], 2), "proceeds": round(proceeds, 2),
            "div_cash": round(pos["div_cash"], 2), "net_pnl": round(realized, 2),
            "net_return": round(realized / pos["entry_cost"], 6) if pos["entry_cost"] else 0.0,
            "hold_days": hold_days}


def simulate_portfolio(orders, raw_panel, corp_actions, cfg, initial_cash=30000.0,
                       max_positions=5, div_tax=0.20, max_grace_days: int = 10,
                       liquidate_at_end: bool = False,
                       allocation_mode: str = "cash_capped", equal_weight_targets: int | None = None):
    """共享现金池的组合模拟。返回 {status, equity_curve, trades(closed), open_positions, unfilled, metrics}。

    P0-02：默认**不做**期末强制卖出；剩余持仓记 OPEN_AT_END 并以最后可得价 MTM。
    仅当 liquidate_at_end=True 时尝试期末清算（同一套可成交检查 + 完整卖出成本）。
    """
    idx = RawIndex(raw_panel)
    tick = float(cfg.tick_size)
    orders = [o for o in orders if o.get("entry_ok")]
    orders_sorted = sorted(orders, key=lambda o: (o["entry_date"], o["code"]))
    by_entry = {}
    for o in orders_sorted:
        by_entry.setdefault(o["entry_date"], []).append(o)
    n_orders = len(orders_sorted)
    if not orders:
        return {"status": "NO_TRADES", "equity_curve": [], "trades": [], "open_positions": [],
                "unfilled": {}, "metrics": {"status": "NO_TRADES", "n_orders": 0, "fill_rate": None,
                                            "note": "无任何入场信号（不做空/空仓=0，不代表盈利）"}}

    min_d = min(o["entry_date"] for o in orders)
    max_deadline = max(o["deadline_date"] for o in orders)
    _future = [x for x in idx.all_dates if x > max_deadline]
    _grace = _future[:max(0, int(max_grace_days))]
    max_d = _grace[-1] if _grace else max_deadline
    timeline = [d for d in idx.all_dates if min_d <= d <= max_d]

    # ---- P0-01：被动等权模式专属资金分配（仅 allocation_mode='equal_weight_strict'）----
    # 目标资金 = initial_cash / 目标股数，固定、不随剩余现金或建仓顺序漂移；买不起整手则跳过。
    per_target_budget = None
    ew_built = []
    _alloc_skips = []
    _ew_target_codes = []
    if allocation_mode == "equal_weight_strict":
        _n_target = int(equal_weight_targets) if equal_weight_targets else len({o["code"] for o in orders})
        _n_target = max(1, _n_target)
        per_target_budget = float(initial_cash) / _n_target
        _ew_target_codes = sorted({o["code"] for o in orders})

    def _allocation_skip(_code, _d, _reason):
        if allocation_mode == "equal_weight_strict":
            _alloc_skips.append({"code": _code, "entry_date": _d, "reason": _reason})

    cash = float(initial_cash)
    positions = []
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
        for code in raw_panel:
            bar = idx.bar(code, d)
            if bar:
                last_close[code] = bar["close"]
        # 1) 公司行为
        for pos in positions:
            for a in _corp_on(corp_actions.get(pos["code"], []), d):
                old_sh = pos["shares"]
                if a["share_multiplier"] != 1.0:
                    pos["shares"] = int(round(old_sh * a["share_multiplier"]))
                    if pos["tp"]: pos["tp"] = pos["tp"] / a["share_multiplier"]
                    if pos["stop"]: pos["stop"] = pos["stop"] / a["share_multiplier"]
                _cash_ps = float(a.get("cash_per_share") or 0.0)
                if _cash_ps:
                    # P0-01：现金分红除权日价格下移，止盈/止损价须同步下移相同金额（否则误触/漏触）
                    if pos["tp"]: pos["tp"] = max(0.0, pos["tp"] - _cash_ps)
                    if pos["stop"]: pos["stop"] = max(0.0, pos["stop"] - _cash_ps)
                pos["div_cash"] += old_sh * a["cash_per_share"] * (1 - div_tax)
                cash += old_sh * a["cash_per_share"] * (1 - div_tax)
        # 2) 退出
        still = []
        for pos in positions:
            if d <= pos["entry_date"]:
                still.append(pos); continue
            bar = idx.bar(pos["code"], d)
            pc = _exrights_ref(idx.prev_close(pos["code"], d), _corp_on(corp_actions.get(pos["code"], []), d))
            rule = trading_rules.get_rule(pos["code"], trade_date=d,
                                          reference_price=(bar["close"] if bar else pos["entry_price"]))
            lim_dn = rule.limit_down_pct
            deadline_hit = (d >= pos["deadline_date"])
            hold_days = sum(1 for x in idx.all_dates if pos["entry_date"] < x <= d)
            if pos.get("stop_pending") and _tradable(bar, pc, tick, lim_dn):
                fill = bar["open"]
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                delay = sum(1 for x in idx.all_dates if pos.get("stop_trigger_date") and pos["stop_trigger_date"] < x <= d)
                closed.append(_close_record(pos, d, fill, "SL", proceeds, hold_days,
                                            stop_status="STOP_FILLED_DELAYED",
                                            blocked_reason=pos.get("stop_blocked_reason"),
                                            delay_days=delay, stop_trigger_date=pos.get("stop_trigger_date")))
                continue
            ev = _eval_exit_day(bar, pc, pos["tp"], pos["stop"], cfg, tick, lim_dn, deadline_hit)
            if ev["action"] in ("TP", "SL", "TIME"):
                fill = ev["fill"]
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                closed.append(_close_record(pos, d, fill, ev["action"], proceeds, hold_days,
                                            stop_status=("STOP_FILLED" if ev["action"] == "SL" else "NONE")))
            elif ev["action"] == "BLOCKED":
                if ev.get("stop_triggered") or pos.get("stop_pending"):
                    if not pos.get("stop_pending"):
                        pos["stop_trigger_date"] = d
                    pos["stop_pending"] = True
                    pos["stop_blocked_reason"] = ev["reason"]
                still.append(pos)
            else:
                still.append(pos)
        positions = still
        # 3) 入场
        for o in by_entry.get(d, []):
            code = o["code"]
            if len(positions) >= max_positions:
                unfilled["position_limit"] = unfilled.get("position_limit", 0) + 1
                _allocation_skip(code, d, "position_limit"); continue
            bar = idx.bar(code, d)
            if bar is None or bar["volume"] <= 0:
                unfilled["suspended_entry"] = unfilled.get("suspended_entry", 0) + 1
                _allocation_skip(code, d, "suspended_entry"); continue
            pc = _exrights_ref(idx.prev_close(code, d), _corp_on(corp_actions.get(code, []), d))
            rule = trading_rules.get_rule(code, trade_date=d, reference_price=bar["close"])
            if _limit_locked(bar["high"], bar["low"], pc, rule.limit_up_pct, tick, up=True):
                unfilled["limit_up_locked"] = unfilled.get("limit_up_locked", 0) + 1
                _allocation_skip(code, d, "limit_up_locked"); continue
            if allocation_mode == "equal_weight_strict":
                # P0-01：严格等权——目标资金固定；买不起一手则不建仓，绝不回退占用全部剩余现金
                if per_target_budget is None:
                    unfilled["insufficient_cash"] = unfilled.get("insufficient_cash", 0) + 1
                    _allocation_skip(code, d, "no_equal_weight_target"); continue
                shares = size_by_cash(per_target_budget, bar["open"], cfg)
                if shares <= 0:
                    unfilled["below_equal_weight_lot"] = unfilled.get("below_equal_weight_lot", 0) + 1
                    _allocation_skip(code, d, "target_below_one_lot"); continue
                cost = float(F.order_buy_cost(shares, bar["open"], cfg)["total_cost"])
                if cost > cash + 1e-9:
                    unfilled["insufficient_cash"] = unfilled.get("insufficient_cash", 0) + 1
                    _allocation_skip(code, d, "insufficient_cash"); continue
            else:
                per_pos = initial_cash / max(1, max_positions)
                budget = min(cash, per_pos)
                shares = size_by_cash(budget, bar["open"], cfg)
                if shares <= 0 and cash >= bar["open"] * cfg.lot_size:
                    shares = size_by_cash(cash, bar["open"], cfg)
                if shares <= 0:
                    unfilled["insufficient_cash"] = unfilled.get("insufficient_cash", 0) + 1
                    _allocation_skip(code, d, "insufficient_cash"); continue
                cost = float(F.order_buy_cost(shares, bar["open"], cfg)["total_cost"])
            cash -= cost
            positions.append({"code": code, "strategy": o["strategy"], "horizon": o["horizon"],
                              "entry_date": d, "entry_price": bar["open"], "shares": int(shares),
                              "entry_shares": int(shares),
                              "invested_basis": float(shares) * bar["open"],
                              "entry_cost": cost, "tp": o.get("tp"), "stop": o.get("stop"),
                              "deadline_date": o["deadline_date"], "div_cash": 0.0,
                              "sample_id": o.get("sample_id"), "prediction_date": o.get("prediction_date"),
                              "algorithm_version": o.get("algorithm_version"),
                              "hold_days_calc": 0, "stop_pending": False,
                              "stop_trigger_date": None, "stop_blocked_reason": None})
            if allocation_mode == "equal_weight_strict":
                ew_built.append({"code": code, "shares": int(shares), "entry_price": bar["open"],
                                 "invested": round(float(shares) * bar["open"], 2),
                                 "entry_cost": round(cost, 2),
                                 "weight_of_initial_cash": round(cost / initial_cash, 6)})
        # 4) mark-to-market
        holdings_value = 0.0; invested = 0.0
        for pos in positions:
            lc = _last_close(pos["code"], d)
            if lc is not None:
                holdings_value += pos["shares"] * lc
            invested += pos.get("invested_basis", pos["shares"] * pos["entry_price"])
        equity_curve.append({"date": d, "cash": round(cash, 2), "holdings_value": round(holdings_value, 2),
                             "equity": round(cash + holdings_value, 2), "n_positions": len(positions),
                             "invested": round(invested, 2), "phase": "trading"})

    # ---- P0-02：期末清算（可选，需可成交检查 + 完整成本）----
    if liquidate_at_end and positions:
        d = timeline[-1]
        remaining = []
        for pos in positions:
            bar = idx.bar(pos["code"], d)
            pc = _exrights_ref(idx.prev_close(pos["code"], d), _corp_on(corp_actions.get(pos["code"], []), d))
            rule = trading_rules.get_rule(pos["code"], trade_date=d,
                                          reference_price=(bar["close"] if bar else pos["entry_price"]))
            hold_days = sum(1 for x in idx.all_dates if pos["entry_date"] < x <= d)
            if _tradable(bar, pc, tick, rule.limit_down_pct):
                fill = bar["close"]  # 期末按当日收盘价清算
                proceeds = float(F.order_sell_proceeds(pos["shares"], fill, cfg)["net_proceeds"])
                cash += proceeds
                closed.append(_close_record(pos, d, fill, "TIME_LIQUIDATION", proceeds, hold_days))
            else:
                remaining.append(pos)   # 无法成交 → 仍 OPEN_AT_END
        positions = remaining
        # 追加最终权益记录（清算后，反映卖出成本）
        hv = 0.0; inv = 0.0
        for pos in positions:
            lc = _last_close(pos["code"], d)
            if lc is not None:
                hv += pos["shares"] * lc
            inv += pos.get("invested_basis", pos["shares"] * pos["entry_price"])
        equity_curve.append({"date": d, "cash": round(cash, 2), "holdings_value": round(hv, 2),
                             "equity": round(cash + hv, 2), "n_positions": len(positions),
                             "invested": round(inv, 2), "phase": "post_liquidation"})

    # ---- OPEN_AT_END：剩余持仓（不假造成交），以最后可得价 MTM ----
    open_positions = []
    last_d = timeline[-1] if timeline else None
    for pos in positions:
        lc = _last_close(pos["code"], last_d)
        mv = (pos["shares"] * lc) if lc is not None else None
        upnl = (mv - pos["entry_cost"]) if mv is not None else None
        open_positions.append({
            "code": pos["code"], "strategy": pos["strategy"], "horizon": pos["horizon"],
            "prediction_date": pos.get("prediction_date"), "sample_id": pos.get("sample_id"),
            "model_version": pos.get("algorithm_version"),
            "entry_date": pos["entry_date"], "entry_price": pos["entry_price"], "shares": pos["shares"],
            "entry_shares": pos.get("entry_shares"),
            "entry_cost": round(pos["entry_cost"], 2), "last_close": (round(lc, 4) if lc is not None else None),
            "market_value": (round(mv, 2) if mv is not None else None),
            "unrealized_pnl": (round(upnl, 2) if upnl is not None else None),
            "unrealized_return": (round(upnl / pos["entry_cost"], 6) if (upnl is not None and pos["entry_cost"]) else None),
            "div_cash": round(pos["div_cash"], 2), "deadline_date": pos["deadline_date"],
            "stop_pending": bool(pos.get("stop_pending")), "status": "OPEN_AT_END",
        })

    metrics = _portfolio_metrics(equity_curve, closed, open_positions, initial_cash, unfilled, n_orders)
    result = {"status": "OK" if (closed or open_positions) else "NO_TRADES",
              "equity_curve": equity_curve, "trades": closed, "open_positions": open_positions,
              "unfilled": unfilled, "metrics": metrics}
    if allocation_mode == "equal_weight_strict":
        result["allocation"] = _ew_allocation_summary(
            ew_built, _ew_target_codes, _alloc_skips, initial_cash, per_target_budget)
    return result


def _ew_allocation_summary(ew_built, target_codes, skips, initial_cash, per_target_budget):
    """P0-01：被动等权建仓资金分配汇总（建仓数/未建仓原因/未投资现金/每股权重/是否 PARTIAL）。"""
    built_codes = {b["code"] for b in ew_built}
    skip_reason = {}
    for sk in skips:
        skip_reason.setdefault(sk["code"], sk["reason"])
    unbuilt = [{"code": c, "reason": skip_reason.get(c, "not_built")}
               for c in target_codes if c not in built_codes]
    invested = round(sum(b["entry_cost"] for b in ew_built), 2)
    uninvested = round(float(initial_cash) - invested, 2)
    weights = {b["code"]: round(b["invested"] / float(initial_cash), 6) for b in ew_built}
    n_target = len(target_codes)
    full = (n_target > 0 and len(built_codes) == n_target)
    return {
        "mode": "equal_weight_strict",
        "n_target": n_target, "n_built": len(built_codes),
        "target_cash_per_stock": (round(float(per_target_budget), 2) if per_target_budget is not None else None),
        "built_codes": sorted(built_codes),
        "unbuilt": unbuilt,
        "invested_total": invested,
        "uninvested_cash": uninvested,
        "per_stock_weight_of_initial_cash": weights,
        "allocation_status": "FULL_EQUAL_WEIGHT" if full else "PARTIAL_ALLOCATION",
        "note": ("全部目标股票已等权建仓" if full else
                 "部分股票因目标等权资金买不起整手而未建仓；未回退占用剩余现金，剩余现金保留为现金"),
    }


def _portfolio_metrics(equity_curve, closed, open_positions, initial_cash, unfilled, n_orders):
    if not equity_curve:
        return {"status": "NO_EQUITY", "n_orders": n_orders}
    eq = np.array([x["equity"] for x in equity_curve], float)
    init = float(initial_cash)
    final = float(eq[-1])
    cum_ret = final / init - 1.0
    # The equity curve starts on the first entry date.  Include the initial
    # cash baseline so a loss taken immediately after entry is not reported as
    # a zero drawdown merely because no later point exceeds the first mark.
    peak = init; peak_i = -1; peak_value = init
    mdd = 0.0; mdd_peak_i = -1; mdd_peak_value = init; mdd_trough_i = 0
    for i, v in enumerate(eq):
        if v > peak:
            peak = v; peak_i = i; peak_value = v
        dd = peak - v
        if dd > mdd:
            mdd = dd; mdd_peak_i = peak_i
            mdd_peak_value = peak_value; mdd_trough_i = i
    if mdd > 0:
        recover_i = mdd_trough_i
        for i in range(mdd_trough_i, len(eq)):
            if eq[i] >= mdd_peak_value:
                recover_i = i; break
        else:
            recover_i = len(eq) - 1
        mdd_dur = recover_i - mdd_peak_i
    else:
        mdd_dur = 0
    n = len(eq)
    annualized = None
    if n >= 20 and final > 0:
        annualized = (final / init) ** (252.0 / n) - 1.0
    # 已实现（closed）vs 未实现（open at end）
    pnls = [t["net_pnl"] for t in closed]
    wins = [p for p in pnls if p > 0]; losses = [p for p in pnls if p < 0]
    gw = sum(wins); gl = -sum(losses)
    realized_pnl = round(sum(pnls), 2)
    open_val = sum(p["market_value"] for p in open_positions if p["market_value"] is not None)
    unrealized_pnl = round(sum(p["unrealized_pnl"] for p in open_positions if p["unrealized_pnl"] is not None), 2)
    util = float(np.mean([x["invested"] / init for x in equity_curve])) if equity_curve else 0.0
    avg_positions = float(np.mean([x["n_positions"] for x in equity_curve])) if equity_curve else 0.0
    blocked_limitdown = sum(1 for t in closed if str(t.get("stop_status", "")).startswith("STOP_BLOCKED_LIMITDOWN"))
    blocked_suspension = sum(1 for t in closed if str(t.get("stop_status", "")).startswith("STOP_BLOCKED_SUSPENSION"))
    delayed = sum(1 for t in closed if t.get("stop_status") == "STOP_FILLED_DELAYED")
    n_entries = len(closed) + len(open_positions)
    return {
        "status": "OK" if (closed or open_positions) else "NO_TRADES",
        "initial_cash": round(init, 2), "final_equity": round(final, 2),
        "cumulative_return": round(cum_ret, 6), "annualized_return": (round(annualized, 6) if annualized is not None else None),
        "max_drawdown": round(mdd, 2), "max_drawdown_pct": round(mdd / max(eq[mdd_peak_i], 1e-9), 6),
        "max_drawdown_duration_days": int(mdd_dur),
        "n_days": n, "n_trades": len(closed), "n_open_at_end": len(open_positions), "n_entries": n_entries,
        "win_rate": round(len(wins) / len(closed), 4) if closed else None,
        "winning_trade_count": len(wins), "losing_trade_count": len(losses),
        "profit_factor": round(gw / gl, 4) if gl > 0 else None,
        "avg_trade_net_return": round(float(np.mean([t["net_return"] for t in closed])), 6) if closed else None,
        "total_realized_pnl": realized_pnl,
        "open_positions_value": round(open_val, 2),
        "total_unrealized_pnl": unrealized_pnl,
        "total_pnl_realized_plus_unrealized": round(realized_pnl + unrealized_pnl, 2),
        "capital_utilization": round(util, 4),
        "avg_positions": round(avg_positions, 3),
        "stop_blocked_limitdown_trades": blocked_limitdown,
        "stop_blocked_suspension_trades": blocked_suspension,
        "delayed_stop_fill_trades": delayed,
        "unfilled_total": int(sum(unfilled.values())), "unfilled_by_reason": dict(unfilled),
        "n_orders": n_orders,
        "fill_rate": round(n_entries / n_orders, 4) if n_orders else None,
        "note": ("无成交，空仓=0 不代表盈利" if not (closed or open_positions) else
                 ("期末有 %d 笔未平仓(OPEN_AT_END)，已计入未实现收益，未假造成交" % len(open_positions) if open_positions else "")),
    }
