"""增量15.2 · 第二阶段决策级历史回测（Decision Backtest Integrity Hardening）。

闭环：历史预测事件 → 候选买入价 → 日线成交近似 → 持有期路径 → TP1/TP2/止损/时间分批卖出 →
复用 formulas 双边成本 → 净利润 → 策略指标 → 真实账户资金曲线/回撤。

15.2 加固：
- P0-01 真实数据门禁封闭：生产入口 run_decision_backtest **不接收**任何调用方资格检查函数；
  服务端 _server_verify_eligible_integrity 精确反查 OOS Evaluation 并逐字段核对 event↔evaluation 关系
  (symbol/horizon/model_name/model_version/feature_version/calibration_version/model_artifact_id/eligibility/非fixture)；
  测试注入走隔离入口 run_decision_backtest_isolated_for_tests。
- P0-02 单笔与账户资金统一：_run_backtest 用 初始资金*position_fraction 作为单笔预算→买入股数；账户模拟使用
  实际现金流(invested_cash/net_pnl) + 每日按收盘价盯市 + 已实现/账户最大回撤 + 对账。
- P0-03 触及 vs 成交彻底分离：estimated_fill_probability 无校准模型→None（绝不复制 predicted_touch_probability）；
  actual_fill_rate 无真实成交证据→None；保留 fill_evidence_type/calibration_version/sample_count/evidence_fingerprint。
- P0-06 交易周期边界：非法 horizon→BLOCKED（不再默认 T+1）；缺 anchor_close→BLOCKED（不用 Close P50 冒充）；
  TP2<TP1→禁用且标注；tp1_fraction 越界→降级默认并标注。

诚实边界：日线 OHLC 仅近似触及；真实样本=0→BLOCKED；账户盯市为 ESTIMATE（整仓近似，非逐笔现金流）。
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import statistics

from . import formulas as F

_TICK = 0.01
CALC_VERSION = "decision_backtest_v3"
_QT = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))

ASSUMPTIONS = [
    "daily_ohlc_fill_approximation：日线仅用 high/low 近似判断挂单价是否被触及，非排队撮合证明。",
    "touch_vs_fill_separated：predicted_touch_probability 由 Low 分布插值；无校准模型 estimated_fill_probability=null；无真实成交证据 actual_fill_rate=null。",
    "conservative_same_bar_rule：同一日内止盈与止损都被触及时，保守假定先触发止损。",
    "t_plus_1：买入当日不可卖，卖出扫描从买入次一交易日起。",
    "mae_mfe_post_entry_only：MAE/MFE 仅用买入日之后的路径。",
    "account_daily_mark_to_market：账户净值为 ESTIMATE（按收盘价整仓盯市近似，非逐笔现金流）。",
    "cost_from_formulas：净利润/收益率由 formulas.order_buy_cost/order_sell_proceeds 逐批计算。",
    "no_future_leakage：仅使用预测时点之后的真实路径。",
]


def _align(p, tick=_TICK):
    try:
        return F.align_tick(float(p), tick)
    except Exception:
        return round(float(p), 2)


def _horizon_days(horizon):
    """解析 T+N；非法 horizon 返回 None（调用方须 BLOCKED，绝不默认 T+1）。"""
    s = str(horizon or "").upper().replace(" ", "")
    m = re.fullmatch(r"T\+?(\d+)", s)
    if not m:
        return None
    n = int(m.group(1))
    return n if n >= 1 else None


def _num(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _days_between(d0, d1):
    """返回 d1-d0 的天数（>=0）；无法解析返回 0。"""
    try:
        import datetime as _dt
        a = _dt.date.fromisoformat(str(d0)[:10]); b = _dt.date.fromisoformat(str(d1)[:10])
        return max(0, (b - a).days)
    except Exception:
        return 0


def _quantile_points(dist):
    pts = []
    for k, p in _QT:
        v = _num((dist or {}).get(k))
        if v is not None:
            pts.append((v, p))
    pts.sort()
    return pts


def predicted_touch_probability(price, low_dist):
    """由 Low 分布分位估计 P(最低价 <= price)（线性插值近似）—— 这是**价格触及**近似，不是真实成交概率。"""
    pts = _quantile_points(low_dist)
    if not pts:
        return None
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    price = float(price)
    if len(xs) == 1:
        return 0.5
    if price <= xs[0]:
        span = xs[1] - xs[0]
        return round(max(0.01, ys[0] * (1 - (xs[0] - price) / span)) if span > 0 else 0.05, 3)
    if price >= xs[-1]:
        span = xs[-1] - xs[0]
        return round(min(0.99, ys[-1] + (1 - ys[-1]) * min(1.0, (price - xs[-1]) / span)) if span > 0 else 0.95, 3)
    i = bisect.bisect_right(xs, price)
    x0, x1 = xs[i - 1], xs[i]
    y0, y1 = ys[i - 1], ys[i]
    if x1 == x0:
        return round(y1, 3)
    return round(y0 + (y1 - y0) * (price - x0) / (x1 - x0), 3)


# 向后兼容别名（历史测试/调用方）——语义仍是"触及"近似，非成交
estimated_low_fill_probability = predicted_touch_probability


def simulate_entry_candidates(current_close, low_dist, bars, entry_window, discounts):
    """对每个候选买入折扣价，判断日线是否触及。P0-03：触及概率 ≠ 成交概率（无模型即 null）。"""
    out = []
    for d in discounts:
        cand = _align(current_close * (1 - float(d)))
        ptp = predicted_touch_probability(cand, low_dist)
        fill_idx = None
        fill_price = None
        for i, b in enumerate(bars[:max(0, int(entry_window))]):
            lo = _num(b.get("low"))
            if lo is not None and lo <= cand:
                o = _num(b.get("open"))
                fill_price = round(min(o, cand), 4) if (o is not None and o <= cand) else cand
                fill_idx = i
                break
        out.append({"discount": float(d), "candidate_price": cand,
                    "touched": fill_idx is not None, "fill_bar_index": fill_idx, "fill_price": fill_price,
                    "predicted_touch_probability": ptp,
                    "estimated_fill_probability": None,     # 无校准成交模型 -> null（禁止复制触及概率）
                    "historical_touch_rate": None,           # 需历史真实行情统计
                    "actual_fill_rate": None,                # 需真实委托/成交记录
                    "fill_evidence_type": "daily_ohlc_touch_only",
                    "calibration_version": None, "sample_count": 0, "evidence_fingerprint": None})
    return out


def _exit_batches(entry_price, window, tp1, tp2, stop, total_shares, cfg, tp1_fraction, lot):
    """分批卖出（保守）。返回 (batches, remaining)。batches=[{shares,price,reason,bar_index}]。"""
    batches = []
    remaining = int(total_shares)
    tp1_done = False
    tp1_batch = F.round_lot(int(round(total_shares * float(tp1_fraction))), lot)
    if tp2 is not None and tp1_batch >= total_shares:
        tp1_batch = F.round_lot(total_shares - lot, lot)
    if tp1_batch <= 0:
        tp1_batch = min(total_shares, lot) if total_shares >= lot else total_shares
    for i, b in enumerate(window):
        if remaining <= 0:
            break
        o = _num(b.get("open")); hi = _num(b.get("high")); lo = _num(b.get("low"))
        if hi is None or lo is None:
            continue
        stop_hit = stop is not None and lo <= stop
        tp1_hit = tp1 is not None and hi >= tp1
        tp2_hit = tp2 is not None and hi >= tp2
        if stop_hit:
            px = round(o, 4) if (o is not None and o <= stop) else round(stop, 4)
            batches.append({"shares": remaining, "price": px, "reason": "stop_loss", "bar_index": i})
            remaining = 0
            break
        if (not tp1_done) and tp1_hit:
            n = min(tp1_batch, remaining)
            px = round(o, 4) if (o is not None and o >= tp1) else round(tp1, 4)
            batches.append({"shares": n, "price": px, "reason": "take_profit_1", "bar_index": i})
            remaining -= n
            tp1_done = True
        if tp1_done and tp2_hit and remaining > 0:
            px = round(o, 4) if (o is not None and o >= tp2) else round(tp2, 4)
            batches.append({"shares": remaining, "price": px, "reason": "take_profit_2", "bar_index": i})
            remaining = 0
            break
    if remaining > 0 and window:
        c = _num(window[-1].get("close"))
        if c is not None:
            batches.append({"shares": remaining, "price": round(c, 4), "reason": "time_exit",
                            "bar_index": len(window) - 1})
            remaining = 0
    return batches, remaining


def _net_from_batches(total_shares, entry_price, batches, cfg):
    buy = F.order_buy_cost(total_shares, entry_price, cfg)
    if not buy.get("valid"):
        return None
    total_sell_net = 0.0
    total_sell_fees = 0.0
    gross = 0.0
    for b in batches:
        s = F.order_sell_proceeds(b["shares"], b["price"], cfg)
        if not s.get("valid"):
            return None
        b["amount"] = round(float(b["price"]) * int(b["shares"]), 4)
        b["fees"] = s.get("fees")
        b["net_proceeds"] = s.get("net_proceeds")
        total_sell_net += s["net_proceeds"]
        total_sell_fees += s["fees"]
        gross += (float(b["price"]) - float(entry_price)) * int(b["shares"])
    base = buy["total_cost"]
    net = total_sell_net - base
    return {"gross_pnl": round(gross, 4), "net_pnl": round(net, 4),
            "net_return": round(net / base, 6) if base else None,
            "cost_rate": round((buy["fees"] + total_sell_fees) / base, 6) if base else None,
            "cost_config_version": cfg.version, "buy_fees": buy["fees"], "sell_fees": round(total_sell_fees, 4),
            "buy_total_cost": base, "sell_net_total": round(total_sell_net, 4),
            "buy_shares": int(total_shares), "buy_price_used": round(float(entry_price), 4)}


def _build_trade_ledger(trade_id, entry_date, fill_price, total_shares, batches, exit_window, net):
    """P0-03：把单笔交易拆成可逐日结算的 BUY/SELL 交易事件账本（含费用/净现金流/剩余股数，可逐笔追溯）。"""
    if not net or not net.get("buy_total_cost"):
        return []
    buy_total = float(net["buy_total_cost"])
    ledger = [{"type": "BUY", "trade_id": trade_id, "date": entry_date,
               "shares": int(total_shares), "price": round(float(fill_price), 4),
               "amount": round(float(fill_price) * int(total_shares), 4),
               "fees": net.get("buy_fees"), "net_cash_change": -round(buy_total, 4),
               "remaining_shares": int(total_shares)}]
    rem = int(total_shares)
    for b in batches:
        bi = b.get("bar_index")
        d = exit_window[bi].get("date") if (isinstance(bi, int) and 0 <= bi < len(exit_window)) else None
        s = int(b.get("shares") or 0)
        rem -= s
        ledger.append({"type": "SELL", "trade_id": trade_id, "date": d,
                       "shares": s, "price": round(float(b.get("price") or 0), 4),
                       "amount": b.get("amount"), "fees": b.get("fees"),
                       "net_proceeds": b.get("net_proceeds"), "reason": b.get("reason"),
                       "remaining_shares": rem})
    return ledger


def simulate_trade(pred_event, bars, cost_cfg=None, params=None):
    """回放单条预测 -> 分批成交/退出 -> 净收益 + 实际现金流。bars[0]=T+1（预测时点之后的日线）。"""
    params = params or {}
    cfg = cost_cfg or F.TradingCostConfig()
    dist = pred_event.get("pred_distribution") or {}
    high_dist = dist.get("high") or {}
    low_dist = dist.get("low") or {}
    base = {"prediction_event_id": pred_event.get("prediction_event_id"),
            "symbol": pred_event.get("symbol"), "horizon": pred_event.get("horizon"),
            "filled": False, "exited": False,
            "predicted_touch_probability": None, "estimated_fill_probability": None,
            "historical_touch_rate": None, "actual_fill_rate": None, "fill_evidence_type": "none",
            "calibration_version": None, "sample_count": 0, "evidence_fingerprint": None,
            "batches": [], "net_pnl": None, "net_return": None, "invested_cash": None,
            "holding_mode": str(params.get("holding_mode", "anchor_fixed")),
            "position_fraction": float(params.get("position_fraction", 1.0))}

    # P0-06：非法 horizon 必须 BLOCKED，不默认 T+1
    hd = _horizon_days(pred_event.get("horizon"))
    if hd is None:
        base["reason"] = "illegal_horizon"
        base["status_hint"] = "BLOCKED"
        return base
    # P0-06：缺真实 anchor_close 不得用预测 Close P50 冒充
    current_close = _num(pred_event.get("anchor_close"))
    if current_close is None:
        current_close = _num(pred_event.get("current_close"))
    if current_close is None:
        base["reason"] = "missing_anchor_close"
        base["status_hint"] = "BLOCKED"
        return base
    if not bars:
        base["reason"] = "missing_anchor_or_bars"
        return base

    entry_discount = float(params.get("entry_discount", 0.005))
    entry_window = int(params.get("entry_window", hd))
    capital = float(params.get("capital", 100000.0))
    lot = int(getattr(cfg, "lot_size", 100))

    cand = _align(current_close * (1 - entry_discount))
    fill_idx = None
    fill_price = None
    for i, b in enumerate(bars[:max(1, entry_window)]):
        lo = _num(b.get("low"))
        if lo is not None and lo <= cand:
            o = _num(b.get("open"))
            fill_price = round(min(o, cand), 4) if (o is not None and o <= cand) else cand
            fill_idx = i
            break
    ptp = predicted_touch_probability(cand, low_dist)
    base.update({"entry_candidate_price": cand, "predicted_touch_probability": ptp,
                 "estimated_fill_probability": None,   # P0-03：无校准成交模型
                 "fill_evidence_type": "daily_ohlc_touch_only"})
    if fill_idx is None:
        base["reason"] = "unfilled"
        return base
    # P0-03 额外预算约束：实际买入总成本(含买入费用)必须 <= 单笔预算；整手取整后超预算则逐步递减
    shares = F.round_lot(int(capital // max(fill_price, 1e-9)), lot)
    while shares > 0:
        _bc = F.order_buy_cost(shares, fill_price, cfg)
        if _bc.get("valid") and _bc["total_cost"] <= capital + 1e-9:
            break
        shares -= lot
    if shares <= 0:
        base.update({"filled": False, "reason": "insufficient_capital_for_one_lot",
                     "shares": 0, "invested_cash": 0.0, "budget": round(float(capital), 4),
                     "skip_reason": "资金不足一手(含买入费用)，不产生虚假有效持仓"})
        return base

    tp1 = _num(high_dist.get("p50")) or _align(fill_price * (1 + float(params.get("tp1_pct", 0.05))))
    tp2 = _num(high_dist.get("p90")) or _align(fill_price * (1 + float(params.get("tp2_pct", 0.10))))
    stop = _num(low_dist.get("p10")) or _align(fill_price * (1 - float(params.get("stop_pct", 0.05))))
    notes = []
    # P0-06：TP2 低于 TP1 -> 禁用 TP2（不得在错误关系下继续执行止盈）
    if tp1 is not None and tp2 is not None and tp2 < tp1:
        notes.append("tp2_lt_tp1_disabled")
        tp2 = None
    # P0-06：tp1_fraction 合法范围校验（0<frac<1），越界降级默认并标注
    tp1_frac_raw = float(params.get("tp1_fraction", 0.5))
    if not (0.0 < tp1_frac_raw < 1.0):
        notes.append("tp1_fraction_invalid_defaulted_0.5")
        tp1_frac = 0.5
    else:
        tp1_frac = tp1_frac_raw

    entry_date = bars[fill_idx].get("date")
    mode = base["holding_mode"]
    if mode == "after_fill":
        exit_window = bars[fill_idx + 1: fill_idx + 1 + hd]
    else:  # anchor_fixed：目标日 = bars[hd-1]，卖出扫描 bars[fill_idx+1 : hd]
        exit_window = bars[fill_idx + 1: hd] if hd > fill_idx + 1 else []

    base.update({"filled": True, "fill_price": round(fill_price, 4), "fill_bar_index": fill_idx,
                 "shares": shares, "take_profit_1": round(tp1, 4) if tp1 else None,
                 "take_profit_2": round(tp2, 4) if tp2 else None,
                 "stop_loss_price": round(stop, 4) if stop else None, "entry_date": entry_date,
                 "validation_notes": notes})
    if not exit_window:
        base["reason"] = "incomplete_no_exit_window"
        return base

    batches, remaining = _exit_batches(fill_price, exit_window, tp1, tp2, stop, shares, cfg, tp1_frac, lot)
    # P0-03：为每个卖出批次绑定真实成交日期（bar_index -> exit_window 的 date），供逐日账本结算
    for _b in batches:
        _bi = _b.get("bar_index")
        _b["date"] = (exit_window[_bi].get("date")
                      if (_bi is not None and 0 <= _bi < len(exit_window)) else None)
    if not batches:
        base["reason"] = "incomplete_no_exit"
        return base
    last_bar = batches[-1]["bar_index"]
    exit_date = exit_window[last_bar].get("date") if (last_bar is not None and 0 <= last_bar < len(exit_window)) else None
    net = _net_from_batches(shares, fill_price, batches, cfg)
    base.update({"batches": batches, "exit_date": exit_date,
                 "exit_price": round(float(batches[-1]["price"]), 4),
                 "exit_reason": batches[-1]["reason"],
                 "primary_exit_reason": batches[0]["reason"],
                 "holding_days_actual": (last_bar + 2) if last_bar is not None else None,
                 "exited": True})
    if net:
        base.update({k: net[k] for k in ("gross_pnl", "net_pnl", "net_return", "cost_rate",
                                         "cost_config_version", "buy_fees", "sell_fees",
                                         "buy_total_cost", "sell_net_total")})
        base["invested_cash"] = net["buy_total_cost"]

    # P0-03：为每笔交易生成明确的「交易事件账本」BUY + 各 SELL 批次（供账户逐日结算与逐笔追溯）
    base["ledger"] = _build_trade_ledger(
        trade_id=base.get("prediction_event_id"), entry_date=entry_date, fill_price=fill_price,
        total_shares=shares, batches=batches, exit_window=exit_window, net=net)

    # 每日盯市标记（供账户 ESTIMATE 净值/未实现回撤）
    abs_exit = fill_idx + 1 + last_bar if last_bar is not None else fill_idx
    marks = []
    for k in range(fill_idx, min(abs_exit, len(bars) - 1) + 1):
        marks.append({"date": bars[k].get("date"), "close": _num(bars[k].get("close"))})
    base["daily_marks"] = marks

    # MAE/MFE：只用买入日之后(post-entry)路径
    post = exit_window
    lows = [_num(b.get("low")) for b in post if _num(b.get("low")) is not None]
    highs = [_num(b.get("high")) for b in post if _num(b.get("high")) is not None]
    if lows:
        base["mae"] = round(max(0.0, -(min(lows) / fill_price - 1.0)), 6)
    if highs:
        base["mfe"] = round((max(highs) / fill_price - 1.0), 6)
    base["mae_mfe_calculation_method"] = "ESTIMATED_POST_ENTRY_DAILY_OHLC"
    base["mae_mfe_evidence_type"] = "daily_ohlc"
    base["mae_mfe_note"] = "买入当日完整 high/low 不计入 MAE/MFE（买入时点不确定，避免买入前低价污染）"
    return base


def _pcts(vals, pcts):
    xs = sorted(float(v) for v in vals if v is not None)
    if not xs:
        return {("p%d" % int(p * 100)): None for p in pcts}

    def _q(p):
        if len(xs) == 1:
            return xs[0]
        pos = p * (len(xs) - 1)
        lo = int(math.floor(pos)); hi = int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
    return {("p%d" % int(p * 100)): round(_q(p), 6) for p in pcts}


def _max_consecutive_losses(net_pnls):
    streak = best = 0
    for p in net_pnls:
        if p is not None and p <= 0:
            streak += 1; best = max(best, streak)
        else:
            streak = 0
    return best


def compute_metrics(trades, min_samples=20):
    entered = len(trades)
    filled = [t for t in trades if t.get("filled")]
    unfilled = [t for t in trades if not t.get("filled")]
    exited = [t for t in filled if t.get("exited")]
    valid = [t for t in filled if t.get("net_pnl") is not None]
    incomplete = [t for t in filled if (not t.get("exited")) or t.get("net_pnl") is None]
    net_pnls = [t["net_pnl"] for t in valid]
    net_rets = [t.get("net_return") for t in valid if t.get("net_return") is not None]
    wins = [p for p in net_pnls if p > 0]
    losses = [p for p in net_pnls if p <= 0]
    gross_loss = abs(sum(losses))
    m = {
        "entered_count": entered, "filled_count": len(filled), "exited_count": len(exited),
        "valid_pnl_count": len(valid), "unfilled_count": len(unfilled), "incomplete_count": len(incomplete),
        "total_trades": entered, "filled": len(filled), "unfilled": len(unfilled),
        "fill_rate": round(len(filled) / entered, 4) if entered else None,
        "win_rate": round(len(wins) / len(valid), 4) if valid else None,
        "avg_win": round(statistics.mean(wins), 4) if wins else None,
        "avg_loss": round(statistics.mean(losses), 4) if losses else None,
        "avg_net_return": round(statistics.mean(net_rets), 6) if net_rets else None,
        "median_net_return": round(statistics.median(net_rets), 6) if net_rets else None,
        "expectancy_net_return": round(statistics.mean(net_rets), 6) if net_rets else None,
        "profit_factor": (round(sum(wins) / gross_loss, 4) if gross_loss > 0 else None),
        "max_single_loss": round(min(net_pnls), 4) if net_pnls else None,
        "max_consecutive_losses": _max_consecutive_losses(net_pnls) if net_pnls else None,
        "mae_pctl": _pcts([t.get("mae") for t in valid], (0.50, 0.75, 0.90, 0.95)),
        "mfe_pctl": _pcts([t.get("mfe") for t in valid], (0.50, 0.75, 0.90, 0.95)),
        "min_samples": int(min_samples),
    }
    eq = peak = mdd = 0.0
    for p in net_pnls:
        eq += float(p); peak = max(peak, eq); mdd = max(mdd, peak - eq)
    m["realized_max_drawdown_abs"] = round(mdd, 4) if net_pnls else None
    per_h = {}
    for t in valid:
        per_h.setdefault(str(t.get("horizon") or "UNKNOWN"), []).append(t)
    m["per_horizon"] = {
        h: {"count": len(ts),
            "win_rate": round(len([x for x in ts if x["net_pnl"] > 0]) / len(ts), 4),
            "avg_net_return": round(statistics.mean([x["net_return"] for x in ts
                                                     if x.get("net_return") is not None]), 6)
            if any(x.get("net_return") is not None for x in ts) else None}
        for h, ts in per_h.items()
    }
    return m


def simulate_account(trades, initial_capital=100000.0, position_fraction=1.0):
    """P0-03 逐笔事件账本账户模拟：BUY / SELL(TP1/TP2/STOP/TIME_EXIT) 按成交日分批结算
    + 每日盯市(ESTIMATE) + 已实现/未实现 + 每日净值最大回撤 + 对账。

    - 单笔预算 budget = initial_capital * position_fraction；trade 带 invested_cash 用实际值，否则回退 budget(assumed)。
    - 分批卖出在各自成交日减少剩余持仓并计入「净卖出现金流」（不再整仓持有到最后一次退出日）。
    - 账户净值 = 可用现金 + 持仓市值(按当日收盘盯市，ESTIMATE)。
    - 终值必须 == 初始资金 + 已成交(taken)交易净利润之和，否则 reconciled=False。
    - 并发持仓受可用现金约束（同一笔资金不得同时买入多只）。
    """
    init_cap = float(initial_capital)
    pf = float(position_fraction)
    out = {"initial_capital": round(init_cap, 2), "position_fraction": pf,
           "cash_accounting": "per_event_ledger", "equity_evidence_type": "ESTIMATE_daily_mark_to_market",
           "equity_definition": "equity = cash + position_market_value(close MTM)"}
    # P0-03 额外预算约束：参数合法性校验
    _param_errors = []
    if not (init_cap > 0) or not math.isfinite(init_cap):
        _param_errors.append("invalid_initial_capital(<=0)")
    if not (0.0 < pf <= 1.0) or not math.isfinite(pf):
        _param_errors.append("invalid_position_fraction(not in (0,1])")
    if _param_errors:
        out.update({"final_equity": round(init_cap, 2), "net_profit": 0.0, "net_return": 0.0,
                    "max_drawdown_pct": None, "max_drawdown_abs": None,
                    "realized_max_drawdown_abs": None, "unrealized_max_drawdown_abs": None,
                    "trades_taken": 0, "trades_skipped_insufficient_cash": 0,
                    "max_concurrent_positions": 0, "reconciled": False,
                    "formal_ok": False, "param_errors": _param_errors, "ledger": [],
                    "daily_equity": [], "note": "invalid_account_parameters"})
        return out

    budget = init_cap * pf
    valid = [t for t in trades if t.get("net_pnl") is not None
             and t.get("entry_date") and t.get("exit_date")]
    # P0-03 boundary：已成交但【未平仓】的交易不得被静默排除，须真正进入账户持仓与每日净值
    #   （BUY 扣实际现金 → 剩余股数进入 active → 每日收盘盯市 → 未实现盈亏计入每日净值；
    #    无可靠收盘价则标记估值缺失 valuation_gaps 并阻断完整对账；不伪造 exit_date / net_pnl / 卖出现金流）。
    _open_trades = [t for t in trades if t.get("filled") and int(t.get("shares") or 0) > 0
                    and t.get("entry_date") and (t.get("net_pnl") is None or not t.get("exit_date"))]
    _sim_trades = valid + _open_trades
    if not _sim_trades:
        out.update({"final_equity": round(init_cap, 2), "net_profit": 0.0, "net_return": 0.0,
                    "max_drawdown_pct": None, "max_drawdown_abs": None,
                    "realized_max_drawdown_abs": None, "unrealized_max_drawdown_abs": None,
                    "trades_taken": 0, "trades_skipped_insufficient_cash": 0,
                    "max_concurrent_positions": 0, "reconciled": True,
                    "ledger_integrity": True, "sell_anomalies": [], "valuation_gaps": [],
                    "open_positions_unsettled": 0, "open_positions_end": 0,
                    "ledger": [], "daily_equity": [], "note": "no_simulatable_trades"})
        return out

    trade_ids = {}

    def _tid(t):
        k = id(t)
        if k not in trade_ids:
            trade_ids[k] = "T%04d" % (len(trade_ids) + 1)
        return trade_ids[k]

    # 为每笔交易构建「逐笔事件计划」（含已平仓 valid 与未平仓 _open_trades）
    schedules = []
    for t in _sim_trades:
        tid = _tid(t)
        _is_open = (t.get("net_pnl") is None) or (not t.get("exit_date"))
        buy_cost = t.get("invested_cash")
        buy_cost = float(buy_cost) if buy_cost is not None else float(budget)  # 无实际值->assumed budget
        buy_shares = int(t.get("shares") or 0)
        entry_date = str(t["entry_date"])
        exit_date = str(t["exit_date"]) if t.get("exit_date") else entry_date
        marks = {}
        for mk in (t.get("daily_marks") or []):
            if mk.get("date") is not None and _num(mk.get("close")) is not None:
                marks[str(mk["date"])] = float(_num(mk.get("close")))
        # P0-03：优先使用交易事件账本（BUY + 各 SELL 批次，含日期/股数/净现金流/剩余股数）
        tled = [e for e in (t.get("ledger") or []) if isinstance(e, dict) and e.get("type") in ("BUY", "SELL")]
        sells = []
        if tled:
            for e in tled:
                if e.get("type") == "BUY":
                    if e.get("net_cash_change") is not None:
                        buy_cost = -float(e["net_cash_change"])
                    if e.get("shares"):
                        buy_shares = int(e["shares"])
                else:
                    sells.append((str(e.get("date") or exit_date), int(e.get("shares") or 0),
                                  float(e.get("net_proceeds") or 0.0), e.get("reason"), e.get("price")))
        elif not _is_open:
            batches = [b for b in (t.get("batches") or []) if b.get("net_proceeds") is not None]
            if batches:
                # 分批卖出：使用真实成交日 / 股数 / 净卖出金额
                for b in batches:
                    bd = b.get("date")
                    bd = str(bd) if bd is not None else exit_date
                    sells.append((bd, int(b.get("shares") or 0), float(b["net_proceeds"]),
                                  b.get("reason"), b.get("price")))
            else:
                # 原子交易(daily_marks/无批次)：在 exit_date 整笔退出
                npnl = float(t.get("net_pnl") or 0.0)
                sells.append((exit_date, buy_shares, buy_cost + npnl,
                              t.get("primary_exit_reason") or t.get("reason") or "time_exit",
                              t.get("exit_price")))
        # 未平仓交易：sells 保持为空（不得伪造 exit_date / net_pnl / 卖出现金流）
        schedules.append({"t": t, "tid": tid, "buy_cost": buy_cost, "buy_shares": buy_shares,
                          "entry_date": entry_date, "sells": sells, "marks": marks, "is_open": _is_open})

    all_dates = set()
    for s in schedules:
        all_dates.add(s["entry_date"])
        for sell in s["sells"]:
            all_dates.add(sell[0])
        all_dates.update(s["marks"].keys())
    all_dates = sorted(all_dates)

    buys_by_date, sells_by_date = {}, {}
    for s in schedules:
        buys_by_date.setdefault(s["entry_date"], []).append(s)
        for sell in s["sells"]:
            sells_by_date.setdefault(sell[0], []).append((s, sell))

    cash = init_cap
    active = {}          # tid -> {"s": schedule, "remaining": int, "last_close": float|None}
    taken, skipped, max_conc = 0, 0, 0
    taken_tids = set()
    daily_equity, ledger = [], []
    sell_anomalies = []
    valuation_gaps = []
    ledger_integrity = True
    peak_acct = init_cap
    mdd_acct_abs = mdd_acct_pct = 0.0
    peak_unreal = init_cap
    mdd_unreal_abs = 0.0
    realized_curve = []
    rpeak = init_cap
    realized_mdd = 0.0
    stale_valuation_days = []
    max_mark_age = 0

    def _cost_basis(st):
        s = st["s"]
        if s["buy_shares"] > 0:
            return st["remaining"] * (s["buy_cost"] / s["buy_shares"])
        return s["buy_cost"] if st["remaining"] > 0 or s["buy_shares"] == 0 else 0.0

    for d in all_dates:
        # 1) 先处理卖出（释放可用资金）
        for (s, sell) in sells_by_date.get(d, []):
            st = active.get(s["tid"])
            if st is None:
                continue
            (sd, shares, net_proceeds, reason, price) = sell
            _sh = int(shares)
            _buy_sh = int(st["s"].get("buy_shares") or 0)
            if _buy_sh <= 0:
                # P0-03(15.6)：Legacy(买入股数未知/<=0) 卖出不得仅凭 net_proceeds 直接增加现金。
                #   必须有明确来源(legacy_source/sell_source) + settlement 类型，且成交股数>0 可核实才可入账；
                #   否则拒绝入账、标记 legacy 异常、ledger_integrity=False（绝不绕过超卖/零股/负股校验）。
                _lg_src = str(s["t"].get("legacy_source") or s["t"].get("sell_source") or "").strip()
                _lg_settle = str(s["t"].get("legacy_settlement_type") or s["t"].get("settlement_type") or "").strip()
                if _sh > 0 and _lg_src and _lg_settle:
                    cash += float(net_proceeds)
                    ledger.append({"trade_id": s["tid"], "date": sd, "type": "SELL", "shares": _sh,
                                   "price": (round(float(price), 4) if price is not None else None),
                                   "net_proceeds": round(float(net_proceeds), 4), "reason": reason,
                                   "legacy_source": _lg_src, "settlement_type": _lg_settle,
                                   "remaining_shares": 0})
                    active.pop(s["tid"], None)
                else:
                    sell_anomalies.append({"trade_id": s["tid"], "date": sd,
                                           "reason": "legacy_unverifiable_sell", "shares": _sh,
                                           "has_source": bool(_lg_src), "has_settlement": bool(_lg_settle)})
                    ledger_integrity = False
                    ledger.append({"trade_id": s["tid"], "date": sd, "type": "SELL_REJECTED",
                                   "shares": _sh, "reason": "legacy_unverifiable_sell",
                                   "rejected_net_proceeds": round(float(net_proceeds), 4),
                                   "remaining_shares": int(st.get("remaining") or 0)})
                continue
            if _sh <= 0:
                sell_anomalies.append({"trade_id": s["tid"], "date": sd,
                                       "reason": "non_positive_sell_shares", "shares": _sh})
                ledger_integrity = False
                continue
            _rem_before = int(st["remaining"])
            if _sh > _rem_before:
                # P0-03 超卖：整笔 SELL 拒绝入账 —— 绝不裁剪股数后仍按原始超卖收入增加现金。
                #   不增加现金、不减少持仓（持仓保持原状，仍计入未平仓），标记账本完整性失败与不可对账。
                sell_anomalies.append({"trade_id": s["tid"], "date": sd, "reason": "oversell",
                                       "sell_shares": _sh, "remaining": _rem_before,
                                       "action": "sell_rejected"})
                ledger_integrity = False
                ledger.append({"trade_id": s["tid"], "date": sd, "type": "SELL_REJECTED",
                               "shares": _sh, "reason": "oversell",
                               "rejected_net_proceeds": round(float(net_proceeds), 4),
                               "remaining_shares": int(st["remaining"])})
                continue
            st["remaining"] = _rem_before - _sh
            cash += float(net_proceeds)
            ledger.append({"trade_id": s["tid"], "date": sd, "type": "SELL",
                           "shares": _sh,
                           "price": (round(float(price), 4) if price is not None else None),
                           "net_proceeds": round(float(net_proceeds), 4), "reason": reason,
                           "remaining_shares": int(st["remaining"])})
            if st["remaining"] <= 0:
                active.pop(s["tid"], None)
        # 2) 再处理买入（受可用现金约束；不足则跳过并记录原因）
        for s in buys_by_date.get(d, []):
            if cash >= s["buy_cost"] - 1e-9:
                cash -= s["buy_cost"]
                active[s["tid"]] = {"s": s, "remaining": int(s["buy_shares"]),
                                    "last_close": None, "last_close_date": None}
                taken += 1
                taken_tids.add(s["tid"])
                max_conc = max(max_conc, len(active))
                ledger.append({"trade_id": s["tid"], "date": s["entry_date"], "type": "BUY",
                               "shares": int(s["buy_shares"]),
                               "price": (round(float(s["t"].get("fill_price")), 4)
                                         if s["t"].get("fill_price") is not None else None),
                               "net_cash_change": round(-s["buy_cost"], 4),
                               "remaining_shares": int(s["buy_shares"])})
            else:
                skipped += 1
                ledger.append({"trade_id": s["tid"], "date": d, "type": "SKIP",
                               "reason": "insufficient_cash_for_trade",
                               "required_cash": round(s["buy_cost"], 4), "cash_available": round(cash, 4)})
        # 3) 每日盯市：持仓按当日收盘估值（ESTIMATE）。P0-03(15.6)：记录估值日期/陈旧标记/缺口天数
        mv = 0.0
        _day_stale = False
        _day_gap_days = 0
        for tid, st in active.items():
            s = st["s"]
            if s["buy_shares"] <= 0:
                mv += s["buy_cost"]        # 无语义股数：按成本近似，不虚增/虚减
                continue
            c = s["marks"].get(d)
            if c is not None:
                st["last_close"] = c
                st["last_close_date"] = d
            px = st["last_close"]
            if px is not None:
                mv += st["remaining"] * float(px)
                if st.get("last_close_date") != d:
                    _gap = _days_between(st.get("last_close_date"), d)
                    st["_stale"] = True; st["_gap_days"] = _gap
                    _day_stale = True; _day_gap_days = max(_day_gap_days, _gap)
                else:
                    st["_stale"] = False; st["_gap_days"] = 0
            else:
                mv += _cost_basis(st)      # 无任何收盘价：按成本近似，标记估值缺失
                st["_stale"] = True
                _day_stale = True
        equity = cash + mv
        _basis_open = sum(_cost_basis(st) for st in active.values())
        _realized_today = (cash - init_cap) + _basis_open
        _unreal_today = mv - _basis_open
        if _day_stale:
            stale_valuation_days.append(d)
            max_mark_age = max(max_mark_age, _day_gap_days)
        daily_equity.append({"date": d, "cash": round(cash, 2), "market_value": round(mv, 2),
                             "equity": round(equity, 2), "realized_pnl": round(_realized_today, 2),
                             "unrealized_pnl": round(_unreal_today, 2),
                             "valuation_date": d, "stale_mark": bool(_day_stale),
                             "mark_age_days": _day_gap_days, "valuation_gap_days": _day_gap_days})
        peak_acct = max(peak_acct, equity)
        dd = peak_acct - equity
        mdd_acct_abs = max(mdd_acct_abs, dd)
        if peak_acct > 0:
            mdd_acct_pct = max(mdd_acct_pct, dd / peak_acct)
        if active:
            peak_unreal = max(peak_unreal, equity)
            mdd_unreal_abs = max(mdd_unreal_abs, peak_unreal - equity)
        # 已实现净值曲线（现金 + 持仓成本）
        eqr = cash + _basis_open
        realized_curve.append(eqr)
        rpeak = max(rpeak, eqr)
        realized_mdd = max(realized_mdd, rpeak - eqr)

    # P0-03：未平仓且全程缺少可靠收盘价 → 估值缺失，阻断完整净值验证（不静默忽略仓位）
    for _tid_gap, _st_gap in active.items():
        if int(_st_gap["s"].get("buy_shares") or 0) > 0:
            if _st_gap.get("last_close") is None:
                valuation_gaps.append({"trade_id": _tid_gap, "reason": "missing_close_for_open_position"})
            elif _st_gap.get("_stale"):
                valuation_gaps.append({"trade_id": _tid_gap,
                                       "reason": "stale_mark_open_position_stale_estimate"})
    final_equity = daily_equity[-1]["equity"] if daily_equity else init_cap
    taken_pnl = sum(float(t["net_pnl"]) for t in valid if _tid(t) in taken_tids)
    expected_final = init_cap + taken_pnl
    reconciled = abs(final_equity - expected_final) < 1e-4
    # P0-03(15.6)：存在陈旧估值（旧价冒充当日）即不可作为完整净值证据 → 不完整对账
    if _open_trades or sell_anomalies or valuation_gaps or not ledger_integrity or active \
            or stale_valuation_days:
        reconciled = False

    out.update({"final_equity": round(final_equity, 2),
                "net_profit": round(final_equity - init_cap, 2),
                "net_return": round((final_equity - init_cap) / init_cap, 6) if init_cap else None,
                "max_drawdown_pct": round(mdd_acct_pct, 6), "max_drawdown_abs": round(mdd_acct_abs, 2),
                "realized_max_drawdown_abs": round(realized_mdd, 2),
                "unrealized_max_drawdown_abs": round(mdd_unreal_abs, 2),
                "trades_taken": taken, "trades_skipped_insufficient_cash": skipped,
                "max_concurrent_positions": max_conc,
                "reconciled": reconciled, "expected_final_equity": round(expected_final, 2),
                "final_cash": round(cash, 2), "open_positions_end": len(active),
                "ledger_integrity": ledger_integrity,
                "sell_anomalies": sell_anomalies, "valuation_gaps": valuation_gaps,
                "stale_valuation_detected": bool(stale_valuation_days),
                "stale_valuation_days": stale_valuation_days, "max_mark_age_days": max_mark_age,
                "open_positions_unsettled": len(_open_trades),
                "daily_equity": daily_equity,
                "ledger": ledger,
                "note": ("逐笔 BUY/SELL 事件账本；超卖整笔拒绝(不虚增现金)；未平仓按收盘盯市计入净值(ESTIMATE)；"
                         "估值缺失/异常→reconciled=False")})
    return out


def _canonical_hash(obj):
    try:
        return hashlib.sha256(
            json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()
    except Exception:
        return None


def _bars_hash(bars):
    """P0-04：对回测实际使用的 OHLC 行情做内容哈希（行情内容一变，指纹必变）。"""
    try:
        norm = [{"date": b.get("date"), "open": _num(b.get("open")), "high": _num(b.get("high")),
                 "low": _num(b.get("low")), "close": _num(b.get("close")),
                 "volume": _num(b.get("volume"))} for b in (bars or [])]
        return _canonical_hash(norm)
    except Exception:
        return None


def _evidence_fp(events, data_status, params=None, cost_cfg=None, bars_hashes=None):
    """P0-04：回测证据指纹完整覆盖输入 —— 事件/评估/标签/预测分布/anchor/模型产物/training manifest/
    标签快照与哈希/OHLC 快照与哈希/provider/data_vintage/adjustment/策略与 TP·SL 参数/持仓模式/仓位比例/
    成本配置(CALC 版本+全部费率)/计算公式版本。使用稳定规范化序列化。"""
    try:
        params = dict(params or {})
        cfg = cost_cfg or F.TradingCostConfig()
        bars_hashes = bars_hashes or {}
        strategy = {k: params.get(k) for k in (
            "entry_discount", "entry_window", "holding_mode", "position_fraction",
            "tp1_fraction", "tp1_pct", "tp2_pct", "stop_pct", "initial_capital", "capital")}
        cost = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
        evs = []
        for e in events:
            eid = str(e.get("prediction_event_id"))
            evs.append({
                "prediction_event_id": eid,
                "evaluation_id": e.get("evaluation_id"),
                "label_id": e.get("label_id"),
                "pred_distribution_hash": _canonical_hash(e.get("pred_distribution")),
                "anchor_close": _num(e.get("anchor_close")),
                "model_artifact_id": e.get("model_artifact_id"),
                "training_manifest_fingerprint": e.get("training_dataset_fingerprint")
                                                  or e.get("training_manifest_fingerprint"),
                "label_snapshot_id": e.get("label_snapshot_id"),
                "label_content_hash": e.get("label_content_hash"),
                "ohlc_snapshot_id": e.get("ohlc_snapshot_id"),
                "ohlc_content_hash": e.get("ohlc_content_hash"),
                "provider": e.get("provider"),
                "data_vintage_id": e.get("data_vintage_id"),
                "adjustment_version": e.get("adjustment_version"),
                "ohlc_bars_hash": bars_hashes.get(eid),
            })
        evs.sort(key=lambda x: x["prediction_event_id"])
        payload = {"events": evs, "data_status": data_status, "strategy": strategy,
                   "cost_config": cost, "calc_formula_version": CALC_VERSION}
        h = _canonical_hash(payload)
        return h[:32] if h else None
    except Exception:
        return None


def _field_eq(rec, event, field):
    rv = rec.get(field); ev = event.get(field)
    if rv is None and ev is None:
        return True
    return (rv is not None and ev is not None and str(rv) == str(ev))


def _server_verify_eligible_integrity(event):
    """P0-01：服务端反查 OOS Evaluation，逐字段精确核对 event↔evaluation 关系（非仅 event_id）。"""
    try:
        from app.prediction.oos_evaluation import repository as oosrepo, schemas
        eid = event.get("prediction_event_id")
        if not eid:
            return False
        recs = oosrepo.list_evaluations(eligibility_status=schemas.ELIGIBLE, include_fixtures=False)
        for r in recs:
            if str(r.get("prediction_event_id")) != str(eid):
                continue
            if r.get("is_test_fixture"):
                continue
            if not all(_field_eq(r, event, f) for f in ("symbol", "horizon", "model_name", "model_version",
                                                        "feature_version", "calibration_version",
                                                        "model_artifact_id")):
                continue
            return True
        return False
    except Exception:
        return False



def _date10(x):
    s = str(x or "").strip()
    return s[:10] if len(s) >= 10 else s


def _recompute_source_evidence_fp(db_event, label, evaluation_rec):
    """P0-01(15.6)：fail-closed 重算 source evidence fingerprint。返回 (fp_or_None, reasons)。
    - 重解析模型证据(validator._resolve_model_evidence)；异常 / _b / _r 一律失败；
    - 进一步 _strict_formal_model_checks（Feature Snapshot / Training Manifest / Ensemble 组件等）；
    - 全部通过才按原始规则重算 fingerprint；任何失败 → (None, reasons)，调用方必须 BLOCKED。"""
    try:
        from app.prediction.oos_evaluation import evaluation_service as _es
        from app.prediction.oos_evaluation import validator as _val
    except Exception as e:
        return (None, ["import_failed:%s" % type(e).__name__])
    if not db_event or not label or not evaluation_rec:
        return (None, ["source_evidence_inputs_missing"])
    try:
        _mi, _b, _r = _val._resolve_model_evidence(db_event, None, True)
    except Exception as e:
        return (None, ["resolve_model_evidence_exception:%s" % type(e).__name__])
    if _b:
        return (None, ["model_evidence_block"] + [str(x) for x in _b][:8])
    if _r:
        return (None, ["model_evidence_reject"] + [str(x) for x in _r][:8])
    try:
        _pcut_ok, _pred_cut = _val._strict_ts(db_event.get("prediction_cutoff"))
        _fb, _fr = _val._strict_formal_model_checks(db_event, _mi, _pred_cut, _pcut_ok)
    except Exception as e:
        return (None, ["formal_model_checks_exception:%s" % type(e).__name__])
    if _fb:
        return (None, ["model_evidence_block"] + [str(x) for x in _fb][:8])
    if _fr:
        return (None, ["model_evidence_reject"] + [str(x) for x in _fr][:8])
    _calc = evaluation_rec.get("calculation_version")
    try:
        fp = _es._evidence_fingerprint(str(db_event.get("prediction_event_id")), db_event, label, _mi, _calc)
        return (fp, [])
    except Exception as e:
        return (None, ["fingerprint_recompute_failed:%s" % type(e).__name__])


def _resolve_server_event(event_or_id):
    """P0-01：按 prediction_event_id 从服务端重读原始事件 + 对应 ELIGIBLE(非fixture) Evaluation + Label。
    - 身份字段以【数据库原始事件】为准（非调用方），None==None 不放过；
    - anchor 取可信 label.anchor_price；预测分布取 DB pred_distribution；
    - 返回 {ok, event(server), db_event, evaluation, label, evidence_fingerprint, block_reasons}。
    """
    try:
        from app.prediction import prediction_events as pe
        from app.prediction import phase1_store as ps
        from app.prediction.oos_evaluation import repository as oosrepo, schemas
    except Exception as e:  # noqa
        return {"ok": False, "block_reasons": ["import_failed:%s" % type(e).__name__]}
    eid = (event_or_id.get("prediction_event_id") if isinstance(event_or_id, dict) else str(event_or_id))
    eid = str(eid or "").strip()
    if not eid:
        return {"ok": False, "block_reasons": ["prediction_event_id_missing"]}
    try:
        db_event = pe.get_prediction_event(eid)
    except Exception:
        db_event = None
    if not db_event:
        return {"ok": False, "block_reasons": ["prediction_event_missing(%s)" % eid]}
    try:
        recs = oosrepo.list_evaluations(eligibility_status=schemas.ELIGIBLE, include_fixtures=False)
    except Exception:
        return {"ok": False, "block_reasons": ["evaluation_repository_read_failed"], "event": db_event}
    matches = []
    for r in recs:
        if str(r.get("prediction_event_id")) != eid:
            continue
        if r.get("is_test_fixture"):
            continue
        if not (r.get("evaluation_id") and r.get("label_id") and str(r.get("prediction_event_id")) == eid):
            continue
        if not str(r.get("evidence_fingerprint") or "").strip():
            continue
        ok_fields = True
        for f in ("symbol", "horizon", "model_name", "model_version", "feature_version",
                  "calibration_version", "model_artifact_id"):
            rv = r.get(f); ev = db_event.get(f)
            # P0-01：None==None 不得视为有效身份匹配
            if rv is None or ev is None or str(rv) != str(ev):
                ok_fields = False
                break
        if ok_fields:
            matches.append(r)
    if not matches:
        return {"ok": False, "block_reasons": ["no_server_verified_eligible_oos_evaluation_for_event"],
                "event": db_event}
    # P0-01：同一 prediction_event_id 的 ELIGIBLE(非fixture) 评估必须【唯一】。
    #   若无法依据可审计规则选出唯一版本（evaluation_id / label_id / evidence_fingerprint 任一不同）→ 必须 BLOCKED；
    #   不得仅因某条是 ELIGIBLE 就直接使用，也不得仅记录 evaluation_conflicts 后继续正式回测。
    _distinct = {(str(m.get("evaluation_id")), str(m.get("label_id")),
                  str(m.get("evidence_fingerprint"))) for m in matches}
    if len(_distinct) > 1:
        return {"ok": False,
                "block_reasons": ["ambiguous_multiple_eligible_evaluations(%d)" % len(_distinct),
                                  "evaluation_conflict_requires_manual_resolution"],
                "event": db_event, "evaluation_conflicts": len(_distinct) - 1}
    matched = matches[0]
    try:
        label = ps.get_multitarget_label(matched.get("label_id"))
    except Exception:
        label = None
    if not label:
        return {"ok": False, "block_reasons": ["label_missing(%s)" % matched.get("label_id")],
                "event": db_event, "evaluation": matched}
    try:
        dist = pe.get_event_distribution(db_event)
    except Exception:
        dist = None
    # P0-01：源证据指纹重算核对 —— 重读 event/label 并重新解析模型证据(与 evaluate 同源)，
    #   按原始指纹规则重算 source evidence fingerprint，与数据库原值比对；不一致/缺失 → BLOCKED。
    _recomputed, _recompute_reasons = _recompute_source_evidence_fp(db_event, label, matched)
    _stored_fp = str(matched.get("evidence_fingerprint") or "")
    if not _recomputed or _recomputed != _stored_fp:
        return {"ok": False,
                "block_reasons": ["source_evidence_fingerprint_recompute_mismatch"] + list(_recompute_reasons),
                "event": db_event, "evaluation": matched}
    server_event = dict(db_event)
    server_event["pred_distribution"] = dist
    server_event["anchor_close"] = _num(label.get("anchor_price"))
    server_event["evaluation_id"] = matched.get("evaluation_id")
    server_event["label_id"] = matched.get("label_id")
    server_event["evidence_fingerprint"] = matched.get("evidence_fingerprint")
    res = {"ok": True, "event": server_event, "db_event": db_event, "evaluation": matched, "label": label,
           "evidence_fingerprint": matched.get("evidence_fingerprint"), "block_reasons": [],
           "evaluation_unique": True, "evaluation_candidates": len(matches)}
    return res



_REQUIRED_EVIDENCE_FIELDS = ("evaluation_id", "label_id", "model_artifact_id", "pred_distribution",
                              "anchor_close", "label_snapshot_id", "label_content_hash",
                              "ohlc_snapshot_id", "ohlc_content_hash", "provider",
                              "data_vintage_id", "adjustment_version")


def _required_evidence_missing(ev):
    """P0-04：正式回测事件必须具备的、经服务端读取/校验的证据字段；返回缺失项列表。"""
    miss = []
    for k in _REQUIRED_EVIDENCE_FIELDS:
        v = ev.get(k)
        if v is None:
            miss.append(k)
        elif isinstance(v, str) and not v.strip():
            miss.append(k)
        elif isinstance(v, (list, dict)) and len(v) == 0:
            miss.append(k)
    return miss


def _run_backtest(events, bars_provider, cost_cfg, params, min_samples, data_status, allow_ok, excluded,
                  require_full_evidence=False, source_verified=False):
    params = dict(params or {})
    init_cap = float(params.get("initial_capital", params.get("capital", 100000.0)))
    pos_frac = float(params.get("position_fraction", 1.0))
    budget = init_cap * pos_frac
    sim_params = dict(params); sim_params["capital"] = budget
    trades = []
    bars_hashes = {}
    for ev in events:
        bars = bars_provider(ev) if callable(bars_provider) else (bars_provider or {}).get(ev.get("prediction_event_id"))
        bars = bars or []
        trades.append(simulate_trade(ev, bars, cost_cfg=cost_cfg, params=sim_params))
        bars_hashes[str(ev.get("prediction_event_id"))] = _bars_hash(bars)
    metrics = compute_metrics(trades, min_samples=min_samples)
    account = simulate_account(trades, initial_capital=init_cap, position_fraction=pos_frac)
    valid = metrics["valid_pnl_count"]
    # P0-04：完整证据指纹
    fp = _evidence_fp(events, data_status, params=params, cost_cfg=cost_cfg, bars_hashes=bars_hashes)
    # P0-07：统一正式回测状态门禁。正式 OK 需：真实 ELIGIBLE(由入口 _server_verify 保证) +
    #   达到最低有效样本 + 账户对账(reconciled=True) + 证据指纹完整有效。
    #   任一不满足 → 不得为 OK/VALIDATED；净值仅按日线 OHLC 盯市 → 标注 ESTIMATE。
    formal_block = []
    if not allow_ok:
        formal_block.append("not_allow_ok")
    if data_status != "REAL":
        formal_block.append("data_not_real")
    if valid < min_samples:
        formal_block.append("insufficient_valid_samples")
    if account.get("reconciled") is not True:
        formal_block.append("account_not_reconciled")
    if not fp or len(str(fp)) != 32:
        formal_block.append("evidence_fingerprint_invalid")
    # P0-04 boundary：正式路径必须具备完整必需证据字段，缺失则不得 backtest_input_fingerprint_valid=true
    evidence_completeness = []
    if require_full_evidence:
        for ev in events:
            miss = _required_evidence_missing(ev)
            if miss:
                evidence_completeness.append({"prediction_event_id": ev.get("prediction_event_id"),
                                              "missing": miss})
        if evidence_completeness:
            formal_block.append("evidence_required_fields_missing")
    formal_ok = (len(formal_block) == 0)
    # P0-07：统一状态语义 —— BLOCKED / INSUFFICIENT / FIXTURE_ONLY / ESTIMATE / VALIDATED。
    #   不再并用 status=OK 与 formal_status=VALIDATED_ESTIMATE（含义不清）。证据门禁通过但净值仅按日线 OHLC
    #   盯市估算 → status=ESTIMATE（不得冒充 VALIDATED）；净值估算独立标注 EQUITY_ESTIMATE；
    #   P0-07：VALIDATED 绝不可由调用方控制。净值是否为"真实账户证据"只能来自服务端验证的真实成交/
    #   资金流水/现金余额/持仓余额/净值证据（account.equity_evidence_verified_real，由服务端证据决定）；
    #   正式路径仅日线 OHLC 盯市 → 恒为 EQUITY_ESTIMATE；即使调用方传入 equity_evidence_real=True 也不得变 VALIDATED。
    equity_real = bool(account.get("equity_evidence_verified_real") is True)
    if not allow_ok:
        status = "FIXTURE_ONLY"
    elif valid == 0:
        status = "BLOCKED"
    elif not formal_ok:
        status = "INSUFFICIENT"
    elif equity_real:
        status = "VALIDATED"
    else:
        status = "ESTIMATE"
    return {"status": status, "formal_ok": formal_ok, "data_status": data_status,
            "equity_evidence_type": ("EQUITY_REAL" if equity_real else "EQUITY_ESTIMATE"),
            "equity_is_estimate": (not equity_real),
            "formal_block_reasons": formal_block,
            "reconciled": account.get("reconciled"),
            "sample_count": metrics["entered_count"], "filled": metrics["filled_count"],
            "unfilled": metrics["unfilled_count"], "valid_pnl": valid,
            "excluded_non_eligible": excluded,
            "sample_ids": [t.get("prediction_event_id") for t in trades],
            "evidence_fingerprint": fp,
            # P0-04(15.6)：明确语义 —— 仅表示【运行指纹完整性】，不表示源证据真实/OOS样本有效/策略盈利。
            "backtest_input_fingerprint_valid": (bool(fp and len(str(fp)) == 32) and not evidence_completeness),
            # 兼容别名（同值）：历史字段名，语义同上，不得用于判定源证据真实性。
            "evidence_fingerprint_valid": (bool(fp and len(str(fp)) == 32) and not evidence_completeness),
            # P0-04：拆分为两个【独立】指标，二者不可混淆：
            #   (B) backtest_input_fingerprint —— 本次回测真正使用的输入(事件/分布/anchor/eval/label/模型产物/
            #       training manifest/标签&OHLC快照与内容哈希/provider/vintage/adjust/策略&TP·SL/成本/计算版本)
            #       的稳定指纹；修改任一输入 → 必变；同一输入 → 稳定。
            #   (A) source_evidence_verified —— 原始证据是否经【服务端重算并与存储指纹比对】通过。
            #       运行指纹可生成 ≠ 源证据已核实；且不得仅凭哈希长度判有效。
            #       当前 Evaluation/ModelArtifact/TrainingManifest/FeatureSnapshot 的指纹【重算】尚未实现(P0-01 遗留)，
            #       故诚实置 False（绝不伪造为 True）。
            "backtest_input_fingerprint": fp,
            "evidence_fingerprint_length_valid": bool(fp and len(str(fp)) == 32),
            # A=source_evidence_verified：仅当事件经服务端【重读+指纹重算比对+OHLC再核验】(source_verified)
            #   且必需证据字段齐全时才为 True；isolated/fixture 路径恒 False（不得据哈希长度判有效）。
            "source_evidence_verified": bool(source_verified and (fp is not None) and not evidence_completeness),
            "evidence_completeness": evidence_completeness,
            "calculation_version": CALC_VERSION,
            "metrics": metrics, "account": account, "trades": trades, "assumptions": ASSUMPTIONS}


def run_decision_backtest(events, bars_provider=None, cost_cfg=None, params=None, min_samples=20):
    """**生产入口（P0-01/P0-02）**：只接收 prediction_event_id（或仅含 id 的对象）。服务端按 id 重读原始事件
    + ELIGIBLE 非fixture Evaluation + Label；anchor 取可信 label.anchor_price，行情取自 P0-02 已验证不可变
    OHLC 快照。**绝不采用调用方传入的 pred_distribution / anchor_close / model_artifact_id / bars_provider。**"""
    from . import ohlc_repository as _ohlc
    events = list(events or [])
    params = dict(params or {})
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "formal_ok": False,
                "sample_count": 0, "data_status": "REAL", "calculation_version": CALC_VERSION,
                "assumptions": ASSUMPTIONS}
    server_events, bars_by_id, used, excluded_reasons = [], {}, [], []
    for item in events:
        eid_in = (item.get("prediction_event_id") if isinstance(item, dict) else str(item))
        res = _resolve_server_event(item)
        if not res.get("ok"):
            excluded_reasons.append({"event_id": eid_in, "reasons": res.get("block_reasons")})
            continue
        se = res["event"]; label = res["label"]
        anchor = _date10(label.get("anchor_date"))
        ores = _ohlc.load_verified_ohlc_for_label(label, se, date_from=anchor)
        bars = [b for b in (ores.get("bars") or []) if (not anchor or b["date"] > anchor)]
        if not ores.get("ok") or not bars:
            excluded_reasons.append({"event_id": se.get("prediction_event_id"),
                                     "reasons": (ores.get("block_reasons") or ["no_verified_ohlc_bars"])})
            continue
        eid = se["prediction_event_id"]
        bars_by_id[eid] = bars
        _oev = ores.get("evidence") or {}
        # P0-04 boundary：把服务端读取/校验的必需证据字段绑定到事件，供完整性 fail-closed 校验
        se["label_snapshot_id"] = label.get("snapshot_id")
        se["label_content_hash"] = label.get("content_hash")
        se["ohlc_snapshot_id"] = _oev.get("snapshot_id")
        se["ohlc_content_hash"] = _oev.get("content_hash")
        se["provider"] = _oev.get("provider")
        se["data_vintage_id"] = _oev.get("data_vintage_id")
        se["adjustment_version"] = _oev.get("adjustment_version")
        se["training_manifest_fingerprint"] = (res.get("evaluation") or {}).get("training_dataset_fingerprint")
        server_events.append(se)
        used.append({"prediction_event_id": eid, "evaluation_id": se.get("evaluation_id"),
                     "label_id": se.get("label_id"), "evidence_fingerprint": se.get("evidence_fingerprint"),
                     "ohlc_evidence": ores.get("evidence")})
    excluded = len(events) - len(server_events)
    if not server_events:
        return {"status": "BLOCKED", "reason": "no_server_verified_eligible_oos_samples", "formal_ok": False,
                "sample_count": 0, "excluded_non_eligible": excluded, "excluded_reasons": excluded_reasons,
                "data_status": "REAL", "calculation_version": CALC_VERSION, "assumptions": ASSUMPTIONS}
    bp = lambda ev: bars_by_id.get(ev.get("prediction_event_id"), [])
    out = _run_backtest(server_events, bp, cost_cfg, params, min_samples,
                        data_status="REAL", allow_ok=True, excluded=excluded, require_full_evidence=True,
                        source_verified=True)
    out["used_evidence"] = used
    out["excluded_reasons"] = excluded_reasons
    return out


def run_decision_backtest_isolated_for_tests(events, bars_provider, cost_cfg=None, params=None,
                                             min_samples=20, eligible_checker=None):
    """**仅测试隔离入口**：允许注入 eligible_checker（生产代码不得调用）。生产入口无此能力。"""
    events = list(events or [])
    params = dict(params or {})
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "formal_ok": False,
                "sample_count": 0, "data_status": "REAL", "calculation_version": CALC_VERSION,
                "assumptions": ASSUMPTIONS}
    checker = eligible_checker or (lambda e: True)
    verified = []
    for e in events:
        try:
            if checker(e):
                verified.append(e)
        except Exception:
            pass
    excluded = len(events) - len(verified)
    if not verified:
        return {"status": "BLOCKED", "reason": "no_server_verified_eligible_oos_samples", "formal_ok": False,
                "sample_count": 0, "excluded_non_eligible": excluded, "data_status": "REAL",
                "calculation_version": CALC_VERSION, "assumptions": ASSUMPTIONS}
    return _run_backtest(verified, bars_provider, cost_cfg, params, min_samples,
                         data_status="REAL", allow_ok=True, excluded=excluded)


def run_decision_backtest_fixture(events, bars_provider, cost_cfg=None, params=None, min_samples=20):
    """**仅测试/研究隔离入口**：fixture 数据永不返回正式 OK（status=FIXTURE_ONLY, formal_ok=False）。"""
    events = list(events or [])
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "formal_ok": False,
                "sample_count": 0, "data_status": "SYNTHETIC_FIXTURE", "calculation_version": CALC_VERSION,
                "assumptions": ASSUMPTIONS}
    return _run_backtest(events, bars_provider, cost_cfg, dict(params or {}), min_samples,
                         data_status="SYNTHETIC_FIXTURE", allow_ok=False, excluded=0)
