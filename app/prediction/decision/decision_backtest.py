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
    shares = F.round_lot(int(capital // max(fill_price, 1e-9)), lot)
    if shares <= 0:
        base.update({"filled": True, "reason": "insufficient_capital_for_one_lot"})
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
    """真实资金账户模拟（P0-02）：实际现金流 + 每日盯市 + 已实现/账户最大回撤 + 对账。

    - 单笔预算 budget = initial_capital * position_fraction；若 trade 带 invested_cash 用实际值，否则回退 budget。
    - 并发持仓受可用现金约束（同一笔资金不得同时买入多只）。
    - 每日按收盘价整仓盯市计算净值（ESTIMATE）；最大回撤用每日净值。
    """
    init_cap = float(initial_capital)
    budget = init_cap * float(position_fraction)
    valid = [t for t in trades if t.get("net_pnl") is not None and t.get("entry_date") and t.get("exit_date")]
    out = {"initial_capital": round(init_cap, 2), "position_fraction": float(position_fraction),
           "cash_accounting": "actual_cash_flow", "equity_evidence_type": "ESTIMATE_daily_mark_to_market"}
    if not valid:
        out.update({"final_equity": round(init_cap, 2), "net_profit": 0.0, "net_return": 0.0,
                    "max_drawdown_pct": None, "max_drawdown_abs": None,
                    "realized_max_drawdown_abs": None, "unrealized_max_drawdown_abs": None,
                    "trades_taken": 0, "trades_skipped_insufficient_cash": 0,
                    "max_concurrent_positions": 0, "reconciled": True, "note": "no_valid_dated_trades"})
        return out

    all_dates = set()
    for t in valid:
        all_dates.add(str(t["entry_date"])); all_dates.add(str(t["exit_date"]))
        for mk in (t.get("daily_marks") or []):
            if mk.get("date"):
                all_dates.add(str(mk["date"]))
    all_dates = sorted(all_dates)
    entries, exits = {}, {}
    for t in valid:
        entries.setdefault(str(t["entry_date"]), []).append(t)
        exits.setdefault(str(t["exit_date"]), []).append(t)

    cash = init_cap
    openpos = {}   # id(t) -> {"shares","invested","marks":{date:close},"last_close"}
    taken, skipped, max_conc = 0, 0, 0
    taken_ids = []
    realized_curve = []
    daily_equity = []
    peak_acct = init_cap; mdd_acct_abs = mdd_acct_pct = 0.0
    peak_unreal = init_cap; mdd_unreal_abs = 0.0

    for d in all_dates:
        # 先退出释放资金
        for t in exits.get(d, []):
            tid = id(t)
            if tid in openpos:
                pos = openpos.pop(tid)
                cash += pos["invested"] + float(t["net_pnl"])
        # 再入场（受可用现金约束）
        for t in entries.get(d, []):
            inv = float(t.get("invested_cash") if t.get("invested_cash") is not None else budget)
            if inv > 0 and cash >= inv - 1e-9:
                cash -= inv
                marks = {str(mk["date"]): _num(mk.get("close")) for mk in (t.get("daily_marks") or [])}
                openpos[id(t)] = {"shares": int(t.get("shares") or 0), "invested": inv,
                                  "marks": marks, "last_close": None}
                taken += 1; taken_ids.append(id(t)); max_conc = max(max_conc, len(openpos))
            else:
                skipped += 1
        # 每日盯市
        mv = 0.0
        for pos in openpos.values():
            c = pos["marks"].get(d)
            if c is None:
                c = pos["last_close"]
            if c is not None:
                pos["last_close"] = c
                mv += pos["shares"] * float(c)
            else:
                mv += pos["invested"]
        equity = cash + mv
        daily_equity.append((d, equity))
        # 账户净值最大回撤
        peak_acct = max(peak_acct, equity)
        dd = peak_acct - equity
        mdd_acct_abs = max(mdd_acct_abs, dd)
        if peak_acct > 0:
            mdd_acct_pct = max(mdd_acct_pct, dd / peak_acct)
        # 未实现回撤（有持仓时）
        if openpos:
            peak_unreal = max(peak_unreal, equity)
            mdd_unreal_abs = max(mdd_unreal_abs, peak_unreal - equity)
        # 已实现净值曲线（现金 + 持仓按成本）
        realized_curve.append(cash + sum(p["invested"] for p in openpos.values()))

    final_equity = daily_equity[-1][1] if daily_equity else init_cap
    realized_mdd = 0.0
    rpeak = init_cap
    for eqr in realized_curve:
        rpeak = max(rpeak, eqr); realized_mdd = max(realized_mdd, rpeak - eqr)
    taken_pnl = sum(float(t["net_pnl"]) for t in valid if id(t) in taken_ids)
    expected_final = init_cap + taken_pnl
    reconciled = abs(final_equity - expected_final) < 1e-4

    out.update({"final_equity": round(final_equity, 2),
                "net_profit": round(final_equity - init_cap, 2),
                "net_return": round((final_equity - init_cap) / init_cap, 6) if init_cap else None,
                "max_drawdown_pct": round(mdd_acct_pct, 6), "max_drawdown_abs": round(mdd_acct_abs, 2),
                "realized_max_drawdown_abs": round(realized_mdd, 2),
                "unrealized_max_drawdown_abs": round(mdd_unreal_abs, 2),
                "trades_taken": taken, "trades_skipped_insufficient_cash": skipped,
                "max_concurrent_positions": max_conc,
                "reconciled": reconciled, "expected_final_equity": round(expected_final, 2),
                "note": "仓位按 初始资金*position_fraction 固定预算(现金不足则跳过)；净值按收盘整仓盯市近似(ESTIMATE)"})
    return out


def _evidence_fp(events, data_status):
    try:
        ids = sorted(str(e.get("prediction_event_id")) for e in events)
        blob = json.dumps({"ids": ids, "data_status": data_status, "calc": CALC_VERSION}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]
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


def _run_backtest(events, bars_provider, cost_cfg, params, min_samples, data_status, allow_ok, excluded):
    params = dict(params or {})
    init_cap = float(params.get("initial_capital", params.get("capital", 100000.0)))
    pos_frac = float(params.get("position_fraction", 1.0))
    budget = init_cap * pos_frac
    sim_params = dict(params); sim_params["capital"] = budget
    trades = []
    for ev in events:
        bars = bars_provider(ev) if callable(bars_provider) else (bars_provider or {}).get(ev.get("prediction_event_id"))
        trades.append(simulate_trade(ev, bars or [], cost_cfg=cost_cfg, params=sim_params))
    metrics = compute_metrics(trades, min_samples=min_samples)
    account = simulate_account(trades, initial_capital=init_cap, position_fraction=pos_frac)
    valid = metrics["valid_pnl_count"]
    formal_ok = bool(allow_ok and data_status == "REAL" and valid >= min_samples)
    if not allow_ok:
        status = "FIXTURE_ONLY"
    elif valid == 0:
        status = "BLOCKED"
    elif formal_ok:
        status = "OK"
    else:
        status = "INSUFFICIENT"
    return {"status": status, "formal_ok": formal_ok, "data_status": data_status,
            "sample_count": metrics["entered_count"], "filled": metrics["filled_count"],
            "unfilled": metrics["unfilled_count"], "valid_pnl": valid,
            "excluded_non_eligible": excluded,
            "sample_ids": [t.get("prediction_event_id") for t in trades],
            "evidence_fingerprint": _evidence_fp(events, data_status),
            "calculation_version": CALC_VERSION,
            "metrics": metrics, "account": account, "trades": trades, "assumptions": ASSUMPTIONS}


def run_decision_backtest(events, bars_provider, cost_cfg=None, params=None, min_samples=20):
    """**生产入口**：不接收任何调用方资格检查函数；仅服务端反查 OOS ELIGIBLE(非fixture) 且逐字段匹配才放行。"""
    events = list(events or [])
    params = dict(params or {})
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "formal_ok": False,
                "sample_count": 0, "data_status": "REAL", "calculation_version": CALC_VERSION,
                "assumptions": ASSUMPTIONS}
    verified = [e for e in events if _server_verify_eligible_integrity(e)]
    excluded = len(events) - len(verified)
    if not verified:
        return {"status": "BLOCKED", "reason": "no_server_verified_eligible_oos_samples", "formal_ok": False,
                "sample_count": 0, "excluded_non_eligible": excluded, "data_status": "REAL",
                "calculation_version": CALC_VERSION, "assumptions": ASSUMPTIONS}
    return _run_backtest(verified, bars_provider, cost_cfg, params, min_samples,
                         data_status="REAL", allow_ok=True, excluded=excluded)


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
