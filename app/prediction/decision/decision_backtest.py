"""增量15 · 第二阶段：决策级历史回测（Decision Strategy Evaluation / Decision Backtest）。

闭环：历史预测事件 → 候选买入价 → 日线成交近似 → 持有期路径 → 卖出模拟 → 双边成本 → 净利润 → 策略指标。

诚实边界（不可伪造）：
- 日线 OHLC 仅能**近似**判断"某价位是否被触及"，无法证明排队撮合成交；无分钟线/逐笔数据时"成交概率"为近似。
- 严格只使用预测时点**之后**的日线（bars[0] 为 T+1）；不读未来模型/交易规则/证券状态。
- 复用 formulas.order_net_pnl 做 A 股成本（佣金/最低佣金/印花税/过户费/买卖滑点）。
- 真实样本=0 → BLOCKED；不据此生成正式买入推荐。
- 区分预测准确度（OOS evaluation）与交易策略收益（本模块），不混为同一评分。
"""
from __future__ import annotations

import bisect
import math
import statistics

from . import formulas as F

_TICK = 0.01
_QT = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))

ASSUMPTIONS = [
    "daily_ohlc_fill_approximation：日线仅用 high/low 近似判断挂单价是否被触及，非排队撮合证明。",
    "entry_fill_probability_estimated_from_low_distribution：成交概率由预测 Low 分布分位线性插值近似。",
    "conservative_same_bar_rule：同一日内止盈与止损都被触及时，保守假定先触发止损。",
    "t_plus_1：买入当日不可卖，卖出最早在买入次一交易日。",
    "cost_from_order_net_pnl：净利润/收益率已扣双边佣金、印花税、过户费、滑点（含最低佣金）。",
    "no_future_leakage：仅使用预测时点之后的真实路径。",
]


def _align(p, tick=_TICK):
    try:
        return F.align_tick(float(p), tick)
    except Exception:
        return round(float(p), 2)


def _horizon_days(horizon):
    s = str(horizon or "").upper().replace(" ", "")
    if s.startswith("T+"):
        try:
            return max(1, int(s[2:]))
        except Exception:
            return 1
    return 1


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


def estimated_low_fill_probability(price, low_dist):
    """由 Low 分布分位估计 P(最低价 <= price)（线性插值近似，非真实成交概率）。"""
    pts = _quantile_points(low_dist)
    if not pts:
        return None
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    price = float(price)
    if len(xs) == 1:
        return round(0.5, 3)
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


def simulate_entry_candidates(current_close, low_dist, bars, entry_window, discounts):
    """对每个候选买入折扣价，判断日线是否触及（成交近似），返回候选清单。"""
    out = []
    for d in discounts:
        cand = _align(current_close * (1 - float(d)))
        est = estimated_low_fill_probability(cand, low_dist)
        fill_idx = None
        fill_price = None
        for i, b in enumerate(bars[:max(0, int(entry_window))]):
            lo = _num(b.get("low"))
            if lo is not None and lo <= cand:
                o = _num(b.get("open"))
                # 限价买：若开盘已低于限价则按开盘成交（更有利），否则按限价成交
                fill_price = round(min(o, cand), 4) if (o is not None and o <= cand) else cand
                fill_idx = i
                break
        out.append({"discount": float(d), "candidate_price": cand,
                    "touched": fill_idx is not None, "fill_bar_index": fill_idx,
                    "fill_price": fill_price, "estimated_fill_probability": est})
    return out


def _simulate_exit(entry_price, holding_bars, tp1, tp2, stop):
    """卖出模拟（保守）。返回 (exit_price, exit_reason, exit_bar_index)。"""
    for i, b in enumerate(holding_bars):
        o = _num(b.get("open"))
        hi = _num(b.get("high"))
        lo = _num(b.get("low"))
        if hi is None or lo is None:
            continue
        stop_hit = stop is not None and lo <= stop
        tp_hit = tp1 is not None and hi >= tp1
        if stop_hit and tp_hit:
            # 保守：同日双方都触及 -> 先止损
            if o is not None and o <= stop:
                return round(o, 4), "stop_gap", i
            return round(stop, 4), "stop_loss_first_conservative", i
        if stop_hit:
            if o is not None and o <= stop:
                return round(o, 4), "stop_gap", i
            return round(stop, 4), "stop_loss", i
        if tp_hit:
            if o is not None and o >= tp1:
                return round(o, 4), "take_profit_gap", i
            return round(tp1, 4), "take_profit_1", i
    if holding_bars:
        c = _num(holding_bars[-1].get("close"))
        if c is not None:
            return round(c, 4), "time_exit", len(holding_bars) - 1
    return None, "no_exit_data", None


def simulate_trade(pred_event, bars, cost_cfg=None, params=None):
    """回放单条预测 -> 决策 -> 成交 -> 退出 -> 净收益。bars: 预测时点之后的日线（bars[0]=T+1）。"""
    params = params or {}
    cfg = cost_cfg or F.TradingCostConfig()
    dist = pred_event.get("pred_distribution") or {}
    close_dist = dist.get("close") or {}
    high_dist = dist.get("high") or {}
    low_dist = dist.get("low") or {}
    current_close = _num(pred_event.get("anchor_close"))
    if current_close is None:
        current_close = _num(pred_event.get("current_close")) or _num((close_dist or {}).get("p50"))
    base = {"prediction_event_id": pred_event.get("prediction_event_id"),
            "symbol": pred_event.get("symbol"), "horizon": pred_event.get("horizon"),
            "filled": False, "net_pnl": None, "net_return": None}
    if current_close is None or not bars:
        base["reason"] = "missing_anchor_or_bars"
        return base
    hd = _horizon_days(pred_event.get("horizon"))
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
    base["entry_candidate_price"] = cand
    base["estimated_fill_probability"] = estimated_low_fill_probability(cand, low_dist)
    if fill_idx is None:
        base["reason"] = "unfilled"
        return base

    shares = F.round_lot(int(capital // max(fill_price, 1e-9)), lot)
    if shares <= 0:
        base["filled"] = True
        base["reason"] = "insufficient_capital_for_one_lot"
        return base

    # 止盈/止损参考价：优先用 High/Low 分布分位，退化到参数默认
    tp1 = _num((high_dist or {}).get("p50")) or _align(fill_price * (1 + float(params.get("tp1", 0.05))))
    tp2 = _num((high_dist or {}).get("p90")) or _align(fill_price * (1 + float(params.get("tp2", 0.10))))
    stop = _num((low_dist or {}).get("p10")) or _align(fill_price * (1 - float(params.get("stop", 0.05))))

    # T+1：买入当日不可卖出，卖出扫描从买入次一交易日开始，直至锚点+hd
    exit_window = bars[fill_idx + 1: fill_idx + hd + 1]
    path_window = bars[fill_idx: fill_idx + hd + 1]
    exit_price, exit_reason, exit_idx = _simulate_exit(fill_price, exit_window, tp1, tp2, stop)

    base.update({"filled": True, "fill_price": round(fill_price, 4), "fill_bar_index": fill_idx,
                 "shares": shares, "take_profit_1": round(tp1, 4) if tp1 else None,
                 "take_profit_2": round(tp2, 4) if tp2 else None,
                 "stop_loss_price": round(stop, 4) if stop else None,
                 "exit_price": exit_price, "exit_reason": exit_reason,
                 "holding_days_actual": (exit_idx + 2) if exit_idx is not None else None})

    # 成本 + 净收益（复用 formulas，不重造）
    if exit_price is not None:
        pnl = F.order_net_pnl(shares, fill_price, exit_price, cfg)
        if pnl.get("valid"):
            base["gross_pnl"] = pnl["gross_pnl"]
            base["net_pnl"] = pnl["net_pnl"]
            base["net_return"] = pnl["net_return"]
            base["cost_rate"] = pnl["cost_rate"]
            base["cost_config_version"] = pnl.get("cost_config_version")

    # 持有期路径 MAE/MFE（相对入场价，仅用真实路径，含买入当日）
    lows = [_num(b.get("low")) for b in path_window if _num(b.get("low")) is not None]
    highs = [_num(b.get("high")) for b in path_window if _num(b.get("high")) is not None]
    if lows and highs:
        base["mae"] = round(-(min(lows) / fill_price - 1.0), 6)
        base["mfe"] = round((max(highs) / fill_price - 1.0), 6)
    return base


def _pcts(vals, pcts):
    xs = sorted(float(v) for v in vals if v is not None)
    if not xs:
        return {("p%d" % int(p * 100)): None for p in pcts}

    def _q(p):
        if len(xs) == 1:
            return xs[0]
        pos = p * (len(xs) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
    return {("p%d" % int(p * 100)): round(_q(p), 6) for p in pcts}


def _max_drawdown(net_pnls):
    eq = 0.0
    peak = 0.0
    mdd = 0.0
    for p in net_pnls:
        eq += float(p)
        peak = max(peak, eq)
        mdd = max(mdd, peak - eq)
    return round(mdd, 4)


def _max_consecutive_losses(net_pnls):
    streak = best = 0
    for p in net_pnls:
        if p is not None and p <= 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def compute_metrics(trades, min_samples=20):
    total = len(trades)
    filled = [t for t in trades if t.get("filled") and t.get("net_pnl") is not None]
    nfill = len(filled)
    net_pnls = [t["net_pnl"] for t in filled]
    net_rets = [t["net_return"] for t in filled if t.get("net_return") is not None]
    wins = [p for p in net_pnls if p > 0]
    losses = [p for p in net_pnls if p <= 0]
    gross_loss = abs(sum(losses))
    m = {
        "total_trades": total,
        "filled": nfill,
        "unfilled": total - nfill,
        "fill_rate": round(nfill / total, 4) if total else None,
        "win_rate": round(len(wins) / nfill, 4) if nfill else None,
        "avg_win": round(statistics.mean(wins), 4) if wins else None,
        "avg_loss": round(statistics.mean(losses), 4) if losses else None,
        "avg_net_return": round(statistics.mean(net_rets), 6) if net_rets else None,
        "median_net_return": round(statistics.median(net_rets), 6) if net_rets else None,
        "expectancy_net_return": round(statistics.mean(net_rets), 6) if net_rets else None,
        "profit_factor": (round(sum(wins) / gross_loss, 4) if gross_loss > 0 else None),
        "max_drawdown": _max_drawdown(net_pnls) if net_pnls else None,
        "max_single_loss": round(min(net_pnls), 4) if net_pnls else None,
        "max_consecutive_losses": _max_consecutive_losses(net_pnls) if net_pnls else None,
        "mae_pctl": _pcts([t.get("mae") for t in filled], (0.50, 0.75, 0.90, 0.95)),
        "mfe_pctl": _pcts([t.get("mfe") for t in filled], (0.50, 0.75, 0.90, 0.95)),
        "min_samples": int(min_samples),
    }
    # 分周期
    per_h = {}
    for t in filled:
        h = str(t.get("horizon") or "UNKNOWN")
        per_h.setdefault(h, []).append(t)
    m["per_horizon"] = {
        h: {"count": len(ts),
            "win_rate": round(len([x for x in ts if x["net_pnl"] > 0]) / len(ts), 4),
            "avg_net_return": round(statistics.mean([x["net_return"] for x in ts
                                                     if x.get("net_return") is not None]), 6)
            if any(x.get("net_return") is not None for x in ts) else None}
        for h, ts in per_h.items()
    }
    return m


def run_decision_backtest(events, bars_provider, cost_cfg=None, params=None, min_samples=20):
    """聚合多条预测事件做决策级回测。

    events: list[dict] 预测事件（含 pred_distribution/anchor_close/horizon）。
    bars_provider: callable(event)->list[bars]  或 dict{event_id: bars}。
    真实样本=0 → BLOCKED。区分 fixture/real 由 params['data_status'] 标注。
    """
    events = list(events or [])
    params = dict(params or {})
    data_status = params.get("data_status", "UNKNOWN")
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "sample_count": 0,
                "data_status": data_status, "assumptions": ASSUMPTIONS}
    trades = []
    for ev in events:
        if callable(bars_provider):
            bars = bars_provider(ev)
        else:
            bars = (bars_provider or {}).get(ev.get("prediction_event_id"))
        trades.append(simulate_trade(ev, bars or [], cost_cfg=cost_cfg, params=params))
    metrics = compute_metrics(trades, min_samples=min_samples)
    if metrics["filled"] == 0:
        status = "BLOCKED"
    elif metrics["filled"] < min_samples:
        status = "INSUFFICIENT"
    else:
        status = "OK"
    return {"status": status, "sample_count": metrics["total_trades"],
            "filled": metrics["filled"], "unfilled": metrics["unfilled"],
            "data_status": data_status, "metrics": metrics, "trades": trades,
            "assumptions": ASSUMPTIONS}
