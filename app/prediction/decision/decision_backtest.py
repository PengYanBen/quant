"""增量15.1 · 第二阶段决策级历史回测（Decision Strategy Evaluation / Decision Backtest）加固版。

闭环：历史预测事件 → 候选买入价 → 日线成交近似 → 持有期路径 → **TP1/TP2/止损/时间分批卖出** →
复用 formulas 双边成本 → 净利润 → 策略指标 → 真实账户资金曲线/回撤。

本轮（15.1）修复：
- P0-01 真实数据门禁：正式回测只接受**服务端 OOS ELIGIBLE（非 fixture）**样本；调用方传入 data_status
  不再被信任；fixture 走独立入口 run_decision_backtest_fixture，永不返回正式 OK；保存样本ID/证据指纹/计算版本。
- P0-02 TP1/TP2 分批卖出：TP1 部分止盈、TP2 剩余止盈、Stop 剩余止损、Time Exit 剩余退出；整手、逐批成本、综合净利。
- P0-03 触及概率 vs 成交概率分离：predicted_touch_probability（Low 分布近似）/ estimated_fill_probability /
  actual_fill_rate（无真实成交证据→null）/ historical_touch_rate / fill_evidence_type。
- P0-04 MAE/MFE 不污染买入前价格：仅用买入日之后(post-entry)路径，标记 calculation_method/evidence_type。
- P0-05 两种持有模式：anchor_fixed（锚定日 T+N）/ after_fill（成交后持有 N 日）；分别统计
  entered/filled/exited/valid_pnl/unfilled/incomplete。
- P0-06 真实账户资金曲线：初始资金/占用/并发/已实现/净值最大回撤百分比。

诚实边界：日线 OHLC 仅近似判断"价位是否被触及"，不证明排队成交；无分钟/逐笔时成交概率为估计；真实样本=0→BLOCKED。
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import statistics

from . import formulas as F

_TICK = 0.01
CALC_VERSION = "decision_backtest_v2"
_QT = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))

ASSUMPTIONS = [
    "daily_ohlc_fill_approximation：日线仅用 high/low 近似判断挂单价是否被触及，非排队撮合证明。",
    "touch_vs_fill_separated：predicted_touch_probability 由 Low 分布插值（价格触及近似）；无真实成交证据时 actual_fill_rate=null。",
    "conservative_same_bar_rule：同一日内止盈与止损都被触及时，保守假定先触发止损。",
    "t_plus_1：买入当日不可卖，卖出扫描从买入次一交易日起。",
    "mae_mfe_post_entry_only：MAE/MFE 仅用买入日之后的路径，买入当天不确定区间不计入。",
    "cost_from_formulas：净利润/收益率由 formulas.order_buy_cost/order_sell_proceeds 逐批计算，含双边成本。",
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


# 向后兼容别名（历史测试/调用方）
estimated_low_fill_probability = predicted_touch_probability


def simulate_entry_candidates(current_close, low_dist, bars, entry_window, discounts):
    """对每个候选买入折扣价，判断日线是否触及（成交近似）。P0-03：区分触及与成交字段。"""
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
                    "estimated_fill_probability": ptp,      # 近似估计，非真实成交率
                    "historical_touch_rate": None,
                    "actual_fill_rate": None,               # 无真实成交证据 -> null
                    "fill_evidence_type": "daily_ohlc_touch_only"})
    return out


def _exit_batches(entry_price, window, tp1, tp2, stop, total_shares, cfg, tp1_fraction, lot):
    """分批卖出：保守规则。返回 (batches, remaining)。batches=[{shares,price,reason,bar_index}]。"""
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
            # 保守：同日多触及 -> 剩余仓位先止损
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
        total_sell_net += s["net_proceeds"]
        total_sell_fees += s["fees"]
        gross += (float(b["price"]) - float(entry_price)) * int(b["shares"])
    base = buy["total_cost"]
    net = total_sell_net - base
    return {"gross_pnl": round(gross, 4), "net_pnl": round(net, 4),
            "net_return": round(net / base, 6) if base else None,
            "cost_rate": round((buy["fees"] + total_sell_fees) / base, 6) if base else None,
            "cost_config_version": cfg.version, "buy_fees": buy["fees"], "sell_fees": round(total_sell_fees, 4)}


def simulate_trade(pred_event, bars, cost_cfg=None, params=None):
    """回放单条预测 -> 决策 -> 分批成交/退出 -> 净收益。bars[0]=T+1（预测时点之后的日线）。"""
    params = params or {}
    cfg = cost_cfg or F.TradingCostConfig()
    dist = pred_event.get("pred_distribution") or {}
    close_dist = dist.get("close") or {}
    high_dist = dist.get("high") or {}
    low_dist = dist.get("low") or {}
    current_close = (_num(pred_event.get("anchor_close")) or _num(pred_event.get("current_close"))
                     or _num(close_dist.get("p50")))
    base = {"prediction_event_id": pred_event.get("prediction_event_id"),
            "symbol": pred_event.get("symbol"), "horizon": pred_event.get("horizon"),
            "filled": False, "exited": False,
            "predicted_touch_probability": None, "estimated_fill_probability": None,
            "historical_touch_rate": None, "actual_fill_rate": None, "fill_evidence_type": "none",
            "batches": [], "net_pnl": None, "net_return": None,
            "holding_mode": str(params.get("holding_mode", "anchor_fixed")),
            "position_fraction": float(params.get("position_fraction", 1.0))}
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
    ptp = predicted_touch_probability(cand, low_dist)
    base.update({"entry_candidate_price": cand, "predicted_touch_probability": ptp,
                 "estimated_fill_probability": ptp, "fill_evidence_type": "daily_ohlc_touch_only"})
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

    entry_date = bars[fill_idx].get("date")
    mode = base["holding_mode"]
    if mode == "after_fill":
        exit_window = bars[fill_idx + 1: fill_idx + 1 + hd]
    else:  # anchor_fixed：目标日 = bars[hd-1]，卖出扫描 bars[fill_idx+1 : hd]
        exit_window = bars[fill_idx + 1: hd] if hd > fill_idx + 1 else []

    base.update({"filled": True, "fill_price": round(fill_price, 4), "fill_bar_index": fill_idx,
                 "shares": shares, "take_profit_1": round(tp1, 4) if tp1 else None,
                 "take_profit_2": round(tp2, 4) if tp2 else None,
                 "stop_loss_price": round(stop, 4) if stop else None, "entry_date": entry_date})
    if not exit_window:
        base["reason"] = "incomplete_no_exit_window"
        return base

    tp1_frac = float(params.get("tp1_fraction", 0.5))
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
                                         "cost_config_version", "buy_fees", "sell_fees")})

    # P0-04：MAE/MFE 只用买入日之后(post-entry)路径，买入当天不确定区间排除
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
    # 简单已实现回撤（顺序 net_pnl 累计）——账户级回撤见 simulate_account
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
    """真实资金账户模拟（P0-06）：同一笔资金不得同时买入多只；并发占用、已实现盈亏、净值最大回撤百分比。"""
    valid = [t for t in trades if t.get("net_pnl") is not None and t.get("entry_date") and t.get("exit_date")]
    if not valid:
        return {"initial_capital": round(initial_capital, 2), "final_equity": round(initial_capital, 2),
                "net_profit": 0.0, "net_return": 0.0, "max_drawdown_pct": None, "max_drawdown_abs": None,
                "trades_taken": 0, "trades_skipped_insufficient_cash": 0, "max_concurrent_positions": 0,
                "note": "no_valid_dated_trades"}
    cap_per = float(initial_capital) * float(position_fraction)
    evs = []
    for idx, t in enumerate(valid):
        evs.append((str(t["entry_date"]), "entry", idx, t))
        evs.append((str(t["exit_date"]), "exit", idx, t))
    evs.sort(key=lambda x: (x[0], 0 if x[1] == "exit" else 1))  # 同日先退出释放资金
    cash = float(initial_capital)
    openpos = {}
    peak = float(initial_capital)
    mdd_abs = mdd_pct = 0.0
    taken = skipped = concurrent = max_conc = 0
    for date, typ, idx, t in evs:
        if typ == "entry":
            if cash >= cap_per - 1e-9:
                cash -= cap_per; openpos[idx] = cap_per; concurrent += 1
                max_conc = max(max_conc, concurrent); taken += 1
            else:
                skipped += 1
        else:
            if idx in openpos:
                c = openpos.pop(idx); cash += c * (1 + (t.get("net_return") or 0.0)); concurrent -= 1
                equity = cash + sum(openpos.values())
                peak = max(peak, equity)
                dd = peak - equity
                mdd_abs = max(mdd_abs, dd)
                if peak > 0:
                    mdd_pct = max(mdd_pct, dd / peak)
    final = cash + sum(openpos.values())
    return {"initial_capital": round(initial_capital, 2), "final_equity": round(final, 2),
            "net_profit": round(final - initial_capital, 2),
            "net_return": round((final - initial_capital) / initial_capital, 6) if initial_capital else None,
            "max_drawdown_pct": round(mdd_pct, 6), "max_drawdown_abs": round(mdd_abs, 2),
            "trades_taken": taken, "trades_skipped_insufficient_cash": skipped,
            "max_concurrent_positions": max_conc,
            "note": "持仓按成本计净值（未实现不逐日盯市）；退出实现盈亏"}


def _evidence_fp(events, data_status):
    try:
        ids = sorted(str(e.get("prediction_event_id")) for e in events)
        blob = json.dumps({"ids": ids, "data_status": data_status, "calc": CALC_VERSION}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]
    except Exception:
        return None


def _default_eligible_checker(event):
    """服务端核验：事件必须对应一条 OOS ELIGIBLE 且非 fixture 的评估记录。"""
    try:
        from app.prediction.oos_evaluation import repository as oosrepo, schemas
        eid = event.get("prediction_event_id")
        recs = oosrepo.list_evaluations(eligibility_status=schemas.ELIGIBLE, include_fixtures=False)
        return any(r.get("prediction_event_id") == eid and not r.get("is_test_fixture") for r in recs)
    except Exception:
        return False


def _run_backtest(events, bars_provider, cost_cfg, params, min_samples, data_status, allow_ok, excluded):
    trades = []
    for ev in events:
        bars = bars_provider(ev) if callable(bars_provider) else (bars_provider or {}).get(ev.get("prediction_event_id"))
        trades.append(simulate_trade(ev, bars or [], cost_cfg=cost_cfg, params=params))
    metrics = compute_metrics(trades, min_samples=min_samples)
    account = simulate_account(trades, initial_capital=float(params.get("capital", 100000.0)),
                               position_fraction=float(params.get("position_fraction", 1.0)))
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


def run_decision_backtest(events, bars_provider, cost_cfg=None, params=None, min_samples=20,
                          eligible_checker=None, fixture_data=False):
    """决策级回测。P0-01：正式路径只接受服务端 OOS ELIGIBLE（非 fixture）样本；调用方 data_status 不被信任。"""
    events = list(events or [])
    params = dict(params or {})
    if not events:
        return {"status": "BLOCKED", "reason": "no_real_prediction_events", "formal_ok": False,
                "sample_count": 0, "data_status": ("SYNTHETIC_FIXTURE" if fixture_data else "REAL"),
                "calculation_version": CALC_VERSION, "assumptions": ASSUMPTIONS}
    if fixture_data:
        return _run_backtest(events, bars_provider, cost_cfg, params, min_samples,
                             data_status="SYNTHETIC_FIXTURE", allow_ok=False, excluded=0)
    checker = eligible_checker or _default_eligible_checker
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
    return run_decision_backtest(events, bars_provider, cost_cfg, params, min_samples, fixture_data=True)
