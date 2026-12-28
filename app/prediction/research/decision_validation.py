"""Independent time-split validation for entry prices and exit allocations.

This module is research-only. It consumes existing walk-forward decisions and
OHLC bars; it never changes model predictions or the production solver. It
separates intraday touch from next-open eligibility and only counts an opening
fill when the next open is at or below the candidate limit.

A candidate selected on the early segment is evaluated once on the later
holdout. Insufficient samples or no stable improvement keeps
``validated_entry_rule``/``recommended_ratio`` null.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Iterable

from ..decision import formulas as F

SELECTION_FRACTION = 0.60
MIN_SELECTION_FILLS = 50
MIN_HOLDOUT_FILLS = 30
MIN_HOLDOUT_EVENTS = 80
MIN_MEDIAN_NET_RETURN = 0.0
MIN_IMPROVEMENT_VS_MAX = 0.0
MAX_MAE_DEGRADATION = 0.01

ENTRY_CANDIDATES = (
    ("close_p10", ("pred_close", "p10")),
    ("close_p25", ("pred_close", "p25")),
    ("close_p50", ("pred_close", "p50")),
    ("close_p75", ("pred_close", "p75")),
    ("close_p90", ("pred_close", "p90")),
    ("max_acceptable", ("buy_high", 1.0)),
    ("max_discount_1pct", ("buy_high", 0.99)),
    ("max_discount_2pct", ("buy_high", 0.98)),
    ("max_discount_3pct", ("buy_high", 0.97)),
    ("max_discount_5pct", ("buy_high", 0.95)),
)

EXIT_STRATEGIES = {
    "all_tp1": {"tp1": 1.0, "tp2": 0.0},
    "all_tp2": {"tp1": 0.0, "tp2": 1.0},
    "50_50": {"tp1": 0.5, "tp2": 0.5},
    "50_30_20": {"tp1": 0.5, "tp2": 0.3},
}


def _f(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _date(value):
    return str(value)[:10] if value is not None else None


def _median(values):
    return round(statistics.median(values), 6) if values else None


def _mean(values):
    return round(statistics.fmean(values), 6) if values else None


def _bars_by_date(rows):
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    out = {}
    for row in rows:
        d = _date(row.get("date"))
        if not d:
            continue
        out[d] = {k: _f(row.get(k)) for k in ("open", "high", "low", "close")}
    return out


def _candidate_price(decision, spec):
    container, key = spec
    if container == "pred_close":
        return _f((decision.get("pred_close") or {}).get(key))
    value = _f(decision.get("buy_high"))
    if value is None:
        return None
    return value * float(key) if isinstance(key, float) else value


def build_path_events(decisions: Iterable[dict], qfq_rows, raw_rows=None,
                      risk_quantile="p75") -> tuple[list[dict], dict]:
    """Join decisions to mature entry/target bars.

    If raw rows are supplied, qfq signal prices are converted at the prediction
    date. Any entry/target window whose qfq/raw conversion changes by more than
    0.5% is excluded as a likely corporate-action window rather than silently
    booking an incomparable raw exit.
    """
    qfq = _bars_by_date(qfq_rows)
    raw = _bars_by_date(raw_rows) if raw_rows is not None else None
    qfq_dates = sorted(qfq)
    date_pos = {d: i for i, d in enumerate(qfq_dates)}
    skipped = Counter()
    events = []
    for d in decisions:
        if str(d.get("risk_quantile")) != str(risk_quantile):
            continue
        h = int(d.get("horizon") or 0)
        if h < 2:
            skipped["t1_no_same_day_exit_distribution"] += 1
            continue
        pred = _date(d.get("prediction_date"))
        i = date_pos.get(pred)
        if i is None or i + h >= len(qfq_dates):
            skipped["prediction_or_mature_target_bar_missing"] += 1
            continue
        path_dates = qfq_dates[i + 1:i + h + 1]
        if any(d not in qfq for d in path_dates):
            skipped["qfq_path_bar_missing"] += 1
            continue
        conv = 1.0
        basis = "qfq_research_path_not_raw_execution"
        bars = []
        if raw is not None:
            pred_raw = raw.get(pred)
            pred_q = qfq.get(pred)
            if not pred_raw or not pred_q or not pred_raw.get("close") or not pred_q.get("close"):
                skipped["raw_qfq_prediction_close_missing"] += 1
                continue
            conv = pred_raw["close"] / pred_q["close"]
            bad_window = False
            for day in [pred] + path_dates:
                r = raw.get(day)
                q = qfq.get(day)
                if not r or not q or not r.get("close") or not q.get("close"):
                    bad_window = True
                    break
                day_conv = r["close"] / q["close"]
                if abs(day_conv / conv - 1.0) > 0.005:
                    bad_window = True
                    break
            if bad_window:
                skipped["raw_missing_or_corporate_action_window_excluded"] += 1
                continue
            basis = "raw_ohlc_stable_qfq_conversion_no_corporate_action_window"
        for day in path_dates:
            source = raw[day] if raw is not None else qfq[day]
            if any(source.get(k) is None for k in ("open", "high", "low", "close")):
                bad_window = True
                break
            bars.append({"date": day, **source})
        if len(bars) != h:
            skipped["raw_path_bar_missing"] += 1
            continue
        candidates = {}
        for name, spec in ENTRY_CANDIDATES:
            price = _candidate_price(d, spec)
            if price is not None and price > 0:
                candidates[name] = price * conv
        sell = d.get("sell") or {}
        tp1 = _f(sell.get("take_profit_1"))
        tp2 = _f(sell.get("take_profit_2"))
        stop = _f(d.get("stop_ref"))
        events.append({
            "sample_id": d.get("sample_id"),
            "model": d.get("model"), "horizon": h,
            "prediction_date": pred,
            "entry_date": path_dates[0], "target_date": path_dates[-1],
            "conversion": conv, "price_basis": basis,
            "candidates": candidates,
            "max_acceptable": candidates.get("max_acceptable"),
            "tp1": tp1 * conv if tp1 is not None else None,
            "tp2": tp2 * conv if tp2 is not None else None,
            "stop": stop * conv if stop is not None else None,
            "bars": bars,
        })
    return events, {"event_count": len(events), "skipped": dict(skipped),
                    "risk_quantile": risk_quantile}


def _entry_stats(events, candidate, capital=100_000.0):
    n = len(events)
    touches = opens = touch_only = 0
    returns, pnls, maes, mfes = [], [], [], []
    for e in events:
        limit = (e.get("candidates") or {}).get(candidate)
        if limit is None:
            continue
        entry = e["bars"][0]
        if entry["low"] <= limit:
            touches += 1
        if entry["open"] <= limit:
            opens += 1
            fill = entry["open"]
        elif entry["low"] <= limit:
            touch_only += 1
            continue
        else:
            continue
        path = e["bars"]
        lows = [b["low"] for b in path]
        highs = [b["high"] for b in path]
        mae = max(0.0, 1.0 - min(lows) / fill)
        mfe = max(0.0, max(highs) / fill - 1.0)
        maes.append(mae)
        mfes.append(mfe)
        shares = int(capital // (fill * 100) * 100)
        while shares > 0:
            cost = F.order_buy_cost(shares, fill, F.TradingCostConfig())
            if cost.get("valid") and cost["total_cost"] <= capital:
                break
            shares -= 100
        if shares <= 0:
            continue
        target_close = path[-1]["close"]
        result = F.order_net_pnl(shares, fill, target_close, F.TradingCostConfig())
        if result.get("valid") and result.get("net_return") is not None:
            returns.append(result["net_return"])
            pnls.append(result["net_pnl"])
    fills = len(returns)
    return {
        "eligible_event_count": n,
        "touch_count": touches,
        "touch_rate": round(touches / n, 6) if n else None,
        "next_open_fill_count": fills,
        "next_open_fill_rate": round(fills / n, 6) if n else None,
        "touch_only_not_assumed_fill_count": touch_only,
        "filled_net_return_median": _median(returns),
        "filled_net_return_mean": _mean(returns),
        "filled_net_pnl_sum": round(sum(pnls), 2) if pnls else None,
        "filled_win_rate": (round(sum(1 for x in pnls if x > 0) / len(pnls), 6)
                            if pnls else None),
        "median_path_mae": _median(maes),
        "p95_path_mae": (round(sorted(maes)[min(len(maes) - 1, int(len(maes) * 0.95))], 6)
                         if maes else None),
        "max_path_mae": round(max(maes), 6) if maes else None,
        "median_path_mfe": _median(mfes),
        "return_semantics": ("independent events; next-open fill at entry open; "
                             "fixed target-date close exit; costs/slippage via formulas; "
                             "not shared-cash portfolio or portfolio max drawdown"),
    }


def _split(events):
    ordered = sorted(events, key=lambda e: str(e["prediction_date"]))
    cut = int(len(ordered) * SELECTION_FRACTION)
    return ordered[:cut], ordered[cut:]


def _validate_group(group_events):
    selection, holdout = _split(group_events)
    candidates = {}
    for name, _ in ENTRY_CANDIDATES:
        sel = _entry_stats(selection, name)
        hol = _entry_stats(holdout, name)
        candidates[name] = {"selection": sel, "holdout": hol}
    eligible = []
    for name, parts in candidates.items():
        sel = parts["selection"]
        if (sel["next_open_fill_count"] >= MIN_SELECTION_FILLS
                and sel["filled_net_return_median"] is not None
                and sel["filled_net_return_median"] > MIN_MEDIAN_NET_RETURN):
            eligible.append(name)
    selected = None
    if eligible:
        selected = max(eligible, key=lambda name: candidates[name]["selection"][
            "filled_net_return_median"])
    result = {
        "selection_event_count": len(selection),
        "holdout_event_count": len(holdout),
        "selection_date_range": [selection[0]["prediction_date"], selection[-1]["prediction_date"]]
        if selection else None,
        "holdout_date_range": [holdout[0]["prediction_date"], holdout[-1]["prediction_date"]]
        if holdout else None,
        "min_selection_fills": MIN_SELECTION_FILLS,
        "min_holdout_fills": MIN_HOLDOUT_FILLS,
        "min_holdout_events": MIN_HOLDOUT_EVENTS,
        "selected_candidate_on_selection": selected,
        "candidates": candidates,
        "validated_entry_rule": None,
        "validated_entry_low": None,
        "status": "INSUFFICIENT_EVIDENCE",
        "reason_code": "INSUFFICIENT_HOLDOUT_SAMPLE",
        "recommended_ratio": None,
    }
    if selected is None:
        result["reason_code"] = "NO_CANDIDATE_PASSED_SELECTION_MINIMUM"
        result["message_zh"] = "前段样本中没有候选达到最低成交样本数且中位净收益为正。"
        return result
    hol = candidates[selected]["holdout"]
    if (len(holdout) < MIN_HOLDOUT_EVENTS
            or hol["next_open_fill_count"] < MIN_HOLDOUT_FILLS):
        result["message_zh"] = "独立 Holdout 的成熟事件或成交样本不足，不能写入 validated_entry_low。"
        return result
    baseline = candidates["max_acceptable"]["holdout"]
    improvement = None
    if (hol["filled_net_return_median"] is not None
            and baseline["filled_net_return_median"] is not None):
        improvement = hol["filled_net_return_median"] - baseline["filled_net_return_median"]
    mae_delta = None
    if hol["p95_path_mae"] is not None and baseline["p95_path_mae"] is not None:
        mae_delta = hol["p95_path_mae"] - baseline["p95_path_mae"]
    positive = (hol["filled_net_return_median"] is not None
                and hol["filled_net_return_median"] > MIN_MEDIAN_NET_RETURN)
    improved = improvement is not None and improvement > MIN_IMPROVEMENT_VS_MAX
    risk_ok = mae_delta is None or mae_delta <= MAX_MAE_DEGRADATION
    raw_basis = all("raw_ohlc" in e["price_basis"] for e in holdout)
    result["holdout_improvement_vs_max"] = improvement
    result["holdout_p95_mae_delta_vs_max"] = mae_delta
    if not (positive and improved and risk_ok):
        result["status"] = "BLOCKED"
        result["reason_code"] = "HOLDOUT_STABILITY_OR_ADVANTAGE_FAILED"
        result["message_zh"] = "所选候选在独立 Holdout 上未同时满足正中位净收益、相对最高买价改善和 MAE 约束。"
        return result
    if not raw_basis:
        result["status"] = "INSUFFICIENT_EVIDENCE"
        result["reason_code"] = "RAW_EXECUTION_HOLDOUT_REQUIRED"
        result["message_zh"] = "qfq 路径只能作预研究；写入正式 validated_entry_low 前需要 raw 成交口径。"
        return result
    result.update({
        "status": "VERIFIED_FOR_NO_CORPORATE_ACTION_WINDOWS",
        "reason_code": "ENTRY_RULE_HOLDOUT_VALIDATED",
        "validated_entry_rule": selected,
        "message_zh": "候选规则通过本段独立 Holdout；作用域仅限无公司行为窗口，仍需生产证据接入。",
    })
    return result


def validate_entry_rules(events: list[dict]) -> dict:
    groups = defaultdict(list)
    for e in events:
        groups[(e["model"], "T+%d" % e["horizon"])].append(e)
    out = {}
    for (model, horizon), rows in sorted(groups.items()):
        out["%s|%s" % (model, horizon)] = _validate_group(rows)
    return {
        "status": "RESEARCH_ONLY",
        "selection_fraction": SELECTION_FRACTION,
        "candidate_definitions": {name: spec[1] for name, spec in ENTRY_CANDIDATES},
        "thresholds": {
            "min_selection_fills": MIN_SELECTION_FILLS,
            "min_holdout_fills": MIN_HOLDOUT_FILLS,
            "min_holdout_events": MIN_HOLDOUT_EVENTS,
            "min_holdout_median_net_return": MIN_MEDIAN_NET_RETURN,
            "min_improvement_vs_max_median": MIN_IMPROVEMENT_VS_MAX,
            "max_p95_mae_degradation_vs_max": MAX_MAE_DEGRADATION,
        },
        "groups": out,
        "note": ("validated_entry_low is a per-prediction value resolved from validated_entry_rule; "
                 "this report never puts a fixed example price into the API"),
    }


def resolve_validated_entry_low(validation: dict, pred_close: dict,
                                max_acceptable: float | None) -> float | None:
    """Resolve a verified candidate rule for one new prediction, or null."""
    if not validation or not str(validation.get("status", "")).startswith("VERIFIED"):
        return None
    rule = validation.get("validated_entry_rule")
    for name, spec in ENTRY_CANDIDATES:
        if name != rule:
            continue
        if spec[0] == "pred_close":
            value = _f((pred_close or {}).get(spec[1]))
        else:
            base = _f(max_acceptable)
            value = base * float(spec[1]) if base is not None and isinstance(spec[1], float) else base
        return round(value, 4) if value is not None and value > 0 else None
    return None


def simulate_exit_allocation(event: dict, strategy: str, capital=100_000.0,
                             entry_candidate="max_acceptable") -> dict | None:
    """Independent long-path exit simulation with T+1 earliest exit.

    Stop is checked before take-profit on the same bar (conservative existing
    research convention). Partial quantities use 100-share lots and the final
    remainder is exited at target close. Corporate-action windows must already
    have been excluded by build_path_events.
    """
    bars = event["bars"]
    if len(bars) < 2:
        return None
    entry = bars[0]["open"]
    # Exit research is conditional on one explicitly selected entry rule.
    # An opening price above that limit means no conservative opening fill.
    limit = (event.get("candidates") or {}).get(entry_candidate)
    if limit is None or entry > limit:
        return None
    shares = int(capital // (entry * 100) * 100)
    while shares > 0:
        bc = F.order_buy_cost(shares, entry, F.TradingCostConfig())
        if bc.get("valid") and bc["total_cost"] <= capital:
            break
        shares -= 100
    if shares <= 0:
        return None
    bc = F.order_buy_cost(shares, entry, F.TradingCostConfig())
    ratios = EXIT_STRATEGIES[strategy]
    remaining = shares
    planned = {}
    for level in ("tp1", "tp2"):
        qty = int(shares * float(ratios.get(level, 0.0)) // 100 * 100)
        planned[level] = qty
    proceeds = 0.0
    sell_fees = 0.0
    exit_reasons = Counter()
    exit_dates = []
    touched_tp1 = touched_tp2 = False
    path_mae = 0.0

    def sell(qty, price, reason, day):
        nonlocal proceeds, sell_fees, remaining
        if qty <= 0:
            return
        result = F.order_sell_proceeds(int(qty), float(price), F.TradingCostConfig())
        if not result.get("valid"):
            return
        proceeds += result["net_proceeds"]
        sell_fees += result["fees"]
        remaining -= qty
        exit_reasons[reason] += 1
        exit_dates.append(day)

    # bars[0] is entry day and cannot be sold under A-share T+1.
    for bar in bars[1:]:
        day = bar["date"]
        path_mae = max(path_mae, 1.0 - min(bar["low"], entry) / entry)
        stop = event.get("stop")
        if stop is not None and bar["open"] <= stop:
            sell(remaining, bar["open"], "STOP_GAP", day)
            break
        if stop is not None and bar["low"] <= stop:
            sell(remaining, stop, "STOP", day)
            break
        tp1 = event.get("tp1")
        tp2 = event.get("tp2")
        touched_tp1 = touched_tp1 or bool(tp1 is not None and bar["high"] >= tp1)
        touched_tp2 = touched_tp2 or bool(tp2 is not None and bar["high"] >= tp2)
        if tp1 is not None and planned["tp1"] > 0 and bar["high"] >= tp1:
            qty = min(remaining, planned["tp1"])
            sell(qty, tp1, "TP1", day)
            planned["tp1"] = 0
        if tp2 is not None and planned["tp2"] > 0 and bar["high"] >= tp2:
            qty = min(remaining, planned["tp2"])
            sell(qty, tp2, "TP2", day)
            planned["tp2"] = 0
        if day == bars[-1]["date"] and remaining > 0:
            sell(remaining, bar["close"], "TIME", day)
            break
    if remaining > 0:
        # No mature bar: do not invent an exit or a final P&L.
        return None
    pnl = proceeds - bc["total_cost"]
    return {
        "net_pnl": round(pnl, 2),
        "net_return": round(pnl / bc["total_cost"], 6) if bc["total_cost"] else None,
        "total_fees": round(bc["fees"] + sell_fees, 2),
        "exit_reason_counts": dict(exit_reasons),
        "tp1_touched": touched_tp1,
        "tp2_touched": touched_tp2,
        "holding_bars": len(exit_dates),
        "path_mae": round(path_mae, 6),
    }


def validate_exit_allocations(events: list[dict], entry_candidates=None,
                             verified_entry_rules=None) -> dict:
    """Compare exits independently for each pre-specified entry limit.

    The exit strategy is selected on the first 60% of time-ordered events and
    confirmed on the untouched final 40%. Choosing the best strategy directly
    on holdout would leak selection and is intentionally not supported.
    """
    if entry_candidates is None:
        entry_candidates = ("max_acceptable", "close_p50")
    verified_entry_rules = verified_entry_rules or {}
    groups = defaultdict(list)
    for e in events:
        if e.get("tp1") is not None and e.get("stop") is not None:
            groups[(e["model"], int(e["horizon"]))].append(e)
    out = {}
    for (model, horizon), rows in sorted(groups.items()):
        selection, holdout = _split(rows)
        for entry_candidate in entry_candidates:
            group = {
                "model": model, "horizon": "T+%d" % horizon,
                "entry_candidate": entry_candidate,
                "selection_event_count": len(selection),
                "holdout_event_count": len(holdout),
                "selection_date_range": [selection[0]["prediction_date"],
                                         selection[-1]["prediction_date"]] if selection else None,
                "holdout_date_range": [holdout[0]["prediction_date"],
                                       holdout[-1]["prediction_date"]] if holdout else None,
                "strategies": {}, "selected_strategy_on_selection": None,
                "recommended_ratio": None, "status": "BLOCKED",
                "reason_code": "EXIT_ALLOCATION_NOT_VALIDATED",
            }
            for strategy in EXIT_STRATEGIES:
                sel = [x for x in (simulate_exit_allocation(
                    e, strategy, entry_candidate=entry_candidate) for e in selection) if x]
                hol = [x for x in (simulate_exit_allocation(
                    e, strategy, entry_candidate=entry_candidate) for e in holdout) if x]
                group["strategies"][strategy] = {
                    "selection": _exit_summary(sel),
                    "holdout": _exit_summary(hol),
                }
            baseline_sel = group["strategies"]["all_tp1"]["selection"]
            eligible = []
            for strategy, parts in group["strategies"].items():
                sel = parts["selection"]
                if (sel["evaluated_exit_count"] >= MIN_SELECTION_FILLS
                        and sel["median_net_return"] is not None
                        and sel["median_net_return"] > MIN_MEDIAN_NET_RETURN):
                    # Tranche strategies must improve on whole-position TP1 in
                    # selection; all_tp1 itself remains a valid baseline choice.
                    if (strategy == "all_tp1"
                            or (baseline_sel["median_net_return"] is not None
                                and sel["median_net_return"] > baseline_sel["median_net_return"])):
                        eligible.append(strategy)
            selected = None
            if eligible:
                selected = max(
                    eligible,
                    key=lambda name: group["strategies"][name]["selection"]["median_net_return"])
            group["selected_strategy_on_selection"] = selected
            if selected is None:
                group["reason_code"] = "NO_EXIT_STRATEGY_PASSED_SELECTION"
                group["message_zh"] = (
                    "该入场候选下，前段没有退出方式达到最低完整成交样本数、"
                    "正中位净收益和相对整仓 TP1 的改善要求。")
            else:
                hol = group["strategies"][selected]["holdout"]
                baseline_hol = group["strategies"]["all_tp1"]["holdout"]
                enough = (len(holdout) >= MIN_HOLDOUT_EVENTS
                          and hol["evaluated_exit_count"] >= MIN_HOLDOUT_FILLS)
                positive = (hol["median_net_return"] is not None
                            and hol["median_net_return"] > MIN_MEDIAN_NET_RETURN)
                improved = (selected == "all_tp1"
                            or (baseline_hol["median_net_return"] is not None
                                and hol["median_net_return"] > baseline_hol["median_net_return"]))
                raw_basis = all("raw_ohlc" in e["price_basis"] for e in holdout)
                if not enough:
                    group["reason_code"] = "INSUFFICIENT_HOLDOUT_EXIT_SAMPLE"
                    group["message_zh"] = "独立 Holdout 的成熟事件或完整退出样本不足。"
                elif not (positive and improved):
                    group["reason_code"] = "HOLDOUT_EXIT_ADVANTAGE_NOT_CONFIRMED"
                    group["message_zh"] = "所选退出方式未在独立 Holdout 上同时保持正收益和相对整仓 TP1 的优势。"
                elif not raw_basis:
                    group["status"] = "INSUFFICIENT_EVIDENCE"
                    group["reason_code"] = "RAW_EXECUTION_HOLDOUT_REQUIRED"
                    group["message_zh"] = "qfq 路径只能作预研究；正式验证需要 raw 成交口径。"
                else:
                    entry_key = "%s|T+%d" % (model, horizon)
                    entry_is_verified = verified_entry_rules.get(entry_key) == entry_candidate
                    if not entry_is_verified:
                        group.update({
                            "status": "BLOCKED",
                            "reason_code": "ENTRY_RULE_NOT_VALIDATED_FOR_EXIT_RATIO",
                            "conditional_research_ratio": EXIT_STRATEGIES[selected],
                            "message_zh": ("退出方式本身通过了条件 Holdout，但其入场候选价尚未通过同一身份的"
                                           "独立验证，因此不能生成正式卖出比例建议。"),
                        })
                    else:
                        group.update({
                            "status": "VERIFIED_FOR_NO_CORPORATE_ACTION_WINDOWS",
                            "reason_code": "EXIT_ALLOCATION_HOLDOUT_VALIDATED",
                            "recommended_ratio": EXIT_STRATEGIES[selected],
                            "message_zh": ("入场与退出规则均通过独立 Holdout；仍仅限无公司行为窗口，"
                                           "且需显式接入生产证据后才会展示为正式建议。"),
                        })
            key = "%s|%s|entry=%s" % (model, "T+%d" % horizon, entry_candidate)
            out[key] = group
    return {
        "status": "RESEARCH_ONLY",
        "selection_fraction": SELECTION_FRACTION,
        "entry_candidates": list(entry_candidates),
        "thresholds": {
            "min_selection_exits": MIN_SELECTION_FILLS,
            "min_holdout_events": MIN_HOLDOUT_EVENTS,
            "min_holdout_exits": MIN_HOLDOUT_FILLS,
            "min_holdout_median_net_return": MIN_MEDIAN_NET_RETURN,
        },
        "groups": out,
        "note": ("Independent event replay conditional on each entry limit, not shared-cash "
                 "portfolio accounting; selection uses only the early segment and the selected "
                 "strategy is confirmed once on holdout. recommended_ratio stays null unless "
                 "holdout advantage and raw execution requirements are both verified."),
    }


def _exit_summary(rows):
    returns = [r["net_return"] for r in rows if r.get("net_return") is not None]
    pnls = [r["net_pnl"] for r in rows if r.get("net_pnl") is not None]
    reasons = Counter()
    for r in rows:
        reasons.update(r.get("exit_reason_counts") or {})
    return {
        "evaluated_exit_count": len(rows),
        "median_net_return": _median(returns),
        "mean_net_return": _mean(returns),
        "net_pnl_sum": round(sum(pnls), 2) if pnls else None,
        "win_rate": round(sum(1 for x in pnls if x > 0) / len(pnls), 6) if pnls else None,
        "median_path_mae": _median([r["path_mae"] for r in rows]),
        "max_path_mae": round(max(r["path_mae"] for r in rows), 6) if rows else None,
        "exit_reason_counts": dict(reasons),
        "median_holding_bars": _median([r["holding_bars"] for r in rows]),
    }
