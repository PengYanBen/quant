"""Compact read-only projection of historical walk-forward audit results.

The browser never loads full decisions/details JSON and never reconstructs
trade prices, shares, fees or P&L. This joins already simulated orders/trades
and itemizes fees with the same backend cost configuration used by the replay.
"""
from __future__ import annotations

import math
from dataclasses import fields as dataclass_fields

from app.prediction.decision import formulas as F


def _cost_config(report):
    raw = ((report or {}).get("config") or {}).get("cost_config") or {}
    names = {f.name for f in dataclass_fields(F.TradingCostConfig)}
    try:
        return F.TradingCostConfig(**{k: v for k, v in raw.items() if k in names})
    except Exception:
        return F.TradingCostConfig()


def _parsed_strategy(key):
    parts = str(key or "").split("|")
    return (parts[0] if parts else None,
            parts[1] if len(parts) > 1 else None,
            parts[2] if len(parts) > 2 else None)


def _fee_parts(buy=None, sell=None):
    buy = buy or {}
    sell = sell or {}
    parts = {
        "commission_buy": buy.get("commission"),
        "commission_sell": sell.get("commission"),
        "stamp_tax": sell.get("stamp_tax"),
        "transfer_fee_buy": buy.get("transfer"),
        "transfer_fee_sell": sell.get("transfer"),
        "slippage_buy": buy.get("slippage"),
        "slippage_sell": sell.get("slippage"),
        "fixed_fee": float(buy.get("fixed") or 0) + float(sell.get("fixed") or 0),
    }
    values = [float(v) for v in parts.values() if v is not None]
    parts["total"] = round(sum(values), 4) if values else None
    return parts


def _predicted(order):
    if not order:
        return None, None
    qfq = order.get("decision_buy_high")
    conv = order.get("qfq_to_raw_conv")
    raw = (round(float(qfq) * float(conv), 4)
           if qfq is not None and conv is not None else None)
    return qfq, raw


def _trade_record(code, key, trade, order, cfg):
    model, horizon, quantile = _parsed_strategy(key)
    shares = trade.get("shares")
    entry_shares = trade.get("entry_shares") or trade.get("shares")
    entry_shares_source = "recorded_entry_shares" if trade.get("entry_shares") else "legacy_fallback_equal_to_exit_shares"
    entry_price = trade.get("entry_price")
    exit_price = trade.get("exit_price")
    buy = (F.order_buy_cost(int(entry_shares or shares), float(entry_price), cfg)
           if entry_price and (entry_shares or shares) else {})
    sell = (F.order_sell_proceeds(int(shares), float(exit_price), cfg)
            if exit_price and shares else {})
    predicted_qfq, predicted_raw = _predicted(order)
    return {
        "code": code,
        "prediction_date": trade.get("prediction_date"),
        "model": model,
        "model_version": trade.get("entry_algorithm_version"),
        "horizon": horizon or ("T+%s" % trade.get("horizon") if trade.get("horizon") is not None else None),
        "risk_quantile": quantile,
        "sample_id": trade.get("sample_id"),
        "predicted_buy_price_qfq": predicted_qfq,
        "predicted_buy_price_raw": predicted_raw,
        "actual_entry_date": trade.get("entry_date"),
        "actual_entry_price": entry_price,
        "actual_buy_shares": entry_shares,
        "actual_buy_shares_source": entry_shares_source,
        "actual_sell_date": trade.get("exit_date"),
        "actual_sell_price": exit_price,
        "actual_sell_shares": shares,
        "entry_cost_total": trade.get("entry_cost"),
        "exit_net_proceeds": trade.get("proceeds"),
        "dividend_cash": trade.get("div_cash"),
        "fees": _fee_parts(buy, sell),
        "net_pnl": trade.get("net_pnl"),
        "net_return": trade.get("net_return"),
        "status": "CLOSED",
        "exit_reason": trade.get("exit_reason"),
        "stop_status": trade.get("stop_status"),
        "blocked_reason": trade.get("blocked_reason"),
        "hold_days": trade.get("hold_days"),
        "price_basis": "raw_unadjusted_execution" if order and order.get("qfq_to_raw_conv") is not None else "qfq_fallback",
        "cost_source": "replay_cost_config_itemization",
    }


def _open_record(code, key, pos, order):
    model, horizon, quantile = _parsed_strategy(key)
    predicted_qfq, predicted_raw = _predicted(order)
    return {
        "code": code,
        "prediction_date": pos.get("prediction_date"),
        "model": model,
        "model_version": pos.get("entry_algorithm_version") or pos.get("model_version"),
        "horizon": horizon or ("T+%s" % pos.get("horizon") if pos.get("horizon") is not None else None),
        "risk_quantile": quantile,
        "sample_id": pos.get("sample_id"),
        "predicted_buy_price_qfq": predicted_qfq,
        "predicted_buy_price_raw": predicted_raw,
        "actual_entry_date": pos.get("entry_date"),
        "actual_entry_price": pos.get("entry_price"),
        "actual_buy_shares": pos.get("entry_shares") or pos.get("shares"),
        "actual_buy_shares_source": "recorded_entry_shares" if pos.get("entry_shares") else "legacy_fallback_equal_to_exit_shares",
        "actual_sell_date": None,
        "actual_sell_price": None,
        "actual_sell_shares": None,
        "entry_cost_total": pos.get("entry_cost"),
        "exit_net_proceeds": None,
        "dividend_cash": pos.get("div_cash"),
        "fees": None,
        "net_pnl": pos.get("unrealized_pnl"),
        "net_return": pos.get("unrealized_return"),
        "status": "OPEN_AT_END",
        "exit_reason": None,
        "stop_status": "STOP_PENDING" if pos.get("stop_pending") else "NONE",
        "blocked_reason": None,
        "hold_days": None,
        "last_close": pos.get("last_close"),
        "market_value": pos.get("market_value"),
        "price_basis": "raw_unadjusted_execution" if order and order.get("qfq_to_raw_conv") is not None else "qfq_fallback",
        "cost_source": None,
    }


def build_trade_details(report, details):
    """Return strategy -> metrics + joined closed/open records for UI export."""
    code = report.get("code")
    cfg = _cost_config(report)
    compact_strategies = report.get("strategies") or {}
    out = {}
    for key, result in (details.get("strategies") or {}).items():
        orders = {o["sample_id"]: o for o in (result.get("orders") or []) if o.get("sample_id")}
        trades = [_trade_record(code, key, t, orders.get(t.get("sample_id")), cfg)
                  for t in (result.get("trades") or [])]
        opens = [_open_record(code, key, p, orders.get(p.get("sample_id")))
                 for p in (result.get("open_positions") or [])]
        metrics = dict(compact_strategies.get(key) or {})
        approved = metrics.get("approved_decision_count")
        entries = metrics.get("n_entries")
        if approved is not None and entries is not None:
            metrics["unfilled_approved_count"] = max(0, int(approved) - int(entries))
        closed = [t for t in trades if t.get("status") == "CLOSED"]
        opens = [t for t in trades if t.get("status") == "OPEN_AT_END"]
        metrics["closed_trade_count"] = len(closed)
        metrics["open_position_count"] = len(opens)
        metrics["winning_trade_count"] = sum(1 for t in closed if (t.get("net_pnl") or 0) > 0)
        metrics["losing_trade_count"] = sum(1 for t in closed if (t.get("net_pnl") or 0) < 0)
        if not entries:
            performance_status = "NO_FILLED_TRADES"
        elif not closed:
            performance_status = "NO_CLOSED_TRADES"
        else:
            performance_status = "EVALUATED"
        metrics["trading_performance_status"] = performance_status
        metrics["performance_evaluable"] = performance_status == "EVALUATED"
        # Cash-ledger totals may legitimately remain zero, but they must not be
        # presented as a evaluated trading P&L / 0% win rate when no trade closed.
        metrics["evaluated_net_pnl"] = (metrics.get("total_realized_pnl")
                                        if closed else None)
        metrics["evaluated_max_drawdown"] = (metrics.get("max_drawdown")
                                             if entries else None)
        metrics["evaluated_max_drawdown_pct"] = (metrics.get("max_drawdown_pct")
                                                 if entries else None)
        out[key] = {
            "metrics": metrics,
            "trades": trades + opens,
            "entry_skip_reasons": metrics.get("entry_skip_reasons") or {},
            "portfolio_unfilled_by_reason": metrics.get("portfolio_unfilled_by_reason") or {},
        }
    return out


def build_validation_series(decisions, qfq_df):
    """Project existing OOS predictions and qfq actual closes for charting.

    This intentionally does not calculate errors, coverage, returns or trade
    prices. It only joins the already-generated prediction quantiles to the
    target label date's qfq close. Risk-quantile decision duplicates share a
    sample_id and are emitted once per model/horizon.
    """
    if qfq_df is None:
        return {}
    if hasattr(qfq_df, "to_dict"):
        market_rows = qfq_df[["date", "close"]].to_dict("records")
    else:
        market_rows = qfq_df or []
    def finite(value):
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    actual_close = {}
    for row in market_rows:
        date = str(row.get("date") or "")[:10]
        close = finite(row.get("close"))
        if date and close is not None:
            actual_close[date] = close

    grouped = {}
    seen = set()
    for decision in decisions or []:
        model = decision.get("model")
        horizon = decision.get("horizon")
        quantiles = decision.get("pred_close") or {}
        target_date = str(decision.get("label_date") or "")[:10]
        if not model or horizon is None or not target_date or not quantiles:
            continue
        identity = (model, horizon, decision.get("sample_id") or
                    (decision.get("prediction_date"), target_date))
        if identity in seen:
            continue
        seen.add(identity)
        key = "%s|T+%s" % (model, horizon)
        point = {
            "prediction_date": decision.get("prediction_date"),
            "target_date": target_date,
            "actual_close": actual_close.get(target_date),
            "p10": finite(quantiles.get("p10")),
            "p50": finite(quantiles.get("p50")),
            "p90": finite(quantiles.get("p90")),
            "model_version": decision.get("model_version"),
            "artifact_id": decision.get("artifact_id"),
        }
        grouped.setdefault(key, []).append(point)

    out = {}
    for key, points in grouped.items():
        points.sort(key=lambda p: (str(p.get("prediction_date") or ""),
                                   str(p.get("target_date") or "")))
        dates = [p["target_date"] for p in points if p.get("target_date")]
        out[key] = {
            "price_basis": "qfq",
            "target": "close",
            "actual_field": "qfq.csv.close joined on decision.label_date",
            "point_count": len(points),
            "target_date_min": min(dates) if dates else None,
            "target_date_max": max(dates) if dates else None,
            "points": points,
        }
    return out
