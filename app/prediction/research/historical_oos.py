"""Historical walk-forward OOS research and decision replay.

This module is deliberately separate from production Forward OOS.  It reuses
core/lgbm prediction samples, aggregation identity checks, risk_analyzer,
decision_builder and the shared-cash portfolio simulator.  Nothing here writes
prediction events, labels, OOS evaluations or collector activation state.
"""
from __future__ import annotations

import os
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

from ..decision import decision_builder, risk_analyzer
from ..decision import formulas as F
from ..models.statistical import baseline
from ..oos_evaluation import aggregation_service as oos_agg
from . import core, execution, portfolio

TRACK = "HISTORICAL_REPLAY_OOS"
CALCULATION_VERSION = "hist_replay_path_mae_v1"
CALIBRATION_VERSION = "uncalibrated_historical_replay_v1"
MC_FEATURE_VERSION = "mc_ohlc_bootstrap_causal_v1"
NAIVE_FEATURE_VERSION = "naive_last_close_v1"
MIN_MAE_SAMPLES = oos_agg.MIN_SAMPLES_FOR_RISK_QUANTILE
RISK_QUANTILES = ("mean", "p50", "p75", "p90", "p95")

# Existing research decision profile (estimate_service center defaults); it is
# fixed before looking at this study's test-period returns.
RESEARCH_RISK_PARAMS = {
    "r_min": 0.005,
    "dd_max_ratio": 0.10,
    "rr_min": 1.0,
    "alpha": 1.5,
    "gap_ratio": 0.01,
    "min_stop_dist": 0.005,
    "max_acceptable_loss_ratio": 0.08,
}


def _mean(values: Iterable[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def enrich_samples(samples: list[dict], df, mc_sims: int) -> list[dict]:
    """Bind research identities and entry-open path MAE/MFE to each sample."""
    n = len(df)
    for s in samples:
        code = str(s["code"])
        model = str(s["model"])
        h = int(s["horizon"])
        t = int(s["t_index"])
        s["symbol"] = code
        s["model_name"] = model
        s["calibration_version"] = CALIBRATION_VERSION
        s["tags"] = f"{core.RESEARCH_TAG},{core.HISTORICAL_REPLAY_TAG},{TRACK}"
        s["evidence_track"] = TRACK
        s["oos_eligible"] = False
        s["production_forward_oos"] = False
        s["pit_qualification"] = "HISTORICAL_BAR_CLOSE_REPLAY_NOT_ARCHIVED_STRICT_PIT"
        s["mae_calculation_version"] = CALCULATION_VERSION
        s["calculation_version"] = CALCULATION_VERSION

        if model == "statistical_mc":
            s["feature_version"] = MC_FEATURE_VERSION
            s["artifact_id"] = "research_mc_%s_sims%s" % (baseline.code_hash()[:16], int(mc_sims))
        elif model == "naive":
            s["feature_version"] = NAIVE_FEATURE_VERSION
            s["artifact_id"] = "research_naive_last_close_v1"
        else:
            s["artifact_id"] = s.get("artifact_id") or ""
            s["feature_version"] = s.get("feature_version") or ""
        s["model_artifact_id"] = s["artifact_id"]

        # Production label semantics: next-day open entry; path includes the
        # entry bar through the forecast target bar.  These values are used only
        # after the target label has matured.
        s["entry_open"] = None
        s["path_min_return"] = None
        s["path_max_return"] = None
        s["path_mae"] = None
        s["path_mfe"] = None
        s["planned_exit_date"] = None
        exit_i = max(t + h, t + 2)
        if exit_i < n:
            s["planned_exit_date"] = str(df["date"].iloc[exit_i])[:10]
        if t + 1 < n and t + h < n:
            entry_open = float(df["open"].iloc[t + 1])
            path = df.iloc[t + 1:t + h + 1]
            if entry_open > 0 and len(path):
                pmin = float(path["low"].min()) / entry_open - 1.0
                pmax = float(path["high"].max()) / entry_open - 1.0
                s["entry_open"] = round(entry_open, 6)
                s["path_min_return"] = round(pmin, 6)
                s["path_max_return"] = round(pmax, 6)
                s["path_mae"] = round(abs(pmin), 6)
                s["path_mfe"] = round(pmax, 6)
    return samples


def _identity(s: dict) -> dict:
    return {
        "symbol": str(s.get("symbol") or s.get("code") or ""),
        "horizon": int(s["horizon"]),
        "model_name": str(s.get("model_name") or s["model"]),
        "model_version": str(s.get("model_version") or ""),
        "feature_version": str(s.get("feature_version") or ""),
        "calibration_version": str(s.get("calibration_version") or ""),
        "model_artifact_id": str(s.get("artifact_id") or ""),
    }


def _risk_record(s: dict) -> dict:
    return {
        **_identity(s),
        "sample_date": s.get("prediction_date"),
        "label_date": s.get("label_date"),
        "path_mae": s.get("path_mae"),
        "path_mfe": s.get("path_mfe"),
        "calculation_version": s.get("mae_calculation_version"),
    }


def build_causal_risk_stats(prior_samples: list[dict], current: dict) -> dict:
    """Build MAE stats only from same-identity labels known at current D close."""
    current_date = str(current["prediction_date"])
    known = [s for s in prior_samples
             if s.get("path_mae") is not None
             and str(s.get("label_date") or "") <= current_date]
    recs = [_risk_record(s) for s in known]
    stats = oos_agg._mae_risk_stats(recs, identity=_identity(current))
    stats["source"] = "historical_replay_oos_path_mae"
    stats["evidence_track"] = TRACK
    stats["oos_eligible"] = False
    stats["forward_oos_eligible"] = False
    stats["pit_qualification"] = "HISTORICAL_REPLAY_ONLY"
    stats["mfe_mean"] = round(_mean([r.get("path_mfe") for r in recs]), 6) if recs else None
    stats["mae_as_of_date"] = current_date
    stats["known_label_max_date"] = max((str(r["label_date"]) for r in recs), default=None)
    stats["note"] = ("Historical replay only; quantiles require >=%d same-identity, "
                     "same-calculation-version mature labels with complete dates."
                     % MIN_MAE_SAMPLES)
    return stats


def _hpred(s: dict, stats: dict) -> dict:
    targets = s["pred_targets"]["close"]
    reliable = bool(stats.get("quantile_reliable"))
    return {
        "horizon": "T+%d" % int(s["horizon"]),
        "horizon_days": int(s["horizon"]),
        "target_date": s.get("label_date"),
        "p10": targets.get("p10"), "p25": targets.get("p25"),
        "p50": targets.get("p50"), "p75": targets.get("p75"), "p90": targets.get("p90"),
        "model_name": s.get("model_name"),
        "model_version": s.get("model_version"),
        "feature_version": s.get("feature_version"),
        "artifact_id": s.get("artifact_id"),
        "calibration_version": s.get("calibration_version"),
        "base_time": s.get("prediction_date"),
        "pit_status": TRACK,
        "expected_mae": (stats.get("mean") if reliable else None),
        "expected_mfe": (stats.get("mfe_mean") if reliable else None),
        "mae_horizon": "T+%d" % int(s["horizon"]),
        "mfe_horizon": "T+%d" % int(s["horizon"]),
        "mae_source": "walk_forward",
        "mfe_source": "walk_forward",
        "mae_sample_count": stats.get("sample_count"),
        "mae_sample_period": stats.get("sample_period"),
        "mae_oos_status": "not_forward_oos",
        "oos_status": "not_forward_oos",
        "label_maturity_status": "mature",
        "mae_pit_qualification": "historical_replay_only",
        "pit_qualification": "historical_replay_only",
        "mae_calculation_version": stats.get("calculation_version"),
        "calculation_version": stats.get("calculation_version"),
        "mae_risk_stats": stats,
        "mae_model_name": s.get("model_name"),
        "mae_model_version": s.get("model_version"),
        "mae_feature_version": s.get("feature_version"),
        "mae_calibration_version": s.get("calibration_version"),
        "mae_artifact_id": s.get("artifact_id"),
    }


def decide_sample(s: dict, stats: dict, quantile: str, capital: float,
                  risk_params: dict | None = None) -> dict:
    """Run the production risk -> buy -> sell builders for one replay sample."""
    rp = dict(RESEARCH_RISK_PARAMS)
    if risk_params:
        rp.update(risk_params)
    if quantile != "mean":
        rp["mae_quantile"] = quantile
    hpred = _hpred(s, stats)
    risk = risk_analyzer.analyze(hpred, rp, require_provenance=False)
    out = {
        "sample_id": s["sample_id"], "code": s["code"],
        "prediction_date": s["prediction_date"], "label_date": s.get("label_date"),
        "entry_date": s.get("execution_date"), "planned_exit_date": s.get("planned_exit_date"),
        "horizon": int(s["horizon"]), "model": s["model"],
        "model_version": s.get("model_version"), "feature_version": s.get("feature_version"),
        "artifact_id": s.get("artifact_id"), "calibration_version": s.get("calibration_version"),
        "risk_quantile": quantile, "evidence_track": TRACK,
        "pred_close": {k: hpred[k] for k in ("p10", "p25", "p50", "p75", "p90")},
        "risk_status": risk.get("status"), "risk_reasons": risk.get("reasons"),
        "mae_used": risk.get("mae"), "mfe_used": risk.get("mfe"),
        "mae_quantile_used": risk.get("mae_quantile_used"),
        "mae_sample_count": risk.get("mae_sample_count"),
        "mae_sample_period": risk.get("mae_sample_period"),
        "mae_calculation_version": risk.get("mae_calculation_version"),
        "mae_known_label_max_date": stats.get("known_label_max_date"),
        "mae_identity": stats.get("identity"),
        "mae_identity_consistent": stats.get("identity_consistent"),
        "mae_version_consistent": stats.get("version_consistent"),
        "buy_feasible": False, "decision_status": risk.get("status"),
        "approved_for_simulation": False, "buy_low": None, "buy_high": None,
        "stop_ref": None, "order_shares": None, "remaining_cash": None,
        "p10_net_return": None, "p50_net_return": None, "p90_net_return": None,
        "p10_net_profit": None, "p50_net_profit": None, "p90_net_profit": None,
        "p10_risk_ok": None, "solver_status": None, "buy_reason": None,
        "cost_breakdown": None, "sell": None,
    }
    if risk.get("status") != "OK":
        out["buy_reason"] = "risk_evidence_insufficient"
        return out

    buy = decision_builder.build_buy(
        float(s["current_close"]), hpred, risk, rp, F.TradingCostConfig(),
        cost_evidence=None, market_rule_evidence=None, capital=capital,
        prev_close=float(s["current_close"]), board="main", is_st=False,
        base_time=s["prediction_date"],
    )
    out.update({
        "buy_feasible": bool(buy.get("feasible")),
        "decision_status": buy.get("decision_status"),
        "buy_low": buy.get("buy_low"), "buy_high": buy.get("buy_high"),
        "entry_range_status": buy.get("entry_range_status"),
        "entry_range_reason": buy.get("entry_range_reason"),
        "stop_ref": buy.get("stop_ref"), "order_shares": buy.get("order_shares"),
        "remaining_cash": buy.get("remaining_cash"),
        "p10_net_return": buy.get("p10_net_return"),
        "p50_net_return": buy.get("p50_net_return"),
        "p90_net_return": buy.get("p90_net_return"),
        "p10_net_profit": buy.get("p10_net_profit"),
        "p50_net_profit": buy.get("p50_net_profit"),
        "p90_net_profit": buy.get("p90_net_profit"),
        "p10_risk_ok": buy.get("p10_risk_ok"),
        "solver_status": buy.get("solver_status"),
        "buy_reason": buy.get("reason"),
        "cost_breakdown": buy.get("cost_breakdown"),
        "mae_risk_provenance": buy.get("mae_risk_provenance"),
    })
    approved = bool(
        buy.get("feasible") and buy.get("p10_risk_ok")
        and buy.get("decision_status") not in ("NA", "BLOCKED", "INSUFFICIENT_EVIDENCE")
        and buy.get("buy_high") is not None and buy.get("order_shares")
    )
    out["approved_for_simulation"] = approved
    if not approved:
        return out

    # The forecast target for T+1 is the entry day, which cannot be sold due to
    # T+1.  The execution deadline is max(t+h, t+2); pass that explicit exit date
    # to the existing sell builder instead of labelling entry day as sellable.
    sell_hpred = dict(hpred)
    if s.get("planned_exit_date"):
        sell_hpred["target_date"] = s["planned_exit_date"]
    sell = decision_builder.build_sell(
        float(buy["buy_high"]), sell_hpred, int(buy["order_shares"]),
        F.TradingCostConfig(), buy.get("stop_ref"), trade_date=s["prediction_date"],
    )
    tranches = sell.get("exit_tranches")
    if isinstance(tranches, dict):
        tranches["evidence_track"] = TRACK
        tranches["recommended_shares"] = None
        tranches["quantity_status"] = "BLOCKED_NO_VALIDATED_SELL_RATIO"
        if tranches.get("status") == "BLOCKED":
            tranches["reason"] = ("No validated sell-allocation ratio; historical replay does not "
                                  "hardcode 50/50 or any other split. Actual backtest exits the whole "
                                  "position by stop/T+1-compliant TP/time rule.")
    out["sell"] = {
        "status": sell.get("status"),
        "stop_loss_price": sell.get("stop_loss_price"),
        "breakeven_sell_price": sell.get("breakeven_sell_price"),
        "preferred_sell_price": sell.get("preferred_sell_price"),
        "take_profit_1": sell.get("take_profit_1"),
        "take_profit_2": sell.get("take_profit_2"),
        "time_exit_date": sell.get("time_exit_date"),
        "scenario_pnl": sell.get("scenario_pnl"),
        "exit_tranches": sell.get("exit_tranches"),
        "risk_notes": sell.get("risk_notes"),
    }
    return out


def _cost_totals(trades: list[dict], cfg) -> dict:
    totals = {k: 0.0 for k in ("buy_commission", "sell_commission", "stamp_tax",
                               "buy_transfer_fee", "sell_transfer_fee",
                               "buy_slippage", "sell_slippage", "fixed_fee")}
    for t in trades:
        b = F.order_buy_cost(int(t["shares"]), float(t["entry_price"]), cfg)
        s = F.order_sell_proceeds(int(t["shares"]), float(t["exit_price"]), cfg)
        if b.get("valid"):
            totals["buy_commission"] += b["commission"]
            totals["buy_transfer_fee"] += b["transfer"]
            totals["buy_slippage"] += b["slippage"]
            totals["fixed_fee"] += b["fixed"]
        if s.get("valid"):
            totals["sell_commission"] += s["commission"]
            totals["stamp_tax"] += s["stamp_tax"]
            totals["sell_transfer_fee"] += s["transfer"]
            totals["sell_slippage"] += s["slippage"]
            totals["fixed_fee"] += s["fixed"]
    totals["total"] = round(sum(totals.values()), 2)
    return {k: round(v, 2) for k, v in totals.items()}


def simulate_decisions(code: str, df, decisions: list[dict], cfg, cash: float) -> dict:
    """Simulate approved max-price orders in the existing shared-cash portfolio."""
    orders = []
    entry_skips = Counter()
    for d in decisions:
        if not d.get("approved_for_simulation"):
            continue
        t = int(d["t_index"])
        h = int(d["horizon"])
        if t + 1 >= len(df) or max(t + h, t + 2) >= len(df):
            entry_skips["no_mature_exit_bar"] += 1
            continue
        row = df.iloc[t + 1]
        open_price = float(row["open"])
        low_price = float(row["low"])
        max_buy = float(d["buy_high"])
        if open_price > max_buy + 1e-9:
            if low_price <= max_buy + 1e-9:
                entry_skips["open_above_max_buy_touch_not_assumed_fill"] += 1
            else:
                entry_skips["open_above_max_buy_no_touch"] += 1
            continue
        orders.append({
            "code": code, "strategy": "%s|T+%d|%s" % (d["model"], h, d["risk_quantile"]),
            "horizon": h, "prediction_date": d["prediction_date"],
            "sample_id": d["sample_id"], "entry_date": str(row["date"])[:10],
            "deadline_date": str(df["date"].iloc[max(t + h, t + 2)])[:10],
            "entry_open_raw": open_price, "tp": (d.get("sell") or {}).get("take_profit_1"),
            "stop": d.get("stop_ref"), "entry_ok": True,
            "prediction_label_date": d.get("label_date"),
            "earliest_exit_date": str(df["date"].iloc[t + 2])[:10],
            "algorithm_version": d.get("model_version"),
            "decision_shares_at_max_buy": d.get("order_shares"),
            "decision_buy_high": max_buy,
        })

    if not orders:
        port = {"status": "NO_TRADES", "trades": [], "open_positions": [],
                "unfilled": {}, "equity_curve": [],
                "metrics": {"status": "NO_TRADES", "n_orders": 0, "n_trades": 0,
                            "n_entries": 0, "fill_rate": None}}
    else:
        port = portfolio.simulate_portfolio(
            orders, {code: df}, {code: []}, cfg, initial_cash=cash, max_positions=1,
            liquidate_at_end=True, allocation_mode="equal_weight_strict",
            equal_weight_targets=1,
        )

    trades = port.get("trades") or []
    opens = port.get("open_positions") or []
    metrics = dict(port.get("metrics") or {})
    pnls = [t.get("net_pnl") for t in trades]
    rets = [t.get("net_return") for t in trades]
    approved_count = sum(1 for d in decisions if d.get("approved_for_simulation"))
    n_entries = int(metrics.get("n_entries") or 0)
    entry_fill_rate = metrics.get("fill_rate")
    approved_fill_rate = (round(n_entries / approved_count, 4)
                          if approved_count else None)
    metrics.update({
        "decision_count": len(decisions),
        "approved_decision_count": approved_count,
        "entry_order_count": len(orders),
        "entry_skip_count": sum(entry_skips.values()),
        "entry_skip_reasons": dict(entry_skips),
        "portfolio_unfilled_by_reason": dict(port.get("unfilled") or {}),
        "closed_trade_net_pnl_p10": execution._quantile(pnls, 0.10),
        "closed_trade_net_pnl_p50": execution._quantile(pnls, 0.50),
        "closed_trade_net_pnl_p90": execution._quantile(pnls, 0.90),
        "closed_trade_net_return_p10": execution._quantile(rets, 0.10),
        "closed_trade_net_return_p50": execution._quantile(rets, 0.50),
        "closed_trade_net_return_p90": execution._quantile(rets, 0.90),
        "exit_reason_counts": dict(Counter(str(t.get("exit_reason")) for t in trades)),
        "costs_closed_trades": _cost_totals(trades, cfg),
        "fill_rate_of_entry_orders": entry_fill_rate,
        "fill_rate_of_approved_decisions": approved_fill_rate,
        "unfilled_rate_of_approved_decisions": (round(1.0 - approved_fill_rate, 4)
                                                if approved_fill_rate is not None else None),
        "unfilled_rate_of_entry_orders": (round(1.0 - entry_fill_rate, 4)
                                          if entry_fill_rate is not None else None),
        "execution_price_basis": "qfq OHLC; next-open entry only when open<=buy_high; "
                                  "intraday touch after a higher open is not assumed filled",
        "portfolio_semantics": "one shared 100k cash account, max one position, qfq panel; "
                                "not independent full-cash overlapping trades",
    })
    scenarios = {}
    for key in ("p10_net_return", "p50_net_return", "p90_net_return",
                "p10_net_profit", "p50_net_profit", "p90_net_profit"):
        scenarios[key] = execution._quantile([d.get(key) for d in decisions if d.get(key) is not None],
                                             0.50)
    if not trades and not opens and metrics.get("final_equity") is None:
        # No order reached the shared-cash portfolio, so this independent
        # strategy account stayed in cash.  Zero PnL is factual; win rate,
        # profit factor and annualized return remain not applicable.
        metrics.update({
            "initial_cash": round(float(cash), 2),
            "final_equity": round(float(cash), 2),
            "cumulative_return": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
            "total_realized_pnl": 0.0,
            "total_unrealized_pnl": 0.0,
            "total_pnl_realized_plus_unrealized": 0.0,
            "win_rate": None,
            "profit_factor": None,
            "avg_trade_net_return": None,
            "cash_only_no_position": True,
        })
    else:
        metrics["cash_only_no_position"] = bool(not trades and not opens)
    metrics["decision_scenario_medians"] = scenarios
    return {"metrics": metrics, "trades": trades, "open_positions": opens,
            "equity_curve": port.get("equity_curve") or [], "orders": orders}


def quantile_sensitivity(decisions: list[dict]) -> dict:
    """Measure whether P50/P75/P90/P95 actually change solver outputs."""
    grouped = defaultdict(dict)
    for d in decisions:
        grouped[d["sample_id"]][d["risk_quantile"]] = d
    compared = 0
    buy_changed = 0
    stop_changed = 0
    examples = []
    for sample_id, by_q in grouped.items():
        if not all(q in by_q for q in ("p75", "p90", "p95")):
            continue
        rows = [by_q[q] for q in ("p75", "p90", "p95")]
        if not all(r.get("mae_quantile_used") for r in rows):
            continue
        compared += 1
        buys = {r.get("buy_high") for r in rows}
        stops = {r.get("stop_ref") for r in rows}
        if len(buys) > 1:
            buy_changed += 1
        if len(stops) > 1:
            stop_changed += 1
        if (len(buys) > 1 or len(stops) > 1) and len(examples) < 10:
            examples.append({
                "sample_id": sample_id,
                "prediction_date": rows[0]["prediction_date"],
                "model": rows[0]["model"], "horizon": rows[0]["horizon"],
                "values": {q: {"mae": by_q[q].get("mae_used"),
                               "buy_high": by_q[q].get("buy_high"),
                               "stop_ref": by_q[q].get("stop_ref"),
                               "decision_status": by_q[q].get("decision_status")}
                           for q in ("p75", "p90", "p95")},
            })
    return {
        "compared_sample_count": compared,
        "buy_high_changed_count": buy_changed,
        "stop_ref_changed_count": stop_changed,
        "interpretation": ("MAE enters max(alpha*volatility, mae); if outputs do not change, "
                            "the volatility/other constraint is binding for that sample."),
        "examples": examples,
    }


def common_date_evaluation_samples(samples: list[dict]):
    """Restrict accuracy comparisons to identical prediction dates per horizon."""
    by_horizon = defaultdict(lambda: defaultdict(set))
    for s in samples:
        by_horizon[int(s["horizon"])][str(s["model"])].add(str(s["prediction_date"]))
    common = {}
    for h, by_model in by_horizon.items():
        date_sets = list(by_model.values())
        dates = set.intersection(*date_sets) if date_sets else set()
        common[h] = dates
    filtered = [s for s in samples
                if str(s["prediction_date"]) in common[int(s["horizon"])]]
    alignment = {}
    for h in sorted(common):
        dates = sorted(common[h])
        alignment["T+%d" % h] = {
            "common_prediction_dates": len(dates),
            "start": dates[0] if dates else None,
            "end": dates[-1] if dates else None,
            "raw_dates_by_model": {model: len(values)
                                   for model, values in sorted(by_horizon[h].items())},
        }
    return filtered, alignment


def summarize_risk_groups(samples: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for s in samples:
        if s.get("path_mae") is None:
            continue
        key = (s["model"], int(s["horizon"]), str(s.get("artifact_id") or ""))
        groups[key].append(s)
    out = []
    for key, rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        current = rows[-1]
        stats = oos_agg._mae_risk_stats([_risk_record(s) for s in rows], identity=_identity(current))
        out.append({
            "model": current["model"], "horizon": current["horizon"],
            "model_version": current.get("model_version"),
            "feature_version": current.get("feature_version"),
            "artifact_id": current.get("artifact_id"),
            "calibration_version": current.get("calibration_version"),
            "sample_count": stats.get("sample_count"),
            "sample_period": stats.get("sample_period"),
            "calculation_version": stats.get("calculation_version"),
            "version_consistent": stats.get("version_consistent"),
            "identity_consistent": stats.get("identity_consistent"),
            "quantile_reliable": stats.get("quantile_reliable"),
            "mean": stats.get("mean"), "p50": stats.get("p50"),
            "p75": stats.get("p75"), "p90": stats.get("p90"), "p95": stats.get("p95"),
            "source": "historical_replay_oos_path_mae",
            "oos_eligible": False,
        })
    return out



def _decision_worker(job):
    s, stats, quantiles, capital = job
    rows = []
    for q in quantiles:
        d = decide_sample(s, stats, q, capital)
        d["t_index"] = int(s["t_index"])
        rows.append(d)
    return rows


def run_code_samples(code: str, df, samples: list[dict], evaluation_start: str,
                     capital: float = 100000.0, quantiles=RISK_QUANTILES,
                     progress=None, workers: int = 1,
                     decision_checkpoint: str | None = None,
                     use_decision_cache: bool = False) -> dict:
    """Run causal MAE binding, decisions and portfolio simulations for one code."""
    valid = [s for s in samples if s.get("pred_targets")]
    eval_samples = [s for s in valid if str(s["prediction_date"]) >= evaluation_start]
    warmup = [s for s in valid if str(s["prediction_date"]) < evaluation_start]

    # Each artifact gets its own prior-sample list.  A refit creates a new
    # artifact_id and therefore cannot inherit another artifact's MAE history.
    groups = defaultdict(list)
    jobs = []
    ordered = sorted(valid, key=lambda s: (s["prediction_date"], s["model"], s["horizon"]))
    for i, s in enumerate(ordered):
        key = (s["model"], int(s["horizon"]), s.get("artifact_id"))
        prior = groups[key]
        stats = build_causal_risk_stats(prior, s)
        if str(s["prediction_date"]) >= evaluation_start:
            jobs.append((s, stats, tuple(quantiles), capital))
        prior.append(s)
        if progress and i and i % 500 == 0:
            progress(i, len(ordered))

    decisions = []
    if use_decision_cache and decision_checkpoint and os.path.exists(decision_checkpoint):
        with open(decision_checkpoint, "rb") as f:
            decisions = pickle.load(f)
        if progress:
            progress(len(jobs), len(jobs))
    else:
        workers = max(1, int(workers))
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for i, rows in enumerate(pool.map(_decision_worker, jobs, chunksize=4), 1):
                    decisions.extend(rows)
                    if progress and i % 100 == 0:
                        progress(i, len(jobs))
        else:
            for i, job in enumerate(jobs, 1):
                decisions.extend(_decision_worker(job))
                if progress and i % 100 == 0:
                    progress(i, len(jobs))
        decisions.sort(key=lambda d: (d["prediction_date"], d["model"], d["horizon"],
                                      d["risk_quantile"]))
        if decision_checkpoint:
            os.makedirs(os.path.dirname(decision_checkpoint), exist_ok=True)
            with open(decision_checkpoint, "wb") as f:
                pickle.dump(decisions, f, protocol=pickle.HIGHEST_PROTOCOL)

    cfg = F.TradingCostConfig()
    strategies = {}
    by_strategy = defaultdict(list)
    for d in decisions:
        by_strategy[(d["model"], d["horizon"], d["risk_quantile"])].append(d)
    for (model, h, q), rows in sorted(by_strategy.items()):
        key = "%s|T+%d|%s" % (model, h, q)
        strategies[key] = simulate_decisions(code, df, rows, cfg, capital)

    return {
        "evaluation_samples": eval_samples,
        "warmup_sample_count": len(warmup),
        "decisions": decisions,
        "risk_groups": summarize_risk_groups(eval_samples),
        "strategies": strategies,
    }
