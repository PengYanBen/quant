#!/usr/bin/env python3
"""Run real-data historical walk-forward OOS and decision replay.

Example:
    .venv/Scripts/python.exe scripts/run_historical_oos_replay.py --codes 600000

Outputs full audit JSON under data/research/historical_oos/ and a compact
summary under docs/historical_oos/ when --docs-output is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.research import baostock_source as baostock
from app.prediction.research import core, historical_oos as ho, lgbm_research as lgbm
from app.prediction.research.walkforward_ui import (
    build_trade_details,
    build_validation_series,
)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return str(obj)
    return str(obj)


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=_json_default)


def _date_index(df, value):
    dates = [str(x)[:10] for x in df["date"]]
    for i, x in enumerate(dates):
        if x >= value:
            return i
    return None


def _calendar_check(calendar, df, evaluation_start, latest_data_date):
    cal = calendar.copy()
    expected = set(cal.loc[cal["is_trading_day"] == 1, "calendar_date"].astype(str).str[:10])
    expected = {x for x in expected if evaluation_start <= x <= latest_data_date}
    actual = set(df.loc[df["date"] >= pd.Timestamp(evaluation_start), "date"].astype(str).str[:10])
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    return {
        "source": "baostock.query_trade_dates",
        "expected_trading_days_through_latest_data": len(expected),
        "stock_bars_in_evaluation_window": len(actual),
        "missing_calendar_dates_in_stock_rows": missing,
        "extra_stock_dates_vs_calendar": extra,
        "missing_interpretation": "may be suspension or missing vendor row; never forward-filled",
    }


def _compact_strategy(result):
    m = result.get("metrics") or {}
    keep = [
        "status", "initial_cash", "final_equity", "cumulative_return", "annualized_return",
        "cash_only_no_position",
        "max_drawdown", "max_drawdown_pct", "max_drawdown_duration_days", "n_days",
        "n_trades", "n_open_at_end", "n_entries", "win_rate", "profit_factor",
        "avg_trade_net_return", "total_realized_pnl", "total_unrealized_pnl",
        "total_pnl_realized_plus_unrealized", "capital_utilization", "decision_count",
        "approved_decision_count", "entry_order_count", "entry_skip_count",
        "entry_skip_reasons", "portfolio_unfilled_by_reason", "fill_rate",
        "fill_rate_of_entry_orders", "fill_rate_of_approved_decisions",
        "unfilled_rate_of_approved_decisions", "unfilled_rate_of_entry_orders",
        "closed_trade_net_pnl_p10",
        "closed_trade_net_pnl_p50", "closed_trade_net_pnl_p90",
        "closed_trade_net_return_p10", "closed_trade_net_return_p50",
        "closed_trade_net_return_p90", "exit_reason_counts", "costs_closed_trades",
        "decision_scenario_medians", "execution_price_basis", "trading_data_source", "portfolio_semantics",
    ]
    return {k: m.get(k) for k in keep}


def _example(replay, model="statistical_mc", horizon=1, quantile="p75"):
    rows = [d for d in replay["decisions"]
            if d["model"] == model and d["horizon"] == horizon
            and d["risk_quantile"] == quantile]
    approved = [d for d in rows if d.get("approved_for_simulation")]
    pool = approved or rows
    return pool[-1] if pool else None


def run_code(code, args, session):
    started = time.time()
    qfq = baostock.fetch_kline(code, args.data_start, args.end, adjust="qfq", session=session)
    if qfq is None or qfq.empty:
        return {"code": code, "status": "BLOCKED", "reason": "empty_qfq_history"}
    df = qfq.reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = str(df["date"].iloc[-1])[:10]
    calendar = baostock.fetch_trade_dates(args.evaluation_start, args.end, session=session)
    integrity = _calendar_check(calendar, df, args.evaluation_start, latest)
    nov = df[df["date"] >= pd.Timestamp(args.evaluation_start)]
    bad_ohlc = int(((nov["high"] < nov[["open", "close", "low"]].max(axis=1)) |
                    (nov["low"] > nov[["open", "close", "high"]].min(axis=1))).sum())
    integrity.update({
        "ohlc_rows_checked": int(len(nov)),
        "bad_ohlc_rows": bad_ohlc,
        "null_ohlc_rows": int(nov[["open", "high", "low", "close"]].isna().any(axis=1).sum()),
        "zero_volume_rows": int((nov["volume"] <= 0).sum()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "date_sorted": bool(df["date"].is_monotonic_increasing),
    })
    if bad_ohlc or integrity["null_ohlc_rows"] or integrity["duplicate_dates"]:
        return {"code": code, "status": "BLOCKED_DATA_INTEGRITY", "integrity": integrity}

    # P0-01：交易成交/持仓/资金账本必须使用原始未复权 OHLC(raw) + 公司行为(分红送转)；
    # 无法取得真实原始行情或公司行为 -> 阻断完整交易收益结论，不拿 qfq 冒充真实成交口径。
    raw = baostock.fetch_kline(code, args.data_start, args.end, adjust="raw", session=session)
    if raw is None or raw.empty:
        return {"code": code, "status": "BLOCKED_TRADING_DATA",
                "reason": "raw_ohlc_unavailable", "integrity": integrity}
    raw_df = raw.reset_index(drop=True).copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    try:
        _sy = int(str(args.data_start)[:4]); _ey = int(str(args.end)[:4])
        div_df = baostock.fetch_dividends_range(code, _sy, _ey, session=session)
    except Exception as e:  # noqa: BLE001
        return {"code": code, "status": "BLOCKED_TRADING_DATA",
                "reason": "corp_actions_unavailable:%s" % type(e).__name__, "integrity": integrity}
    corp_actions = {code: ho.build_corp_actions(code, div_df)}

    pred_start = _date_index(df, args.warmup_prediction_start)
    if pred_start is None:
        return {"code": code, "status": "BLOCKED", "reason": "no_prediction_window"}
    horizons = tuple(args.horizons)
    print("[%s] rows=%d latest=%s pred_start_index=%d" % (code, len(df), latest, pred_start), flush=True)
    cache_name = "%s_%s_%s_mc%d_lgb%d_refit%d_h%s.pkl" % (
        code, args.data_start, latest, args.mc_sims,
        0 if args.skip_lgbm else args.lgbm_estimators, args.refit_interval,
        "-".join(str(h) for h in horizons))
    cache_path = os.path.join(args.output_root, "sample_cache", cache_name)
    samples = None
    if args.use_sample_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            samples = pickle.load(f)
        print("[%s] reused cached samples=%d" % (code, len(samples)), flush=True)
        stale_contract = any(
            str(s.get("date_contract_version")) != ho.SAMPLE_DATE_CONTRACT_VERSION
            for s in samples)
        if stale_contract:
            # Cached prediction inputs remain valid, but derived entry/exit date
            # fields and path labels must follow the current trading contract.
            samples = ho.enrich_samples(samples, df, args.mc_sims)
            with open(cache_path, "wb") as f:
                pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
            print("[%s] re-enriched stale sample date contract=%s"
                  % (code, ho.SAMPLE_DATE_CONTRACT_VERSION), flush=True)
    if samples is None:
        base = core.generate_samples(
            df, code, "hist_oos_" + str(int(time.time())), horizons=horizons,
            models=("statistical_mc", "naive"), mc_sims=args.mc_sims,
            pred_start=pred_start, pred_end=None,
        )
        print("[%s] MC/naive samples=%d" % (code, len(base)), flush=True)
        lgb = []
        if not args.skip_lgbm:
            lgb = lgbm.generate_lightgbm_samples(
                df, code, "hist_oos_" + str(int(time.time())), horizons=horizons,
                pred_start=pred_start, pred_end=None, refit_interval=args.refit_interval,
                min_train=120, n_estimators=args.lgbm_estimators,
            )
            print("[%s] LightGBM samples=%d" % (code, len(lgb)), flush=True)
        samples = ho.enrich_samples(base + lgb, df, args.mc_sims)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    # Decision outputs depend on the evaluation cutoff, capital, risk rules and
    # MAE calculation version. Keep those dimensions in the checkpoint key so
    # --use-decision-cache cannot reuse another study window's decisions.
    decision_key = hashlib.sha256(json.dumps({
        "evaluation_start": args.evaluation_start,
        "capital": args.capital,
        "risk_params": ho.RESEARCH_RISK_PARAMS,
        "risk_quantiles": list(ho.RISK_QUANTILES),
        "calculation_version": ho.CALCULATION_VERSION,
        "calibration_version": ho.CALIBRATION_VERSION,
        "sample_date_contract_version": ho.SAMPLE_DATE_CONTRACT_VERSION,
        "decision_diagnostics_version": ho.DECISION_DIAGNOSTICS_VERSION,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    decision_checkpoint = cache_path + ".decisions-" + decision_key + ".pkl"
    replay = ho.run_code_samples(
        code, df, samples, args.evaluation_start, capital=args.capital,
        progress=lambda i, n: print("[%s] decision progress %d/%d" % (code, i, n), flush=True),
        workers=args.workers,
        decision_checkpoint=decision_checkpoint,
        use_decision_cache=args.use_decision_cache,
        raw_df=raw_df, corp_actions=corp_actions,
    )
    eval_samples = replay["evaluation_samples"]
    accuracy_samples, accuracy_alignment = ho.common_date_evaluation_samples(eval_samples)
    accuracy = core.evaluate_accuracy(accuracy_samples)
    eval_dates = sorted(s["prediction_date"] for s in eval_samples)
    label_dates = sorted(s["label_date"] for s in eval_samples)
    training = {}
    for s in eval_samples:
        if s["model"] != "lightgbm":
            continue
        key = s["artifact_id"]
        training[key] = {
            "training_window_start": s.get("training_window_start"),
            "training_window_end": s.get("training_window_end"),
            "training_sample_count": s.get("training_sample_count"),
            "feature_version": s.get("feature_version"),
            "model_version": s.get("model_version"),
        }

    decisions = replay["decisions"]
    future_leaks = [d["sample_id"] for d in decisions
                    if d.get("mae_known_label_max_date")
                    and d["mae_known_label_max_date"] > d["prediction_date"]]
    train_leaks = [s["sample_id"] for s in eval_samples if s["model"] == "lightgbm"
                   and str(s.get("training_window_end") or "") > s["prediction_date"]]
    cutoff_bad = [s["sample_id"] for s in eval_samples
                  if s.get("prediction_input_max_date") != s["prediction_date"]
                  or s.get("data_cutoff") != s["prediction_date"]]

    report = {
        "code": code, "status": "OK",
        "data": {
            "source": qfq.attrs.get("source"), "adjust": qfq.attrs.get("adjust"),
            "requested_start": args.data_start, "requested_end": args.end,
            "actual_date_min": str(df["date"].iloc[0])[:10], "actual_date_max": latest,
            "rows_total_including_warmup": int(len(df)),
            "sha256": hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest(),
            "raw_adjust": raw.attrs.get("adjust"),
            "raw_date_min": str(raw_df["date"].iloc[0])[:10],
            "raw_date_max": str(raw_df["date"].iloc[-1])[:10],
            "raw_sha256": hashlib.sha256(raw_df.to_csv(index=False).encode("utf-8")).hexdigest(),
            "raw_rows": int(len(raw_df)),
            "dividend_source": (div_df.attrs.get("source") if hasattr(div_df, "attrs") else None),
            "dividend_rows": int(len(div_df)),
            "corp_actions": corp_actions.get(code, []),
            "fetched_at_unix": qfq.attrs.get("fetched_at"),
            "baostock_version": qfq.attrs.get("baostock_version"),
            "calendar_and_integrity": integrity,
            "pit_limitation": ("Historical bars and current qfq adjustment were fetched after the fact; "
                               "vendor availability timestamps and historical constituent status are unavailable. "
                               "Therefore this is HISTORICAL_REPLAY_OOS, not archived Strict PIT."),
        },
        "windows": {
            "feature_and_training_warmup_start": args.data_start,
            "risk_warmup_prediction_start": args.warmup_prediction_start,
            "evaluation_prediction_start": args.evaluation_start,
            "evaluation_prediction_end": eval_dates[-1] if eval_dates else None,
            "mature_label_date_min": label_dates[0] if label_dates else None,
            "mature_label_date_max": label_dates[-1] if label_dates else None,
            "warmup_sample_count_for_causal_mae": replay["warmup_sample_count"],
            "latest_calendar_date_is_not_assumed_bar": args.end,
        },
        "config": {
            "horizons": list(horizons), "mc_sims": args.mc_sims,
            "lgbm_estimators": args.lgbm_estimators,
            "lgbm_refit_interval": args.refit_interval,
            "capital": args.capital, "risk_params": ho.RESEARCH_RISK_PARAMS,
            "risk_quantiles": list(ho.RISK_QUANTILES),
            "cost_config": F_dict(),
            "prediction_data_source": "qfq",
            "trading_data_source": "raw_unadjusted_ohlc_plus_corporate_actions",
            "decision_semantics": ("max acceptable buy only; validated_entry_low absent so buy_low and "
                                   "recommended range remain BLOCKED; exit_tranches ratios remain BLOCKED"),
        },
        "accuracy_date_alignment": accuracy_alignment,
        "sample_counts": {
            "evaluation_valid_predictions": len(eval_samples),
            "by_model_horizon": dict(Counter("%s|T+%d" % (s["model"], s["horizon"]) for s in eval_samples)),
            "prediction_errors": dict(Counter("%s|T+%d:%s" % (
                s["model"], s["horizon"], (s.get("pred_error") or "unknown")[:80])
                for s in samples if not s.get("pred_targets"))),
        },
        "accuracy": accuracy,
        "risk_quantile_groups": replay["risk_groups"],
        "decision_diagnostics": replay["decision_diagnostics"],
        "mae_quantile_sensitivity": ho.quantile_sensitivity(decisions),
        "training_artifacts": training,
        "strategies": {k: _compact_strategy(v) for k, v in replay["strategies"].items()},
        "examples": {
            "latest_approved_or_latest_mc_t1_p75": _example(replay),
            "latest_mc_t3_p90": _example(replay, horizon=3, quantile="p90"),
        },
        "leakage_checks": {
            "future_mae_label_leak_count": len(future_leaks),
            "lightgbm_training_cutoff_after_prediction_count": len(train_leaks),
            "prediction_cutoff_mismatch_count": len(cutoff_bad),
            "core_rule": "statistical MC receives d.iloc[:t+1]",
            "lightgbm_rule": "training rows require i+h<=t; expanding window",
            "passed": not (future_leaks or train_leaks or cutoff_bad),
        },
        "isolation": {
            "evidence_track": ho.TRACK,
            "tags": [core.RESEARCH_TAG, core.HISTORICAL_REPLAY_TAG, ho.TRACK],
            "writes_prediction_events": False, "writes_forward_oos": False,
            "writes_collector_activation": False, "forward_oos_eligible": False,
            "separate_from_production": True,
        },
        "research_limitations": [
            "Current qfq history was downloaded after the historical dates; vendor availability timestamps are unavailable, so this is not archived Strict PIT.",
            "Earlier increments examined overlapping 600000 history and existing defaults; this round did not retune on final returns, but the study is not a pristine untouched holdout and meta-research bias remains.",
            "Portfolio execution uses raw unadjusted OHLC and the recorded corporate-action ledger; qfq is used for prediction inputs and prediction-accuracy comparison. Vendor corporate-action history may still be incomplete, and no order-book queue position or market impact is simulated.",
            "Daily OHLC cannot establish intraday touch order or queue position. A higher open followed by a limit-price touch is conservatively treated as no fill; same-day stop/tie cases use the existing stop-first rule.",
            "Sell tranche ratios are not validated and remain BLOCKED. Simulated PnL uses a whole-position stop/TP1/time exit, not a claimed optimal batch split.",
        ],
        "models_not_run": [
            {"model": name, "status": "NOT_RUN_THIS_ROUND",
             "reason": "not required for first closed-loop; no claim of performance"}
            for name in ("xgboost", "arima", "garch", "hmm", "ensemble")
        ],
        "elapsed_sec": round(time.time() - started, 1),
    }
    details = {"decisions": decisions, "strategies": replay["strategies"]}
    report["trade_details"] = build_trade_details(report, details)
    report["validation_series"] = build_validation_series(decisions, df)
    return {"report": report, "details": details, "df": df}


def F_dict():
    from app.prediction.decision import formulas as F
    return F.TradingCostConfig().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", default=["600000"])
    ap.add_argument("--data-start", default="2020-01-01")
    ap.add_argument("--evaluation-start", default="2025-01-01")
    ap.add_argument("--warmup-prediction-start", default="2024-10-01")
    # Default to the current Asia/Shanghai calendar day. Baostock returns the
    # latest completed trading bar; explicit --end pins a reproducible window.
    default_end = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    ap.add_argument("--end", default=default_end)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--mc-sims", type=int, default=200)
    ap.add_argument("--lgbm-estimators", type=int, default=60)
    ap.add_argument("--refit-interval", type=int, default=60)
    ap.add_argument("--capital", type=float, default=100000.0)
    ap.add_argument("--skip-lgbm", action="store_true")
    ap.add_argument("--use-sample-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--use-decision-cache", action="store_true")
    ap.add_argument("--output-root", default="data/research/historical_oos")
    ap.add_argument("--docs-output", default=None)
    args = ap.parse_args()

    run_id = "hist_oos_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    all_reports = []
    with baostock.BaostockSession() as session:
        for code in args.codes:
            result = run_code(code, args, session)
            report = result.get("report")
            if report is None or report.get("status") != "OK":
                blocked = report if report is not None else result
                all_reports.append(blocked)
                print("[%s] BLOCKED %s" % (code, blocked.get("reason") or blocked.get("status")), flush=True)
                continue
            details = result["details"]
            base = os.path.join(args.output_root, run_id, code)
            _write_json(os.path.join(base, "report.json"), report)
            _write_json(os.path.join(base, "details.json"), details)
            result["df"].to_csv(os.path.join(base, "qfq.csv"), index=False, encoding="utf-8-sig")
            all_reports.append(report)
            print("[%s] done samples=%d decisions=%d elapsed=%ss" % (
                code, report["sample_counts"]["evaluation_valid_predictions"],
                len(details["decisions"]), report["elapsed_sec"]), flush=True)

    combined = {"run_id": run_id, "created_at": time.time(), "reports": all_reports}
    _write_json(os.path.join(args.output_root, run_id, "summary.json"), combined)
    _write_json(os.path.join(args.output_root, "latest_summary.json"), combined)
    if args.docs_output:
        _write_json(args.docs_output, combined)
    print("RUN_ID=%s" % run_id, flush=True)
    print("SUMMARY=%s" % os.path.join(args.output_root, run_id, "summary.json"), flush=True)


if __name__ == "__main__":
    main()
