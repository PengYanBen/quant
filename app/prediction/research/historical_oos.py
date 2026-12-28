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

import pandas as pd

from ..decision import decision_builder, risk_analyzer, field_diagnostics as FD
from ..decision import formulas as F
from ..models.statistical import baseline
from ..oos_evaluation import aggregation_service as oos_agg
from . import core, execution, portfolio

TRACK = "HISTORICAL_REPLAY_OOS"
CALCULATION_VERSION = "hist_replay_path_mae_v1"
SAMPLE_DATE_CONTRACT_VERSION = "hist_sample_date_contract_v2"
DECISION_DIAGNOSTICS_VERSION = "hist_decision_diagnostics_v3"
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


def build_corp_actions(code, dividends_df) -> list:
    """P0-01：把 baostock 分红送转表转成 portfolio 需要的公司行为列表。

    返回 [{ex_date, share_multiplier, cash_per_share}]；送股(dividStocksPs)+转增(dividReserveToStockPs)
    并入 share_multiplier；现金分红(dividCashPsBeforeTax, 每股税前) 记 cash_per_share，实际派现税由组合层扣除。
    取到但无分红 -> 返回 []（合法：无公司行为）。取数失败由调用方在拿到 None/异常时区分并阻断。
    """
    if dividends_df is None or len(dividends_df) == 0:
        return []
    out = []
    seen = set()

    def _f(x):
        try:
            v = float(x)
            return v if v == v else 0.0
        except Exception:
            return 0.0

    for _, r in dividends_df.iterrows():
        ex = r.get("dividOperateDate")
        if ex is None:
            continue
        try:
            ex_ds = str(pd.Timestamp(ex).date())
        except Exception:
            continue
        if ex_ds in ("NaT", "None", ""):
            continue
        cash = _f(r.get("dividCashPsBeforeTax"))
        stocks = _f(r.get("dividStocksPs"))
        reserve = _f(r.get("dividReserveToStockPs"))
        mult = 1.0 + stocks + reserve
        key = (ex_ds, round(cash, 8), round(mult, 8))
        if key in seen:
            continue
        seen.add(key)
        out.append({"ex_date": ex_ds, "share_multiplier": round(mult, 8),
                    "cash_per_share": round(cash, 8)})
    out.sort(key=lambda a: a["ex_date"])
    return out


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
        s["date_contract_version"] = SAMPLE_DATE_CONTRACT_VERSION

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
        # P0-02：预测目标日与计划退出日必须严格一致，或明确 BLOCKED。
        # 买入=预测日次一交易日(t+1)；T+1 规则下最早卖出=t+2。故 horizon=1 的目标日(t+1)=买入日，
        # 不可当日卖出、也无与退出日匹配的预测分布 -> 不可交易。仅 horizon>=2 时 目标日(t+h)>=t+2。
        s["prediction_target_date"] = str(df["date"].iloc[t + h])[:10] if (t + h) < n else None
        s["entry_date"] = s.get("execution_date")
        s["earliest_exit_date"] = str(df["date"].iloc[t + 2])[:10] if (t + 2) < n else None
        s["prediction_horizon"] = int(h)
        s["holding_horizon"] = int(h - 1) if h >= 2 else None
        s["tradable"] = bool(h >= 2 and (t + h) < n)
        s["planned_exit_date"] = (str(df["date"].iloc[t + h])[:10]
                                  if (h >= 2 and (t + h) < n) else None)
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
    """Run production risk -> buy -> sell builders for one replay sample.

    Only diagnostic metadata is added here. Prices, shares, costs and P&L are
    still produced exclusively by risk_analyzer/decision_builder/formulas.
    """
    rp = dict(RESEARCH_RISK_PARAMS)
    if risk_params:
        rp.update(risk_params)
    if quantile != "mean":
        rp["mae_quantile"] = quantile
    hpred = _hpred(s, stats)
    risk = risk_analyzer.analyze(hpred, rp, require_provenance=False)
    h = int(s["horizon"])
    # label_date is the core prediction target for this horizon. Accept it as
    # a compatibility fallback for pre-contract caches, but never overwrite a
    # conflicting explicit planned_exit_date.
    target = s.get("prediction_target_date") or s.get("label_date")
    planned = s.get("planned_exit_date")
    if h >= 2 and not planned:
        planned = target
    earliest = s.get("earliest_exit_date")
    holding_horizon = s.get("holding_horizon")
    if holding_horizon is None and h >= 2:
        holding_horizon = h - 1
    date_match = bool(h >= 2 and target and planned and str(target) == str(planned))
    contract = {
        "prediction_date": s.get("prediction_date"),
        "entry_date": s.get("execution_date"),
        "entry_date_planned": s.get("execution_date"),
        "earliest_exit_date": earliest,
        "prediction_target_date": target,
        "planned_exit_date": planned,
        "prediction_horizon": h,
        "holding_horizon": holding_horizon,
        "tradable": bool(h >= 2 and target and planned and date_match),
        "date_match": date_match,
        "target_source": "prediction_target_date" if s.get("prediction_target_date") else "label_date_legacy",
        "rule": "T 日预测；T+1 入场；最早 T+2 卖出；退出分布须与预测目标日一致",
    }
    oos_ctx = {
        "status": "HISTORICAL_REPLAY_ONLY", "sample_count": 0,
        "historical_replay_sample_count": stats.get("sample_count"),
        "note": "历史 replay MAE 不是生产前向 OOS 样本",
    }
    out = {
        "sample_id": s["sample_id"], "code": s["code"],
        "prediction_date": s["prediction_date"], "label_date": s.get("label_date"),
        "entry_date": s.get("execution_date"), "planned_exit_date": planned,
        "horizon": h, "model": s["model"],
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
        "prediction_horizon": h,
        "holding_horizon": holding_horizon,
        "prediction_target_date": target,
        "entry_date_planned": s.get("execution_date"),
        "earliest_exit_date": earliest,
        "tradable": contract["tradable"],
        "date_match": date_match,
        "date_contract": contract,
        "approval_block_reason": None,
    }

    def apply_diag(buy_obj, sell_obj, block_code=None):
        diag = FD.diagnose_fields(
            risk=risk, buy=buy_obj, sell=sell_obj or {}, horizon=h,
            date_contract=contract, oos=oos_ctx,
            calibration={"status": CALIBRATION_VERSION},
            entry_validation=hpred.get("entry_validation") or {},
            expected_distribution=bool(buy_obj.get("distribution_method")
                                       and buy_obj.get("distribution_weights")),
            entry_block_code=block_code)
        out["field_status"] = diag["field_status"]
        out["blocked_fields"] = diag["blocked_fields"]
        return diag

    if risk.get("status") != "OK":
        code = FD.risk_reason_code((risk.get("reasons") or [None])[0])
        out["buy_reason"] = "risk_evidence_insufficient"
        out["approval_block_reason"] = code
        apply_diag({}, {}, code)
        return out

    buy = decision_builder.build_buy(
        float(s["current_close"]), hpred, risk, rp, F.TradingCostConfig(),
        cost_evidence=None, market_rule_evidence=None, capital=capital,
        prev_close=float(s["current_close"]), board="main", is_st=False,
        base_time=s["prediction_date"],
    )
    plan = buy.get("buy_price_plan") or {}
    diagnostic_buy = {
        **buy, **plan,
        "reasonable_buy_low": buy.get("buy_low"),
        "max_acceptable_buy_price": buy.get("buy_high"),
    }
    trace = buy.get("solve_trace") or {}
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
        "expected_net_return": buy.get("expected_net_return"),
        "expected_net_profit": buy.get("expected_net_profit"),
        "expected_basis": buy.get("expected_basis"),
        "executable_reasons": buy.get("executable_reasons"),
        "p10_risk": buy.get("p10_risk"),
        "solve_trace_summary": {
            k: trace.get(k) for k in
            ("evaluated", "found", "verified", "rejection_counts", "last_rejection")
        } if trace else None,
        "mae_risk_provenance": buy.get("mae_risk_provenance"),
    })
    approved = bool(
        buy.get("feasible") and buy.get("p10_risk_ok")
        and buy.get("decision_status") not in ("NA", "BLOCKED", "INSUFFICIENT_EVIDENCE")
        and buy.get("buy_high") is not None and buy.get("order_shares")
    )
    out["approved_for_simulation"] = approved
    if not approved:
        if not buy.get("feasible") or buy.get("p10_risk_ok") is False:
            block_code = FD.buy_failure_code(buy)
        else:
            block_code = "BUY_CONSTRAINTS_NOT_SATISFIED"
        out["approval_block_reason"] = block_code
        apply_diag(diagnostic_buy, {}, block_code)
        return out

    sell = decision_builder.build_sell(
        float(buy["buy_high"]), hpred, int(buy["order_shares"]),
        F.TradingCostConfig(), buy.get("stop_ref"),
        trade_date=s["prediction_date"], risk=risk, buy=buy,
        date_contract=contract, oos=oos_ctx,
        calibration={"status": CALIBRATION_VERSION})
    tranches = sell.get("exit_tranches")
    if isinstance(tranches, dict):
        tranches["evidence_track"] = TRACK
        tranches["recommended_shares"] = None
        tranches["quantity_status"] = "BLOCKED_NO_VALIDATED_SELL_RATIO"
        if tranches.get("status") == "BLOCKED":
            tranches["reason"] = (
                "No validated sell-allocation ratio; historical replay does not "
                "hardcode 50/50 or any other split. Actual backtest exits the whole "
                "position by stop/T+1-compliant TP/time rule.")
    out["sell"] = {
        "status": sell.get("status"),
        "reasons": sell.get("reasons"),
        "stop_loss_price": sell.get("stop_loss_price"),
        "breakeven_sell_price": sell.get("breakeven_sell_price"),
        "preferred_sell_price": sell.get("preferred_sell_price"),
        "take_profit_1": sell.get("take_profit_1"),
        "take_profit_2": sell.get("take_profit_2"),
        "take_profit_2_verified": sell.get("take_profit_2_verified"),
        "tp2_validation_status": sell.get("tp2_validation_status"),
        "time_exit_date": sell.get("time_exit_date"),
        "scenario_pnl": sell.get("scenario_pnl"),
        "net_profit_breakdown": sell.get("net_profit_breakdown"),
        "exit_tranches": sell.get("exit_tranches"),
        "risk_notes": sell.get("risk_notes"),
        "field_status": sell.get("field_status"),
        "blocked_fields": sell.get("blocked_fields"),
        "date_contract": contract,
    }

    gate_code = None
    if h == 1:
        gate_code = "BLOCKED_HORIZON_T1"
        out["buy_reason"] = "t_plus_1_prediction_not_tradable_same_day_no_matching_exit_distribution"
    elif not date_match:
        gate_code = "EXIT_DISTRIBUTION_MISMATCH"
        out["buy_reason"] = (
            "planned_exit(%s)!=prediction_target(%s):refuse_mismatched_exit_distribution"
            % (planned, target))
    if gate_code:
        out["approved_for_simulation"] = False
        out["approval_block_reason"] = gate_code
        contract["tradable"] = False
        contract["date_match"] = date_match
        apply_diag(diagnostic_buy, out["sell"], None)
        out["sell"]["field_status"] = out["field_status"]
        out["sell"]["blocked_fields"] = {
            k: v for k, v in out["blocked_fields"].items() if k.startswith("sell.")
        }
    else:
        out["approval_block_reason"] = "APPROVED"
        apply_diag(diagnostic_buy, out["sell"], None)
    return out


def summarize_decision_diagnostics(decisions: list[dict]) -> dict:
    """Aggregate exact decision gates and per-field reason codes for export."""
    total = len(decisions)
    risk_reasons = Counter()
    approval = Counter()
    by_model = defaultdict(Counter)
    by_horizon = defaultdict(Counter)
    by_risk_quantile = defaultdict(Counter)
    field_reasons = defaultdict(Counter)
    solver_rejections = Counter()
    for d in decisions:
        for reason in d.get("risk_reasons") or []:
            risk_reasons[str(reason)] += 1
        gate = str(d.get("approval_block_reason") or
                   ("APPROVED" if d.get("approved_for_simulation") else "UNKNOWN"))
        approval[gate] += 1
        by_model[str(d.get("model"))][gate] += 1
        by_horizon["T+%s" % d.get("horizon")][gate] += 1
        by_risk_quantile[str(d.get("risk_quantile"))][gate] += 1
        for path, item in (d.get("blocked_fields") or {}).items():
            field_reasons[path][str(item.get("reason_code") or "UNKNOWN")] += 1
        if not d.get("buy_feasible"):
            counts = ((d.get("solve_trace_summary") or {}).get("rejection_counts") or {})
            for reason, count in counts.items():
                solver_rejections[str(reason)] += int(count)
    return {
        "decision_count": total,
        "unique_sample_count": len({d.get("sample_id") for d in decisions}),
        "approved_count": sum(1 for d in decisions if d.get("approved_for_simulation")),
        "risk_status_counts": dict(Counter(str(d.get("risk_status")) for d in decisions)),
        "buy_feasible_counts": dict(Counter(str(d.get("buy_feasible")) for d in decisions)),
        "approval_block_counts": dict(approval.most_common()),
        "by_model": {k: dict(v.most_common()) for k, v in sorted(by_model.items())},
        "by_horizon": {k: dict(v.most_common()) for k, v in sorted(by_horizon.items())},
        "by_risk_quantile": {k: dict(v.most_common()) for k, v in sorted(by_risk_quantile.items())},
        "risk_reason_counts": dict(risk_reasons.most_common()),
        "blocked_field_reason_counts": {
            path: dict(counts.most_common())
            for path, counts in sorted(field_reasons.items())
        },
        "infeasible_solver_rejection_counts": dict(solver_rejections.most_common()),
        "semantics": ("approval_block_counts identifies the first terminal gate; "
                      "a decision may also have independent lower-bound/TP2/ratio blockers"),
    }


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


def simulate_decisions(code: str, df, decisions: list[dict], cfg, cash: float,
                       raw_df=None, corp_actions=None) -> dict:
    """Simulate approved max-price orders in the existing shared-cash portfolio.

    P0-01：执行/持仓/资金账本使用**原始未复权 OHLC**(raw_df) + 公司行为(corp_actions)；
    qfq(df) 仅用于生成预测/决策价水平，按预测日 qfq→raw 比例换算成真实价格后再撮合。
    raw_df 缺省时退回 legacy qfq 面板(conv=1)，metrics 标注 execution_price_basis。
    """
    use_raw = raw_df is not None and len(raw_df) > 0
    panel_df = raw_df if use_raw else df
    entry_skips = Counter()
    qfq_close_by_date = {}
    for _, r in df.iterrows():
        qfq_close_by_date[str(pd.Timestamp(r["date"]))[:10]] = float(r["close"])
    raw_bar_by_date = {}
    if use_raw:
        for _, r in raw_df.iterrows():
            raw_bar_by_date[str(pd.Timestamp(r["date"]))[:10]] = {
                "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r.get("volume", 0.0) or 0.0)}
    corp = corp_actions if corp_actions is not None else {}
    orders = []
    for d in decisions:
        if not d.get("approved_for_simulation"):
            continue
        t = int(d["t_index"]); h = int(d["horizon"])
        if t + 1 >= len(df) or (t + h) >= len(df):
            entry_skips["no_mature_exit_bar"] += 1
            continue
        pred_date = str(pd.Timestamp(df["date"].iloc[t]))[:10]
        entry_date = str(pd.Timestamp(df["date"].iloc[t + 1]))[:10]
        deadline_date = str(pd.Timestamp(df["date"].iloc[max(t + h, t + 2)]))[:10]
        earliest_exit = str(pd.Timestamp(df["date"].iloc[t + 2]))[:10]
        conv = 1.0
        if use_raw:
            rc = raw_bar_by_date.get(pred_date, {}).get("close")
            qc = qfq_close_by_date.get(pred_date)
            if not rc or not qc:
                entry_skips["raw_qfq_unavailable_at_prediction"] += 1
                continue
            conv = float(rc) / float(qc)
            bar_e = raw_bar_by_date.get(entry_date)
            if bar_e is None:
                entry_skips["raw_entry_bar_missing"] += 1
                continue
            open_price = bar_e["open"]; low_price = bar_e["low"]
        else:
            row = df.iloc[t + 1]
            open_price = float(row["open"]); low_price = float(row["low"])
        max_buy = float(d["buy_high"]) * conv
        if open_price > max_buy + 1e-9:
            if low_price <= max_buy + 1e-9:
                entry_skips["open_above_max_buy_touch_not_assumed_fill"] += 1
            else:
                entry_skips["open_above_max_buy_no_touch"] += 1
            continue
        _tp = (d.get("sell") or {}).get("take_profit_1")
        _stop = d.get("stop_ref")
        orders.append({
            "code": code, "strategy": "%s|T+%d|%s" % (d["model"], h, d["risk_quantile"]),
            "horizon": h, "prediction_date": d["prediction_date"],
            "sample_id": d["sample_id"], "entry_date": entry_date,
            "deadline_date": deadline_date,
            "entry_open_raw": open_price,
            "tp": (float(_tp) * conv if _tp is not None else None),
            "stop": (float(_stop) * conv if _stop is not None else None),
            "entry_ok": True,
            "prediction_label_date": d.get("label_date"),
            "prediction_target_date": d.get("prediction_target_date"),
            "planned_exit_date": d.get("planned_exit_date"),
            "earliest_exit_date": earliest_exit,
            "algorithm_version": d.get("model_version"),
            "decision_shares_at_max_buy": d.get("order_shares"),
            "decision_buy_high": float(d["buy_high"]),
            "qfq_to_raw_conv": round(conv, 6),
        })

    if not orders:
        port = {"status": "NO_TRADES", "trades": [], "open_positions": [],
                "unfilled": {}, "equity_curve": [],
                "metrics": {"status": "NO_TRADES", "n_orders": 0, "n_trades": 0,
                            "n_entries": 0, "fill_rate": None}}
    else:
        port = portfolio.simulate_portfolio(
            orders, {code: panel_df}, corp, cfg, initial_cash=cash, max_positions=1,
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
    basis = ("raw 未复权 OHLC + 公司行为(现金分红入现金/送转调整持股与止盈止损); "
             "qfq 仅用于预测; 决策价按预测日 qfq->raw 比例换算真实价格后撮合"
             if use_raw else
             "qfq OHLC(fallback, 未接入 raw/公司行为); next-open entry only when open<=buy_high; "
             "intraday touch after higher open is not assumed filled")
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
        "execution_price_basis": basis,
        "trading_data_source": ("raw+corphandled" if use_raw else "qfq_fallback"),
        "portfolio_semantics": ("one shared cash account, max one position, %s panel; "
                                "not independent full-cash overlapping trades"
                                % ("raw+corp" if use_raw else "qfq")),
    })
    scenarios = {}
    for key in ("p10_net_return", "p50_net_return", "p90_net_return",
                "p10_net_profit", "p50_net_profit", "p90_net_profit"):
        scenarios[key] = execution._quantile([d.get(key) for d in decisions if d.get(key) is not None],
                                             0.50)
    if not trades and not opens and metrics.get("final_equity") is None:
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
                     use_decision_cache: bool = False,
                     raw_df=None, corp_actions=None) -> dict:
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
        strategies[key] = simulate_decisions(code, df, rows, cfg, capital,
                                             raw_df=raw_df, corp_actions=corp_actions)

    return {
        "evaluation_samples": eval_samples,
        "warmup_sample_count": len(warmup),
        "decisions": decisions,
        "risk_groups": summarize_risk_groups(eval_samples),
        "decision_diagnostics": summarize_decision_diagnostics(decisions),
        "strategies": strategies,
    }
