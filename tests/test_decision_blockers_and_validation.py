from __future__ import annotations

import pandas as pd

from app.prediction.decision import field_diagnostics as FD
from app.prediction.research import decision_validation as DV
from app.prediction.research import historical_oos as ho
from app.prediction.research.walkforward_ui import build_trade_details


def test_risk_failure_has_specific_field_reasons_not_generic_not_available():
    risk = {"status": "INSUFFICIENT_EVIDENCE",
            "reasons": ["mae_quantile_insufficient_samples"],
            "mae": None, "mae_sample_count": 7}
    diag = FD.diagnose_fields(risk=risk, buy={}, sell={}, horizon=2,
                              oos={}, calibration={})
    blocked = diag["blocked_fields"]
    assert blocked[FD.MAE_RISK]["reason_code"] == "MAE_SAMPLE_INSUFFICIENT"
    assert blocked[FD.MAE_RISK]["sample_count"] == 7
    assert blocked[FD.MAX_BUY]["reason_code"] == "MAE_SAMPLE_INSUFFICIENT"
    assert blocked[FD.MAX_BUY]["upstream_reason_code"] == "MAE_SAMPLE_INSUFFICIENT"
    assert blocked[FD.ORDER_SHARES]["reason_code"] == "MAE_SAMPLE_INSUFFICIENT"
    assert blocked[FD.TAKE_PROFIT_1]["reason_code"] == "BLOCKED_BY_ENTRY"
    assert blocked[FD.TAKE_PROFIT_1]["upstream_reason_code"] == "MAE_SAMPLE_INSUFFICIENT"
    assert "至少 20" in blocked[FD.MAE_RISK]["required_evidence"][0]


def test_max_price_remains_but_entry_low_tp2_ratio_and_expected_return_are_independent():
    buy = {"feasible": True, "buy_high": 10.0, "order_shares": 1000,
           "buy_low": None, "decision_status": "ESTIMATE_ONLY"}
    sell = {"take_profit_1": 10.5, "take_profit_2": 11.0,
            "stop_loss_price": 9.5, "time_exit_date": "2026-01-08",
            "scenario_pnl": {"p50": {"net_pnl": 100}},
            "net_profit_breakdown": {"p50": {"total_cost": 10}},
            "exit_tranches": {"status": "BLOCKED", "recommended_ratio": None}}
    contract = {"tradable": True, "date_match": True}
    diag = FD.diagnose_fields(risk={"status": "OK", "mae": 0.02}, buy=buy,
                             sell=sell, horizon=2, date_contract=contract,
                             oos={"status": "BLOCKED", "sample_count": 0},
                             calibration={"status": "nominal_uncalibrated"})
    fields = diag["field_status"]
    assert fields[FD.MAX_BUY]["status"] == "ESTIMATED"
    assert fields[FD.ENTRY_LOW]["reason_code"] == "ENTRY_LOW_NOT_VALIDATED"
    assert fields[FD.TAKE_PROFIT_2]["reason_code"] == "TP2_TOUCH_EVIDENCE_INSUFFICIENT"
    assert fields[FD.TAKE_PROFIT_2]["value_visible_simple"] is False
    assert fields[FD.EXIT_RATIO]["reason_code"] == "EXIT_RATIO_NOT_VALIDATED"
    assert fields[FD.EXPECTED_RETURN]["reason_code"] == "EXPECTED_RETURN_DISTRIBUTION_INSUFFICIENT"
    assert fields[FD.OOS_COUNT]["status"] == "INSUFFICIENT_EVIDENCE"
    assert fields[FD.CALIBRATION]["reason_code"] == "CALIBRATION_NOT_VALIDATED"


def test_t1_exit_values_are_blocked_as_horizon_mismatch():
    buy = {"feasible": True, "buy_high": 10.0, "order_shares": 1000}
    sell = {"take_profit_1": 10.5, "take_profit_2": 11.0,
            "stop_loss_price": 9.5, "time_exit_date": "2026-01-06",
            "scenario_pnl": {"p50": {"net_pnl": 100}},
            "net_profit_breakdown": {"p50": {"total_cost": 10}}}
    diag = FD.diagnose_fields(risk={"status": "OK", "mae": 0.02}, buy=buy,
                             sell=sell, horizon=1,
                             date_contract={"tradable": False, "date_match": False})
    for path in (FD.TAKE_PROFIT_1, FD.TAKE_PROFIT_2, FD.EXIT_DATE,
                 FD.SCENARIO_PNL, FD.NET_BREAKDOWN):
        item = diag["field_status"][path]
        assert item["status"] == "BLOCKED"
        assert item["reason_code"] == "BLOCKED_HORIZON_T1"
        assert item["value_visible_simple"] is False


def test_enrich_samples_stamps_date_contract_version():
    dates = pd.bdate_range("2026-01-05", periods=6)
    df = pd.DataFrame({"date": dates,
                       "open": [10.0] * 6, "high": [10.2] * 6,
                       "low": [9.8] * 6, "close": [10.0] * 6})
    samples = [{"code": "600000", "model": "naive", "horizon": 2, "t_index": 0,
                "prediction_date": str(dates[0].date()), "current_close": 10.0}]
    out = ho.enrich_samples(samples, df, mc_sims=10)
    assert out[0]["date_contract_version"] == ho.SAMPLE_DATE_CONTRACT_VERSION
    assert out[0]["prediction_target_date"] == str(dates[2].date())
    assert out[0]["earliest_exit_date"] == str(dates[2].date())
    assert out[0]["holding_horizon"] == 1
    assert out[0]["tradable"] is True


def test_no_trade_metrics_are_not_evaluated_as_zero_pnl_or_zero_win_rate():
    report = {"code": "600000", "config": {}, "strategies": {
        "naive|T+2|p75": {"approved_decision_count": 0, "n_entries": 0,
                          "win_rate": None, "total_realized_pnl": 0.0,
                          "max_drawdown": 0.0, "max_drawdown_pct": 0.0}}}
    details = {"strategies": {"naive|T+2|p75": {"orders": [], "trades": [],
                                                 "open_positions": []}}}
    m = build_trade_details(report, details)["naive|T+2|p75"]["metrics"]
    assert m["trading_performance_status"] == "NO_FILLED_TRADES"
    assert m["performance_evaluable"] is False
    assert m["evaluated_net_pnl"] is None
    assert m["evaluated_max_drawdown"] is None
    assert m["closed_trade_count"] == 0


def _decision(pred="2026-01-05", horizon=2, buy_high=10.5):
    return {"sample_id": pred, "model": "naive", "horizon": horizon,
            "prediction_date": pred, "risk_quantile": "p75", "buy_high": buy_high,
            "stop_ref": 9.5, "pred_close": {"p10": 10.0, "p25": 10.2, "p50": 10.4,
                                            "p75": 10.6, "p90": 10.8},
            "sell": {"take_profit_1": 10.6, "take_profit_2": 10.8}}


def test_entry_validation_distinguishes_touch_from_next_open_fill():
    dates = pd.DataFrame({"date": pd.bdate_range("2026-01-05", periods=3)})
    qfq = dates.assign(open=[10.0, 11.0, 10.8], high=[10.2, 11.0, 11.0],
                       low=[9.8, 10.4, 10.5], close=[10.0, 10.8, 10.9])
    events, scan = DV.build_path_events([_decision()], qfq)
    assert scan["event_count"] == 1
    stats = DV._entry_stats(events, "max_acceptable")
    assert stats["touch_count"] == 1
    assert stats["next_open_fill_count"] == 0
    assert stats["touch_only_not_assumed_fill_count"] == 1
    p50 = DV._entry_stats(events, "close_p50")
    assert p50["next_open_fill_count"] == 0  # open 11 > 10.4, only intraday touch
    assert DV.resolve_validated_entry_low({"status": "BLOCKED"}, {"p25": 10.2}, 10.5) is None


def test_t1_paths_are_excluded_before_exit_simulation():
    qfq = pd.DataFrame({"date": pd.bdate_range("2026-01-05", periods=3),
                        "open": [10.0] * 3, "high": [10.2] * 3,
                        "low": [9.8] * 3, "close": [10.0] * 3})
    events, scan = DV.build_path_events([_decision(horizon=1)], qfq)
    assert events == []
    assert scan["skipped"]["t1_no_same_day_exit_distribution"] == 1


def test_exit_validation_handles_no_evaluable_exits_without_key_error():
    event = {"model": "naive", "horizon": 2, "prediction_date": "2026-01-05",
             "tp1": 10.6, "stop": 9.5,
             "max_acceptable": 10.5, "price_basis": "raw_ohlc", "bars": []}
    result = DV.validate_exit_allocations([event])
    group = result["groups"]["naive|T+2|entry=max_acceptable"]
    assert group["status"] == "BLOCKED"
    assert group["recommended_ratio"] is None
    for strategy in DV.EXIT_STRATEGIES:
        holdout = group["strategies"][strategy]["holdout"]
        assert holdout["evaluated_exit_count"] == 0
        assert holdout["median_net_return"] is None


def test_exit_simulation_uses_explicit_entry_candidate_limit():
    event = {"model": "naive", "horizon": 2, "prediction_date": "2026-01-05",
             "tp1": 10.6, "tp2": 10.8, "stop": 9.5,
             "candidates": {"max_acceptable": 9.9, "close_p50": 10.4},
             "price_basis": "raw_ohlc",
             "bars": [
                 {"date": "2026-01-06", "open": 10.2, "high": 10.3,
                  "low": 10.0, "close": 10.2},
                 {"date": "2026-01-07", "open": 10.3, "high": 10.7,
                  "low": 10.1, "close": 10.6},
             ]}
    assert DV.simulate_exit_allocation(event, "all_tp1") is None
    result = DV.simulate_exit_allocation(event, "all_tp1", entry_candidate="close_p50")
    assert result is not None
    assert result["exit_reason_counts"].get("TP1") == 1
