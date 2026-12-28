from __future__ import annotations

import pandas as pd
import pytest

from app.prediction import feature_engineering as fe
from app.prediction.research import core, historical_oos as ho


def make_sample(**overrides):
    s = {
        "sample_id": "s-current", "code": "600000", "symbol": "600000",
        "prediction_date": "2026-06-01", "label_date": "2026-06-02",
        "execution_date": "2026-06-02", "horizon": 1,
        "model": "statistical_mc", "model_name": "statistical_mc",
        "model_version": "v1", "feature_version": ho.MC_FEATURE_VERSION,
        "artifact_id": "artifact-a", "model_artifact_id": "artifact-a",
        "calibration_version": ho.CALIBRATION_VERSION,
        "mae_calculation_version": ho.CALCULATION_VERSION,
        "current_close": 10.0, "t_index": 260,
        "pred_targets": {"close": {"p10": 10.2, "p25": 10.3, "p50": 10.4,
                                   "p75": 10.5, "p90": 10.6}},
    }
    s.update(overrides)
    return s


def make_prior(n=20, artifact="artifact-a"):
    rows = []
    for i in range(n):
        s = make_sample(sample_id="prior-%d" % i, artifact_id=artifact,
                        model_artifact_id=artifact,
                        prediction_date="2026-01-%02d" % (i + 1),
                        label_date="2026-01-%02d" % (i + 1),
                        path_mae=0.01 + i * 0.004, path_mfe=0.03 + i * 0.001)
        rows.append(s)
    return rows


def test_causal_mae_excludes_future_labels_and_other_artifacts():
    current = make_sample()
    prior = make_prior(20)
    future = make_sample(sample_id="future", prediction_date="2026-05-31",
                         label_date="2026-06-05", path_mae=0.9)
    other = make_sample(sample_id="other", artifact_id="artifact-b",
                        model_artifact_id="artifact-b", path_mae=0.8)
    stats = ho.build_causal_risk_stats(prior + [future, other], current)
    assert stats["sample_count"] == 20
    assert stats["quantile_reliable"] is True
    assert stats["known_label_max_date"] <= current["prediction_date"]
    assert stats["source"] == "historical_replay_oos_path_mae"
    assert stats["oos_eligible"] is False

    mixed = ho.build_causal_risk_stats(prior, make_sample(artifact_id="artifact-b",
                                                          model_artifact_id="artifact-b"))
    assert mixed["identity_consistent"] is False
    assert mixed["p75"] is None


def test_mae_min_samples_and_missing_calculation_version_fail_closed():
    current = make_sample()
    small = ho.build_causal_risk_stats(make_prior(19), current)
    assert small["quantile_reliable"] is False
    assert small["p90"] is None
    d = ho.decide_sample(current, small, "p90", 100000)
    assert d["buy_feasible"] is False
    assert d["approved_for_simulation"] is False
    assert d["decision_status"] == "INSUFFICIENT_EVIDENCE"

    prior = make_prior(20)
    prior[0]["mae_calculation_version"] = None
    bad_version = ho.build_causal_risk_stats(prior, current)
    assert bad_version["version_consistent"] is False
    assert bad_version["p95"] is None
    d = ho.decide_sample(current, bad_version, "p95", 100000)
    assert d["buy_feasible"] is False


def test_p50_p75_p90_p95_reach_real_buy_solver_and_change_constraints():
    current = make_sample()
    stats = ho.build_causal_risk_stats(make_prior(20), current)
    assert stats["quantile_reliable"] is True
    decisions = {}
    for q in ("mean", "p50", "p75", "p90", "p95"):
        d = ho.decide_sample(current, stats, q, 100000,
                             risk_params={"volatility": 0.005})
        decisions[q] = d
        assert d["risk_status"] == "OK"
        assert d["mae_used"] == pytest.approx(stats[q] if q != "mean" else stats["mean"])
        if q != "mean":
            assert d["mae_quantile_used"] == q
        assert d["buy_high"] is not None
        assert d["stop_ref"] is not None
        assert d["order_shares"] % 100 == 0
        assert d["sell"]["exit_tranches"]["status"] == "BLOCKED"

    buys = [decisions[q]["buy_high"] for q in ("p50", "p75", "p90", "p95")]
    stops = [decisions[q]["stop_ref"] for q in ("p50", "p75", "p90", "p95")]
    assert len(set(buys)) > 1
    assert len(set(stops)) > 1
    assert buys == sorted(buys, reverse=True)


def test_accuracy_comparison_uses_common_dates_per_horizon():
    rows = []
    for model, dates in (("mc", ("2025-01-02", "2025-01-03")),
                         ("lgbm", ("2025-01-02", "2025-01-03", "2025-01-06"))):
        for date in dates:
            rows.append(make_sample(model=model, prediction_date=date, horizon=1))
    filtered, alignment = ho.common_date_evaluation_samples(rows)
    assert len(filtered) == 4
    assert alignment["T+1"]["common_prediction_dates"] == 2
    assert alignment["T+1"]["raw_dates_by_model"] == {"lgbm": 3, "mc": 2}


def test_core_prediction_receives_only_prefix(monkeypatch):
    dates = pd.bdate_range("2025-01-01", periods=300)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2,
                       "low": 9.8, "close": 10.0, "volume": 100000.0})
    captured = []

    def fake_predict(sub, code, **kwargs):
        captured.append(len(sub))
        q = {k: 10.0 for k in ("p10", "p25", "p50", "p75", "p90")}
        targets = {t: dict(q) for t in ("high", "low", "close")}
        path = {"path_max_high": dict(q), "path_min_low": dict(q)}
        return {"targets": targets, "probabilities": {"up": 0.0, "down": 0.0, "flat": 1.0},
                "path": {"path_max_high": {"p50": 10.0},
                         "path_min_low": {"p50": 10.0}},
                "algorithm_version": "fake", "path_full_unused": path}

    monkeypatch.setattr(core, "predict_statistical", fake_predict)
    samples = core.generate_samples(df, "600000", "run", horizons=(1,),
                                   models=("statistical_mc",), pred_start=260, pred_end=260)
    assert len(samples) == 1
    assert captured == [261]
    assert samples[0]["prediction_input_max_date"] == str(df["date"].iloc[260])[:10]
    assert samples[0]["pit_policy"] == "as_of_prediction_time(t)"


def test_feature_values_unchanged_when_future_rows_are_appended():
    dates = pd.bdate_range("2024-01-01", periods=180)
    close = pd.Series([10 + (i % 9) * 0.03 for i in range(len(dates))])
    df = pd.DataFrame({"date": dates, "open": close, "high": close + 0.1,
                       "low": close - 0.1, "close": close, "volume": 100000.0,
                       "amount": 1000000.0})
    t = 150
    full = fe.build_features(df).iloc[t]
    prefix = fe.build_features(df.iloc[:t + 1]).iloc[t]
    pd.testing.assert_series_equal(full, prefix)


def test_shared_cash_simulation_records_t1_exit_and_costs():
    dates = pd.bdate_range("2026-01-01", periods=8)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.1,
                       "low": 9.9, "close": 10.0, "volume": 100000.0})
    decision = {
        "sample_id": "s1", "code": "600000", "prediction_date": "2026-01-01",
        "label_date": "2026-01-02", "horizon": 1, "model": "statistical_mc",
        "risk_quantile": "p75", "approved_for_simulation": True, "t_index": 0,
        "buy_high": 10.5, "stop_ref": 9.5, "order_shares": 10000,
        "sell": {"take_profit_1": 10.8},
    }
    from app.prediction.decision import formulas as F
    result = ho.simulate_decisions("600000", df, [decision], F.TradingCostConfig(), 100000.0)
    m = result["metrics"]
    assert m["n_trades"] == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == "2026-01-02"
    assert trade["exit_date"] >= "2026-01-05"  # next trading day after entry
    assert m["costs_closed_trades"]["buy_commission"] >= 5.0
    assert m["costs_closed_trades"]["stamp_tax"] > 0
    assert m["costs_closed_trades"]["total"] > 0
    assert m["final_equity"] < 100000.0
    assert m["max_drawdown"] > 0
    assert m["max_drawdown_pct"] > 0
    assert m["fill_rate_of_approved_decisions"] == 1.0
    assert m["unfilled_rate_of_approved_decisions"] == 0.0


def test_skipped_entry_keeps_cash_and_reports_zero_pnl_not_missing_return():
    dates = pd.bdate_range("2026-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2,
                       "low": 9.8, "close": 10.0, "volume": 100000.0})
    decision = {
        "sample_id": "s-skip", "code": "600000", "prediction_date": "2026-01-01",
        "label_date": "2026-01-02", "horizon": 1, "model": "statistical_mc",
        "risk_quantile": "p75", "approved_for_simulation": True, "t_index": 0,
        "buy_high": 9.0, "stop_ref": 8.5, "order_shares": 10000,
        "sell": {"take_profit_1": 10.8},
    }
    from app.prediction.decision import formulas as F
    result = ho.simulate_decisions("600000", df, [decision], F.TradingCostConfig(), 100000.0)
    m = result["metrics"]
    assert m["entry_order_count"] == 0
    assert m["entry_skip_reasons"]["open_above_max_buy_no_touch"] == 1
    assert m["fill_rate_of_approved_decisions"] == 0.0
    assert m["unfilled_rate_of_approved_decisions"] == 1.0
    assert m["final_equity"] == 100000.0
    assert m["cumulative_return"] == 0.0
    assert m["max_drawdown_pct"] == 0.0
    assert m["cash_only_no_position"] is True
    assert m["win_rate"] is None

