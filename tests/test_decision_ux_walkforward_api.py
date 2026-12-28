from __future__ import annotations

import pandas as pd
import pytest

from app.prediction.decision import estimate_service as ES
from app.prediction.decision import decision_card as DC
from app.prediction.research import walkforward_ui as WUI
from app.prediction.research import walkforward_api as WAPI


def test_center_horizon_normalization_keeps_legacy_default():
    assert ES.normalize_center_horizons() == ES.HORIZONS
    assert ES.normalize_center_horizons("T+1,T+2,T+3") == [("T+1", 1), ("T+2", 2), ("T+3", 3)]
    assert ES.normalize_center_horizons("T 2") == [("T+2", 2)]
    with pytest.raises(ValueError):
        ES.normalize_center_horizons("T+7")


def test_historical_center_uses_cutoff_and_skips_future_evidence(monkeypatch):
    dates = pd.bdate_range("2026-01-01", periods=100)
    close = [10.0 + i * 0.01 for i in range(len(dates))]
    df = pd.DataFrame({
        "date": dates,
        "open": close,
        "close": close,
        "high": [x + 0.08 for x in close],
        "low": [x - 0.08 for x in close],
        "volume": [1_000_000] * len(dates),
        "name": ["浦发银行"] * len(dates),
    })
    monkeypatch.setattr(ES.em_client, "kline", lambda *a, **k: df)

    def forbidden(*a, **k):
        raise AssertionError("future/current evidence must not be used for historical as-of estimate")

    monkeypatch.setattr(ES.em_client, "spot_by_code", forbidden)
    monkeypatch.setattr(ES, "_real_quote_time", forbidden)
    monkeypatch.setattr(ES, "_model_reliability", forbidden)
    from app.prediction import prediction_events as pe
    monkeypatch.setattr(pe, "list_prediction_events", forbidden)

    cutoff = str(dates[-10].date())
    payload = ES.build_center_payload(
        symbol="600000", capital=30000, base_date=cutoff,
        horizon_ids=["T+1", "T+2"],
    )
    assert payload["ok"] is True
    assert payload["historical_as_of"] is True
    assert payload["base_date"] == cutoff
    assert payload["quote"]["price_class"] == "HISTORICAL_QFQ_CLOSE"
    assert payload["chart"]["history"][-1]["date"] == cutoff
    assert set(payload["horizons"]) == {"T+1", "T+2"}
    assert payload["evidence"]["oos_status"] == "BLOCKED"

    card = DC.build_decision_card(payload)
    assert card["verification_grade"] == "INSUFFICIENT_EVIDENCE"
    assert {x["horizon"] for x in card["model_horizon_comparison"]} == {"T+1", "T+2"}


def test_walkforward_projection_joins_prediction_and_actual_trade():
    report = {
        "code": "600000",
        "config": {"cost_config": {}},
        "strategies": {"naive|T+1|p50": {
            "approved_decision_count": 3, "n_entries": 1,
            "entry_skip_reasons": {"no_touch": 2},
        }},
    }
    details = {"strategies": {"naive|T+1|p50": {
        "orders": [{"sample_id": "s1", "decision_buy_high": 10.5, "qfq_to_raw_conv": 1.2}],
        "trades": [{
            "sample_id": "s1", "prediction_date": "2026-01-02", "entry_date": "2026-01-05",
            "entry_price": 12.4, "shares": 1000, "exit_date": "2026-01-06", "exit_price": 12.8,
            "entry_cost": 12410.0, "proceeds": 12780.0, "div_cash": 0.0,
            "net_pnl": 370.0, "net_return": 0.0298, "exit_reason": "TIME",
        }],
        "open_positions": [],
    }}}
    out = WUI.build_trade_details(report, details)["naive|T+1|p50"]
    t = out["trades"][0]
    assert t["predicted_buy_price_qfq"] == 10.5
    assert t["predicted_buy_price_raw"] == 12.6
    assert t["actual_buy_shares"] == 1000
    assert t["actual_sell_shares"] == 1000
    assert t["fees"]["total"] > 0
    assert t["net_pnl"] == 370.0
    assert out["metrics"]["unfilled_approved_count"] == 2


def test_walkforward_api_filters_code_and_strategy(monkeypatch):
    report = {"code": "600000", "status": "OK", "accuracy": {}, "strategies": {},
              "trade_details": {"naive|T+1|mean": {"trades": []}}}
    bundle = {"run_id": "test-run", "reports": [report]}
    monkeypatch.setattr(WAPI, "_load_bundle", lambda: bundle)
    ok = WAPI.report(code="600000", strategy="naive|T+1|mean")
    assert ok["ok"] is True
    assert "naive|T+1|mean" in ok["trade_details"]
    missing = WAPI.report(code="600000", strategy="not|present")
    assert missing["ok"] is False and missing["reason"] == "strategy_not_found"
    other = WAPI.report(code="000001", strategy=None)
    assert other["ok"] is False and other["reason"] == "code_not_in_bundled_walkforward"


def test_validation_series_joins_existing_predictions_without_recalculating_metrics():
    decisions = [
        {"sample_id": "s1", "model": "statistical_mc", "horizon": 1,
         "prediction_date": "2026-01-02", "label_date": "2026-01-05",
         "pred_close": {"p10": 9.8, "p50": 10.1, "p90": 10.4}},
        {"sample_id": "s1", "model": "statistical_mc", "horizon": 1,
         "prediction_date": "2026-01-02", "label_date": "2026-01-05",
         "pred_close": {"p10": 9.8, "p50": 10.1, "p90": 10.4}},
    ]
    qfq = pd.DataFrame({"date": pd.to_datetime(["2026-01-05"]), "close": [10.2]})
    series = WUI.build_validation_series(decisions, qfq)["statistical_mc|T+1"]
    assert series["point_count"] == 1
    assert series["points"][0]["actual_close"] == 10.2
    assert series["points"][0]["p50"] == 10.1
    assert "mae" not in series and "coverage" not in series
