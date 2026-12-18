"""增量15/15.1 · 决策级回测 测试（新契约：TP1/TP2 多批卖出）。

覆盖：T+1 隔日卖出、分批止盈/止损、未成交、空样本 BLOCKED、fixture 隔离、指标、成交概率单调。
全部使用合成夹具（fixture），不冒充真实 OOS 资格。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt


def _ev(horizon="T+3", anchor=100.0, high=None, low=None):
    return {"prediction_event_id": "pe-" + horizon, "symbol": "600000", "horizon": horizon,
            "anchor_close": anchor,
            "pred_distribution": {"high": high or {"p50": 103.0, "p90": 106.0},
                                  "low": low or {"p10": 97.0, "p50": 99.0}, "close": {"p50": 101.0}}}


def test_t_plus_1_no_same_day_exit():
    # 买入日(day0) high 已越过止盈，但 T+1 不允许当日卖出，首笔应在后续交易日
    bars = [{"open": 100, "high": 110, "low": 98.5, "close": 108},
            {"open": 101, "high": 104, "low": 100, "close": 102},
            {"open": 102, "high": 103, "low": 101, "close": 102}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["filled"] and r["fill_price"] == 99.5
    assert r["primary_exit_reason"] == "take_profit_1"      # 首笔隔日才止盈
    assert r["batches"][0]["price"] == 103.0
    assert r["holding_days_actual"] >= 2


def test_filled_trade_costs_and_net():
    bars = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
            {"open": 99, "high": 102, "low": 98, "close": 101},
            {"open": 101, "high": 104, "low": 100, "close": 103}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["filled"] and r["net_pnl"] is not None and r["net_return"] is not None
    assert r["net_pnl"] < r["gross_pnl"]      # 扣双边成本
    assert r["cost_rate"] > 0
    assert 0 < r["mae"] < 1 and 0 < r["mfe"] < 1


def test_conservative_same_bar_stop_first():
    bars = [{"open": 100, "high": 101, "low": 98.5, "close": 99},      # day0 成交 99.5
            {"open": 99, "high": 110, "low": 94, "close": 96}]         # day1 双触及 -> 先止损
    r = bt.simulate_trade(_ev(horizon="T+3"), bars, params={"entry_discount": 0.005})
    assert r["filled"]
    assert r["exit_reason"] == "stop_loss"      # 保守：剩余仓位先止损
    assert r["exit_price"] == 97.0


def test_unfilled_when_price_never_reached():
    bars = [{"open": 100, "high": 101, "low": 99.5, "close": 100}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.02, "entry_window": 1})
    assert r["filled"] is False and r["reason"] == "unfilled"


def test_empty_events_blocked():
    res = bt.run_decision_backtest([], {})
    assert res["status"] == "BLOCKED" and res.get("reason") == "no_real_prediction_events"
    assert res["sample_count"] == 0


def test_batch_metrics_and_status_fixture():
    bars_win = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
                {"open": 99, "high": 104, "low": 98, "close": 103}]
    bars_loss = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
                 {"open": 99, "high": 100, "low": 90, "close": 91}]
    ev1 = _ev(); ev1["prediction_event_id"] = "w"
    ev2 = _ev(); ev2["prediction_event_id"] = "l"
    res = bt.run_decision_backtest_fixture([ev1, ev2], {"w": bars_win, "l": bars_loss},
                                           params={"entry_discount": 0.005})
    assert res["sample_count"] == 2 and res["valid_pnl"] == 2
    assert res["data_status"] == "SYNTHETIC_FIXTURE" and res["status"] == "FIXTURE_ONLY"
    m = res["metrics"]
    assert 0.0 <= m["win_rate"] <= 1.0
    assert m["max_single_loss"] is not None
    assert m["max_consecutive_losses"] >= 1
    assert "p50" in m["mae_pctl"] and "p95" in m["mfe_pctl"]


def test_low_fill_probability_monotonic():
    low = {"p10": 95.0, "p25": 97.0, "p50": 99.0, "p75": 100.0, "p90": 101.0}
    p_low = bt.estimated_low_fill_probability(96.0, low)
    p_high = bt.estimated_low_fill_probability(100.5, low)
    assert p_low is not None and p_high is not None and p_high > p_low
