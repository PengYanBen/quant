"""增量15 · 第二阶段 决策级历史回测 测试（Decision Backtest）。

覆盖：T+1（买入当日不可卖）、成交/未成交模拟、保守同日止损优先、净利润含双边成本、
聚合指标（胜率/收益因子/最大回撤/连续亏损/MAE-MFE分位）、空样本 BLOCKED、成交概率估计单调。
全部使用合成夹具（fixture），不冒充真实 OOS。
"""
from __future__ import annotations

import pytest

from app.prediction.decision import decision_backtest as bt


def _ev(horizon="T+3", anchor=100.0, high=None, low=None):
    return {"prediction_event_id": "pe-" + horizon, "symbol": "600000", "horizon": horizon,
            "anchor_close": anchor,
            "pred_distribution": {
                "high": high or {"p50": 103.0, "p90": 106.0},
                "low": low or {"p10": 97.0, "p50": 99.0},
                "close": {"p50": 101.0}}}


def test_t_plus_1_no_same_day_exit():
    # 买入日(day0) high 已越过止盈，但 T+1 不允许当日卖出，应在后续交易日退出
    bars = [{"open": 100, "high": 110, "low": 98.5, "close": 108},   # day0 成交 99.5
            {"open": 101, "high": 104, "low": 100, "close": 102},    # day1 触及 tp1=103 -> 退出
            {"open": 102, "high": 103, "low": 101, "close": 102}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["filled"] is True
    assert r["fill_price"] == 99.5
    assert r["exit_reason"] == "take_profit_1" and r["exit_price"] == 103.0
    assert r["holding_days_actual"] == 2  # 至少隔日卖出


def test_filled_trade_costs_and_net():
    bars = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
            {"open": 99, "high": 102, "low": 98, "close": 101},
            {"open": 101, "high": 104, "low": 100, "close": 103}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["filled"] and r["net_pnl"] is not None and r["net_return"] is not None
    # 净利润必小于毛利润（扣双边成本）
    assert r["net_pnl"] < r["gross_pnl"]
    assert r["cost_rate"] > 0
    assert 0 < r["mae"] < 1 and 0 < r["mfe"] < 1


def test_conservative_same_bar_stop_first():
    # 某交易日 low<=止损 且 high>=止盈：保守假定先触发止损
    bars = [{"open": 100, "high": 101, "low": 98.5, "close": 99},      # day0 成交 99.5
            {"open": 99, "high": 110, "low": 94, "close": 96}]         # day1 双触及 -> 先止损
    r = bt.simulate_trade(_ev(horizon="T+3"), bars, params={"entry_discount": 0.005})
    assert r["filled"]
    assert r["exit_reason"] == "stop_loss_first_conservative"
    assert r["exit_price"] == 97.0  # low.p10 止损价


def test_unfilled_when_price_never_reached():
    bars = [{"open": 100, "high": 101, "low": 99.5, "close": 100}]
    # entry_discount 2% -> 候选价 98，最低 99.5 从未触及 -> 未成交
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.02, "entry_window": 1})
    assert r["filled"] is False and r["reason"] == "unfilled"


def test_empty_events_blocked():
    res = bt.run_decision_backtest([], {})
    assert res["status"] == "BLOCKED" and res.get("reason") == "no_real_prediction_events"
    assert res["sample_count"] == 0


def test_batch_metrics_and_status():
    bars_win = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
                {"open": 99, "high": 104, "low": 98, "close": 103}]
    bars_loss = [{"open": 100, "high": 101, "low": 98.5, "close": 99},
                 {"open": 99, "high": 100, "low": 90, "close": 91}]
    ev1 = _ev(); ev1["prediction_event_id"] = "w"
    ev2 = _ev(); ev2["prediction_event_id"] = "l"
    bars = {"w": bars_win, "l": bars_loss}
    res = bt.run_decision_backtest([ev1, ev2], bars, params={"entry_discount": 0.005, "data_status": "SYNTHETIC_FIXTURE"})
    assert res["sample_count"] == 2 and res["filled"] == 2
    m = res["metrics"]
    assert 0.0 <= m["win_rate"] <= 1.0
    assert m["max_single_loss"] is not None
    assert m["max_consecutive_losses"] >= 1
    assert "p50" in m["mae_pctl"] and "p95" in m["mfe_pctl"]
    assert res["status"] in ("INSUFFICIENT", "BLOCKED")  # 2 < min_samples(20)
    assert res["data_status"] == "SYNTHETIC_FIXTURE"


def test_low_fill_probability_monotonic():
    low = {"p10": 95.0, "p25": 97.0, "p50": 99.0, "p75": 100.0, "p90": 101.0}
    p_low = bt.estimated_low_fill_probability(96.0, low)   # 低价更容易触及
    p_high = bt.estimated_low_fill_probability(100.5, low)
    assert p_low is not None and p_high is not None and p_high > p_low
