"""增量15.1 · 决策回测可信度修复 测试（P0-01..P0-07）。全部 fixture/隔离，不冒充真实 OOS 资格。"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt


def _ev(horizon="T+3", anchor=100.0, high=None, low=None, eid=None):
    return {"prediction_event_id": eid or ("pe-" + horizon), "symbol": "600000", "horizon": horizon,
            "anchor_close": anchor,
            "pred_distribution": {"high": high or {"p50": 103.0, "p90": 108.0},
                                  "low": low or {"p10": 97.0, "p50": 99.0}, "close": {"p50": 101.0}}}


_BASE = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
         {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
         {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


# ================= P0-01 真实数据门禁 =================
def test_p0_01_fixture_1000_never_ok():
    evs = [_ev(eid="e%d" % i) for i in range(1000)]
    res = bt.run_decision_backtest_fixture(evs, lambda e: _BASE)
    assert res["status"] == "FIXTURE_ONLY" and res["formal_ok"] is False
    assert res["data_status"] == "SYNTHETIC_FIXTURE" and res["valid_pnl"] == 1000


def test_p0_01_formal_without_oos_blocked_caller_real_ignored():
    # 调用方自行传 data_status=REAL 无效：无服务端 OOS ELIGIBLE -> BLOCKED
    res = bt.run_decision_backtest([_ev()], {"pe-T+3": _BASE}, params={"data_status": "REAL"})
    assert res["status"] == "BLOCKED" and res["formal_ok"] is False
    assert res.get("reason") == "no_server_verified_eligible_oos_samples"


def test_p0_01_formal_verified_insufficient_and_fingerprint():
    res = bt.run_decision_backtest_isolated_for_tests([_ev()], {"pe-T+3": _BASE}, eligible_checker=lambda e: True, min_samples=5)
    assert res["status"] == "INSUFFICIENT" and res["formal_ok"] is False
    assert res["sample_ids"] and res["evidence_fingerprint"]
    assert res["calculation_version"] == "decision_backtest_v3"


# ================= P0-02 TP1/TP2 分批卖出 =================
def test_p0_02_tp1_partial_then_tp2():
    r = bt.simulate_trade(_ev(), _BASE, params={"entry_discount": 0.005, "tp1_fraction": 0.5})
    reasons = [b["reason"] for b in r["batches"]]
    assert reasons == ["take_profit_1", "take_profit_2"]
    assert sum(b["shares"] for b in r["batches"]) == r["shares"]
    assert all(b["shares"] % 100 == 0 for b in r["batches"])   # 整手


def test_p0_02_tp1_only_then_time_exit():
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
            {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},   # tp1
            {"date": "d3", "open": 103, "high": 104, "low": 102, "close": 103}]  # 无 tp2 -> time exit
    r = bt.simulate_trade(_ev(high={"p50": 103, "p90": 108}), bars,
                          params={"entry_discount": 0.005, "tp1_fraction": 0.5})
    reasons = [b["reason"] for b in r["batches"]]
    assert "take_profit_1" in reasons and reasons[-1] == "time_exit"


def test_p0_02_tp1_then_stop_remainder():
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
            {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},   # tp1 部分
            {"date": "d3", "open": 103, "high": 104, "low": 90, "close": 92}]    # 剩余止损
    r = bt.simulate_trade(_ev(high={"p50": 103, "p90": 108}), bars,
                          params={"entry_discount": 0.005, "tp1_fraction": 0.5})
    reasons = [b["reason"] for b in r["batches"]]
    assert reasons[0] == "take_profit_1" and reasons[-1] == "stop_loss"
    assert sum(b["shares"] for b in r["batches"]) == r["shares"]


def test_p0_02_same_day_tp_and_stop_conservative():
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
            {"date": "d2", "open": 99, "high": 110, "low": 94, "close": 96}]   # 同日均触及 -> 保守先止损
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["exit_reason"] == "stop_loss" and r["exit_price"] == 97.0


# ================= P0-03 触及概率 vs 成交概率 =================
def test_p0_03_touch_vs_fill_separated():
    r = bt.simulate_trade(_ev(), _BASE, params={"entry_discount": 0.005})
    assert r["predicted_touch_probability"] is not None
    assert r["actual_fill_rate"] is None            # 无真实成交证据 -> null
    assert r["historical_touch_rate"] is None
    assert r["fill_evidence_type"] == "daily_ohlc_touch_only"
    assert r["estimated_fill_probability"] is None  # P0-03: 无校准成交模型，绝不复制触及概率


# ================= P0-04 MAE/MFE 买入前污染 =================
def test_p0_04_mae_excludes_buy_day_preentry_low():
    # 买入日 low 极低(90)，但买入后(post-entry)最低仅 98；MAE 不得把 90 计入
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 90, "close": 95},   # fill 99.5
            {"date": "d2", "open": 98, "high": 100, "low": 98, "close": 99},
            {"date": "d3", "open": 99, "high": 101, "low": 98, "close": 100}]
    r = bt.simulate_trade(_ev(), bars, params={"entry_discount": 0.005})
    assert r["filled"]
    assert r["mae"] < 0.03    # 若含买入日 low=90 则≈0.0955
    assert r["mae_mfe_calculation_method"] == "ESTIMATED_POST_ENTRY_DAILY_OHLC"
    assert r["mae_mfe_evidence_type"] == "daily_ohlc"


# ================= P0-05 持有模式与统计计数 =================
def test_p0_05_counts():
    trades = [{"filled": True, "exited": True, "net_pnl": 100, "net_return": 0.01, "horizon": "T+1",
               "mae": 0.01, "mfe": 0.02},
              {"filled": False},
              {"filled": True, "exited": False, "net_pnl": None}]
    m = bt.compute_metrics(trades)
    assert m["entered_count"] == 3 and m["filled_count"] == 2 and m["valid_pnl_count"] == 1
    assert m["unfilled_count"] == 1 and m["incomplete_count"] == 1


def test_p0_05_anchor_fixed_vs_after_fill_differ():
    ev = _ev(horizon="T+2")
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
            {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
            {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]
    raf = bt.simulate_trade(ev, bars, params={"entry_discount": 0.005, "holding_mode": "anchor_fixed"})
    rff = bt.simulate_trade(ev, bars, params={"entry_discount": 0.005, "holding_mode": "after_fill"})
    assert (raf["net_pnl"], raf["exit_reason"]) != (rff["net_pnl"], rff["exit_reason"])


# ================= P0-06 账户资金/回撤 =================
def test_p0_06_account_insufficient_cash_concurrency():
    trades = [{"net_pnl": 100, "net_return": 0.01, "entry_date": "2026-01-02", "exit_date": "2026-01-05"},
              {"net_pnl": 200, "net_return": 0.02, "entry_date": "2026-01-03", "exit_date": "2026-01-06"}]
    acct = bt.simulate_account(trades, initial_capital=100000, position_fraction=1.0)
    assert acct["trades_skipped_insufficient_cash"] == 1
    assert acct["max_concurrent_positions"] == 1


def test_p0_06_drawdown_pct():
    # 15.6 P0-03A：无股数的 legacy 交易不得伪造卖出现金流，故改用真实可核实的成交(含股数/账本/盯市)，
    #   以真实 1000 股 @100 买、@90 卖 的 -10% 亏损验证最大回撤（断言不变，仅修正不合理夹具）。
    trades = [{"prediction_event_id": "T1", "filled": True,
               "entry_date": "2026-01-02", "exit_date": "2026-01-05",
               "invested_cash": 100000.0, "shares": 1000, "net_pnl": -10000.0, "net_return": -0.10,
               "daily_marks": [{"date": "2026-01-02", "close": 100.0}, {"date": "2026-01-05", "close": 90.0}],
               "ledger": [{"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
                           "net_cash_change": -100000.0, "remaining_shares": 1000},
                          {"type": "SELL", "date": "2026-01-05", "shares": 1000, "price": 90.0,
                           "net_proceeds": 90000.0, "reason": "time_exit", "remaining_shares": 0}]}]
    acct = bt.simulate_account(trades, initial_capital=100000, position_fraction=1.0)
    assert acct["max_drawdown_pct"] is not None and acct["max_drawdown_pct"] > 0


# ================= P0-07 Rolling Refit 训练元数据 =================
def test_p0_07_precomputed_bundle_carries_manifest(monkeypatch):
    from app.prediction.models.machine_learning import gbdt as g
    monkeypatch.setattr(g, "_xy", lambda df: (None, None, None, 100.0))
    monkeypatch.setattr(g, "_predict_targets",
                        lambda models, xpred, cur: ({"high": {}, "low": {}, "close": {}}, {}))
    bundle = {"models": {"dummy": 1},
              "manifest": {"training_cutoff": "2026-05-30T15:00:00+08:00",
                           "training_data_available_at": "2026-05-30T14:00:00+08:00",
                           "matrix_fingerprint": "fpX", "feature_schema_version": "v2",
                           "dependency_versions": {"lightgbm": "4.7.0"}, "model_version": "v1"}}
    out = g._run(None, "lightgbm", code=None, use_cache=True, precomputed=bundle)
    assert out["available"] and out["source"] == "rolling_refit"
    assert out["training_cutoff"] == "2026-05-30T15:00:00+08:00"
    assert out["training_dataset_fingerprint"] == "fpX"
    assert out["feature_schema_version"] == "v2"
