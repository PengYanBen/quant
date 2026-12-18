"""增量15.2 · 决策回测可信度加固测试（P0-01 门禁封闭 / P0-02 账户资金一致 / P0-03 触及≠成交 / P0-06 周期边界）。

全部使用隔离临时 SQLite 或纯函数；真实 OOS=0 时正式回测必须 BLOCKED。
"""
from __future__ import annotations

import inspect

import pytest

import app.prediction.config as pconfig
from app.prediction.decision import decision_backtest as bt
from app.prediction.oos_evaluation import repository as oosrepo, schemas


def _ev(horizon="T+3", anchor=100.0, high=None, low=None, eid=None, **over):
    d = {"prediction_event_id": eid or ("pe-" + horizon), "symbol": "600000", "horizon": horizon,
         "anchor_close": anchor,
         "pred_distribution": {"high": high or {"p50": 103.0, "p90": 108.0},
                               "low": low or {"p10": 97.0, "p50": 99.0}, "close": {"p50": 101.0}}}
    d.update(over)
    return d


_BASE = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
         {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
         {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    oosrepo.reset_for_tests()
    oosrepo.init_oos_tables()
    yield
    oosrepo.reset_for_tests()


def _save_eligible(eid="e1", symbol="600000", horizon="T+3", model_name="lightgbm", model_version="v1",
                   feature_version="fv1", calibration_version="cv1", model_artifact_id="art1",
                   is_fixture=0):
    rec = {**schemas.empty_record(),
           "evaluation_id": "oos-" + eid, "prediction_event_id": eid, "label_id": "l1",
           "symbol": symbol, "horizon": horizon, "model_name": model_name, "model_version": model_version,
           "feature_version": feature_version, "calibration_version": calibration_version,
           "model_artifact_id": model_artifact_id, "eligibility_status": schemas.ELIGIBLE,
           "is_test_fixture": is_fixture, "evaluator_version": "v", "calculation_version": "c",
           "evidence_fingerprint": "fp-%s" % eid, "created_at": 1.0}
    oosrepo.save_evaluation(rec)


# ================= P0-01 正式门禁封闭 =================
def test_p0_01_production_entry_has_no_caller_checker():
    assert "eligible_checker" not in inspect.signature(bt.run_decision_backtest).parameters
    assert "eligible_checker" in inspect.signature(bt.run_decision_backtest_isolated_for_tests).parameters


def test_p0_01_server_verify_exact_relationship(tmpdb):
    _save_eligible(eid="e1", model_version="v1")
    ev = {"prediction_event_id": "e1", "symbol": "600000", "horizon": "T+3", "model_name": "lightgbm",
          "model_version": "v1", "feature_version": "fv1", "calibration_version": "cv1", "model_artifact_id": "art1"}
    assert bt._server_verify_eligible_integrity(ev) is True
    bad_ver = dict(ev, model_version="v2")
    assert bt._server_verify_eligible_integrity(bad_ver) is False       # model_version 不一致
    bad_sym = dict(ev, symbol="000001")
    assert bt._server_verify_eligible_integrity(bad_sym) is False       # symbol 不一致


def test_p0_01_fixture_evaluation_excluded(tmpdb):
    _save_eligible(eid="e2", is_fixture=1)
    ev = {"prediction_event_id": "e2", "symbol": "600000", "horizon": "T+3", "model_name": "lightgbm",
          "model_version": "v1", "feature_version": "fv1", "calibration_version": "cv1", "model_artifact_id": "art1"}
    assert bt._server_verify_eligible_integrity(ev) is False             # fixture 不得进入正式


def test_p0_01_production_blocks_without_server_eval(tmpdb):
    # 无服务端 ELIGIBLE（本库仅 fixture）→ 正式入口 BLOCKED
    res = bt.run_decision_backtest([_ev()], {"pe-T+3": _BASE}, params={"data_status": "REAL"})
    assert res["status"] == "BLOCKED" and res["formal_ok"] is False
    assert res.get("reason") == "no_server_verified_eligible_oos_samples"


def test_p0_01_isolated_entry_still_never_ok_on_fixture_bars(tmpdb):
    # 即使测试隔离入口注入 checker，2<min_samples 仍 INSUFFICIENT（不伪装 OK）
    res = bt.run_decision_backtest_isolated_for_tests([_ev()], {"pe-T+3": _BASE},
                                                      eligible_checker=lambda e: True, min_samples=20)
    assert res["status"] == "INSUFFICIENT" and res["formal_ok"] is False


# ================= P0-02 单笔 / 账户资金一致 =================
def test_p0_02_budget_and_account_cash_consistent():
    r_full = bt.run_decision_backtest_fixture([_ev()], {"pe-T+3": _BASE},
                                              params={"initial_capital": 100000, "position_fraction": 1.0,
                                                      "entry_discount": 0.005})
    r_half = bt.run_decision_backtest_fixture([_ev()], {"pe-T+3": _BASE},
                                              params={"initial_capital": 100000, "position_fraction": 0.5,
                                                      "entry_discount": 0.005})
    sh_full = r_full["trades"][0]["shares"]; sh_half = r_half["trades"][0]["shares"]
    assert sh_full > sh_half > 0
    # 单笔实际买入现金流(invested_cash)在预算内，且账户按实际现金流对账：
    # 单笔账户最终净值 == 初始资金 + 该笔净利；invested_cash 由 股数*成交价+买入费 构成（≤ 预算）
    t0 = r_full["trades"][0]
    assert r_full["account"]["reconciled"] is True
    assert abs(r_full["account"]["expected_final_equity"] - (100000 + t0["net_pnl"])) < 1e-2
    assert 0 < t0["invested_cash"] <= 100000 + 1e-6


def test_p0_02_account_reconciliation():
    trade = {"net_pnl": 500.0, "net_return": 0.005, "entry_date": "2026-01-02", "exit_date": "2026-01-06",
             "invested_cash": 100000.0, "shares": 1000,
             "daily_marks": [{"date": "2026-01-02", "close": 100}, {"date": "2026-01-03", "close": 95},
                             {"date": "2026-01-06", "close": 100.5}]}
    acct = bt.simulate_account([trade], initial_capital=100000, position_fraction=1.0)
    assert acct["reconciled"] is True
    assert abs(acct["final_equity"] - (100000 + 500)) < 1e-2


def test_p0_02_unrealized_drawdown_reflects_floating_loss():
    # 持仓期间收盘大幅下跌(未止损)，随后回升；账户最大回撤须反映浮亏
    trade = {"net_pnl": 500.0, "net_return": 0.005, "entry_date": "2026-01-02", "exit_date": "2026-01-06",
             "invested_cash": 100000.0, "shares": 1000,
             "daily_marks": [{"date": "2026-01-02", "close": 100}, {"date": "2026-01-03", "close": 90},
                             {"date": "2026-01-04", "close": 95}, {"date": "2026-01-06", "close": 100.5}]}
    acct = bt.simulate_account([trade], initial_capital=100000, position_fraction=1.0)
    assert acct["max_drawdown_pct"] is not None and acct["max_drawdown_pct"] > 0.05   # 浮亏回撤
    assert acct["unrealized_max_drawdown_abs"] > 0


def test_p0_02_concurrent_insufficient_cash_skipped():
    trades = [{"net_pnl": 100, "net_return": 0.01, "entry_date": "2026-01-02", "exit_date": "2026-01-05"},
              {"net_pnl": 200, "net_return": 0.02, "entry_date": "2026-01-03", "exit_date": "2026-01-06"}]
    acct = bt.simulate_account(trades, initial_capital=100000, position_fraction=1.0)
    assert acct["trades_skipped_insufficient_cash"] == 1
    assert acct["max_concurrent_positions"] == 1


# ================= P0-03 触及 ≠ 成交 =================
def test_p0_03_estimated_fill_null_and_touch_kept():
    r = bt.simulate_trade(_ev(), _BASE, params={"entry_discount": 0.005})
    assert r["predicted_touch_probability"] is not None     # 触及概率（Low 分布近似）
    assert r["estimated_fill_probability"] is None          # 无校准成交模型 -> null（不复制触及）
    assert r["actual_fill_rate"] is None                    # 无真实成交证据 -> null
    assert r["fill_evidence_type"] == "daily_ohlc_touch_only"
    assert r["calibration_version"] is None and r["sample_count"] == 0


def test_p0_03_entry_candidates_separated():
    cands = bt.simulate_entry_candidates(100.0, {"p10": 95, "p25": 97, "p50": 99, "p75": 100, "p90": 101},
                                         _BASE, 3, [0.005, 0.01])
    assert all(c["estimated_fill_probability"] is None and c["actual_fill_rate"] is None for c in cands)
    assert all(c["fill_evidence_type"] == "daily_ohlc_touch_only" for c in cands)


# ================= P0-06 交易周期边界 =================
def test_p0_06_illegal_horizon_blocked():
    r = bt.simulate_trade(_ev(horizon="TX"), _BASE, params={"entry_discount": 0.005})
    assert r["filled"] is False and r.get("reason") == "illegal_horizon"


def test_p0_06_missing_anchor_close_blocked():
    ev = {"prediction_event_id": "x", "symbol": "600000", "horizon": "T+3",
          "pred_distribution": {"high": {"p50": 103}, "low": {"p10": 97}, "close": {"p50": 101}}}  # 无 anchor_close
    r = bt.simulate_trade(ev, _BASE, params={"entry_discount": 0.005})
    assert r["filled"] is False and r.get("reason") == "missing_anchor_close"


def test_p0_06_tp2_lt_tp1_disabled():
    # high.p50=110 > high.p90=105 → TP2<TP1 必须禁用
    ev = _ev(high={"p50": 110.0, "p90": 105.0})
    r = bt.simulate_trade(ev, _BASE, params={"entry_discount": 0.005})
    assert r["take_profit_2"] is None
    assert "tp2_lt_tp1_disabled" in (r.get("validation_notes") or [])


def test_p0_06_tp1_fraction_invalid_defaulted():
    r = bt.simulate_trade(_ev(), _BASE, params={"entry_discount": 0.005, "tp1_fraction": 2.0})
    assert "tp1_fraction_invalid_defaulted_0.5" in (r.get("validation_notes") or [])
    assert r["filled"]
