"""增量15.5 · P0-07 VALIDATED 不得由调用方控制（真实测试）。

要求：
- 生产/隔离入口传入 equity_evidence_real=True（或任意其他布尔字段）不得改变 ESTIMATE 状态；
- 没有真实账户证据时状态必须为 ESTIMATE（日线 OHLC 盯市为 EQUITY_ESTIMATE）；
- 只有服务端验证过的真实成交/账户证据（account.equity_evidence_verified_real）才允许 VALIDATED；
- OOS 样本为 0 时始终 BLOCKED。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt

EV = {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
      "pred_distribution": {"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                            "close": {"p50": 101.0}}}
BARS = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
        {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
        {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


def test_caller_equity_evidence_real_does_not_validate():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, params={"equity_evidence_real": True},
        eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "ESTIMATE"
    assert res["status"] != "VALIDATED"
    assert res["equity_is_estimate"] is True
    assert res["equity_evidence_type"] == "EQUITY_ESTIMATE"


def test_arbitrary_caller_booleans_do_not_validate():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS},
        params={"equity_evidence_real": True, "VALIDATED": True, "equity_verified": True,
                "account_verified": True, "is_real": True},
        eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "ESTIMATE"
    assert res["equity_is_estimate"] is True


def test_no_real_evidence_is_estimate():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "ESTIMATE"
    assert res["equity_is_estimate"] is True


def test_only_server_verified_evidence_allows_validated(monkeypatch):
    # 服务端验证过的真实账户证据（equity_evidence_verified_real=True）——唯一合法 VALIDATED 来源
    def fake_account(*a, **k):
        return {"reconciled": True, "final_equity": 100000.0, "expected_final_equity": 100000.0,
                "equity_evidence_verified_real": True}
    monkeypatch.setattr(bt, "simulate_account", fake_account)
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "VALIDATED"
    assert res["equity_is_estimate"] is False
    assert res["equity_evidence_type"] == "EQUITY_REAL"


def test_caller_param_cannot_validate_even_with_reconciled(monkeypatch):
    # 即便账户对账通过，仅靠调用方 equity_evidence_real=True 也不得 VALIDATED（必须服务端证据）
    def fake_account(*a, **k):
        return {"reconciled": True, "final_equity": 100000.0, "expected_final_equity": 100000.0}
    monkeypatch.setattr(bt, "simulate_account", fake_account)
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, params={"equity_evidence_real": True},
        eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "ESTIMATE"
    assert res["status"] != "VALIDATED"


def test_zero_oos_samples_always_blocked():
    res = bt.run_decision_backtest_isolated_for_tests(
        [], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["status"] == "BLOCKED"
    assert res["formal_ok"] is False
