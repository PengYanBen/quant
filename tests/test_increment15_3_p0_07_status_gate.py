"""增量15.3 · P0-07 统一正式回测状态门禁（真实测试）。

正式 OK/VALIDATED 必须同时满足：真实数据 + 达到最低有效样本 + 账户对账(reconciled=True) + 证据指纹有效；
任一不满足不得为 OK；净值仅按日线 OHLC 盯市 → 明确标注 ESTIMATE。FIXTURE 永不 VALIDATED。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt

EV = {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
      "pred_distribution": {"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                            "close": {"p50": 101.0}}}
BARS = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
        {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
        {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


def test_ok_requires_all_and_labels_estimate():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["formal_ok"] is True
    assert res["status"] == "OK"
    # 净值来自日线 OHLC 盯市 → 必须标注 ESTIMATE，且 formal_status 为 VALIDATED_ESTIMATE
    assert res["equity_evidence_type"] == "ESTIMATE_daily_mark_to_market"
    assert res["formal_status"] == "VALIDATED_ESTIMATE"
    assert res["reconciled"] is True
    assert res["evidence_fingerprint_valid"] is True
    assert res["formal_block_reasons"] == []


def test_reconciliation_failure_blocks_formal_ok(monkeypatch):
    # 对账失败 → reconciled=False → 正式状态不得为 OK
    monkeypatch.setattr(bt, "simulate_account",
                        lambda *a, **k: {"reconciled": False, "final_equity": 0.0,
                                         "expected_final_equity": 0.0})
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["formal_ok"] is False
    assert res["status"] != "OK"
    assert res["formal_status"] != "VALIDATED_ESTIMATE"
    assert "account_not_reconciled" in res["formal_block_reasons"]


def test_insufficient_samples_not_ok():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=5)
    assert res["formal_ok"] is False
    assert res["status"] == "INSUFFICIENT"
    assert "insufficient_valid_samples" in res["formal_block_reasons"]


def test_fixture_never_validated():
    res = bt.run_decision_backtest_fixture([EV], {"pe-1": BARS})
    assert res["formal_ok"] is False
    assert res["status"] == "FIXTURE_ONLY"
    assert res["formal_status"] != "VALIDATED_ESTIMATE"
    assert "not_allow_ok" in res["formal_block_reasons"]


def test_fingerprint_invalid_blocks_ok(monkeypatch):
    # 指纹失效 → formal_ok 必须为 False（不得仅凭样本/对账放行）
    orig_fp = bt._evidence_fp
    monkeypatch.setattr(bt, "_evidence_fp", lambda *a, **k: None)
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    assert res["formal_ok"] is False
    assert res["status"] != "OK"
    assert "evidence_fingerprint_invalid" in res["formal_block_reasons"]
