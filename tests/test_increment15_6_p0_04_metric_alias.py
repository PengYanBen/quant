"""增量15.6 · P0-04 指标语义清理 —— 真实测试。

将 evidence_fingerprint_valid 明确为 backtest_input_fingerprint_valid（旧名保留兼容别名，同值）。
语义：只表示【运行指纹完整性】，不表示源证据真实 / OOS 样本有效 / 策略盈利。
本测试验证：新字段存在且与旧别名同值；运行指纹合法（长度为32）但 source_evidence_verified 仍为 False
（isolated 未做服务端重读重算），二者独立、不混淆。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt

EV = {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
      "pred_distribution": {"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                            "close": {"p50": 101.0}}}
BARS = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
        {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
        {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


def test_backtest_input_fingerprint_valid_alias_and_semantics():
    res = bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, eligible_checker=lambda e: True, min_samples=1)
    # 新字段存在
    assert "backtest_input_fingerprint_valid" in res
    # 旧名保留兼容别名，且同值
    assert "evidence_fingerprint_valid" in res
    assert res["backtest_input_fingerprint_valid"] == res["evidence_fingerprint_valid"]
    # 运行指纹合法（长度校验独立）
    assert res["evidence_fingerprint_length_valid"] is True
    # 关键语义：运行指纹合法 ≠ 源证据已核实（isolated 未经服务端重算）
    assert res["source_evidence_verified"] is False
