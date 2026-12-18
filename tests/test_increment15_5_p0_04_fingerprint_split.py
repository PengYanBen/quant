"""增量15.5 · P0-04 证据指纹语义拆分 —— 真实测试。

要求把混淆的单一指标拆成两个【独立】概念：
- A. source_evidence_verified：原始证据是否经服务端【重算并与存储指纹比对】通过（当前完整重算未实现 → 诚实 False）。
- B. backtest_input_fingerprint：本次回测真实使用的输入的稳定指纹；同一输入稳定、任一输入变化必变。
并且：运行指纹可生成 ≠ 源证据已核实；不得仅凭哈希长度判有效；调用方不能通过参数伪造 source_evidence_verified。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt

EV = {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
      "pred_distribution": {"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                            "close": {"p50": 101.0}}}
BARS = [{"date": "d1", "open": 100, "high": 101, "low": 98.5, "close": 99},
        {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
        {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


def _run(params=None):
    return bt.run_decision_backtest_isolated_for_tests(
        [EV], {"pe-1": BARS}, params=params, eligible_checker=lambda e: True, min_samples=1)


def test_split_fields_present_and_distinct():
    res = _run()
    b = res["backtest_input_fingerprint"]
    assert isinstance(b, str) and len(b) == 32
    # B（运行指纹）可生成，但 A（源证据核实）诚实为 False —— 二者独立，不可混淆
    assert res["source_evidence_verified"] is False
    # 纯格式校验独立存在（不得据此判"源证据有效"）
    assert res["evidence_fingerprint_length_valid"] is True
    assert res["backtest_input_fingerprint"] == res["evidence_fingerprint"]


def test_backtest_input_fingerprint_stable():
    r1 = _run()
    r2 = _run()
    assert r1["backtest_input_fingerprint"] == r2["backtest_input_fingerprint"]
    assert r1["backtest_input_fingerprint"] is not None


def test_backtest_input_fingerprint_changes_with_params():
    a = _run(params={"position_fraction": 1.0, "tp1_pct": 0.05})
    b = _run(params={"position_fraction": 0.5, "tp1_pct": 0.08})
    assert a["backtest_input_fingerprint"] != b["backtest_input_fingerprint"]


def test_source_evidence_verified_not_forgeable_by_params():
    # 调用方传任何布尔都不得把 source_evidence_verified 变成 True
    res = _run(params={"source_evidence_verified": True, "equity_evidence_real": True,
                       "source_evidence_ok": True, "verified": True})
    assert res["source_evidence_verified"] is False


def test_fp_covers_training_manifest():
    # backtest_input_fingerprint 必须纳入 training manifest 指纹：仅改它 → 指纹必变
    base = {"prediction_event_id": "pe-1", "pred_distribution": {"close": {"p50": 100.0}},
            "anchor_close": 100.0, "training_dataset_fingerprint": "mf-A"}
    other = dict(base, training_dataset_fingerprint="mf-B")
    fp1 = bt._evidence_fp([base], "REAL", params={}, cost_cfg=None, bars_hashes={})
    fp2 = bt._evidence_fp([other], "REAL", params={}, cost_cfg=None, bars_hashes={})
    assert fp1 and fp2 and fp1 != fp2
