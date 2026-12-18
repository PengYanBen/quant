"""增量15.4 · P0-04 边界加固：正式路径证据完整性 fail-closed（真实测试）。

缺失任何正式回测必需证据字段 → evidence_fingerprint_valid=False 且 formal_block_reasons 含
evidence_required_fields_missing；fixture/隔离路径不受此约束(require_full_evidence=False)。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt

_GOOD_EV = {
    "prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
    "pred_distribution": {"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                          "close": {"p50": 101.0}},
    "evaluation_id": "oos-e1", "label_id": "lb-1", "model_artifact_id": "art1",
    "label_snapshot_id": "ds1", "label_content_hash": "pdv1",
    "ohlc_snapshot_id": "ds1", "ohlc_content_hash": "pdv1",
    "provider": "eastmoney", "data_vintage_id": "vint1", "adjustment_version": "qfq_v1",
}
_BARS = [{"date": "d1", "open": 100, "high": 101, "low": 98, "close": 99},
         {"date": "d2", "open": 99, "high": 104, "low": 98, "close": 103},
         {"date": "d3", "open": 103, "high": 109, "low": 101, "close": 108}]


def _run(ev, require=True, min_samples=1):
    return bt._run_backtest([ev], {"pe-1": _BARS}, None, {}, min_samples, "REAL", True, 0,
                            require_full_evidence=require)


def test_complete_evidence_valid():
    out = _run(_GOOD_EV, require=True)
    assert out["evidence_fingerprint_valid"] is True
    assert out["evidence_completeness"] == []
    assert "evidence_required_fields_missing" not in out["formal_block_reasons"]


def test_missing_required_field_invalid():
    ev = dict(_GOOD_EV); ev.pop("ohlc_content_hash")
    out = _run(ev, require=True)
    assert out["evidence_fingerprint_valid"] is False
    assert "evidence_required_fields_missing" in out["formal_block_reasons"]
    assert out["evidence_completeness"]


def test_missing_label_snapshot_invalid():
    ev = dict(_GOOD_EV); ev["label_snapshot_id"] = None
    out = _run(ev, require=True)
    assert out["evidence_fingerprint_valid"] is False
    assert any("label_snapshot_id" in m for c in out["evidence_completeness"] for m in c["missing"])


def test_fixture_path_not_required():
    # 非正式路径(require_full_evidence=False)不做完整性 fail-closed：即使缺字段也按指纹有效
    ev = dict(_GOOD_EV); ev.pop("ohlc_content_hash")
    out = _run(ev, require=False)
    assert out["evidence_completeness"] == []
    assert out["evidence_fingerprint_valid"] is True


def test_different_evidence_different_fingerprint():
    a = _run(_GOOD_EV, require=True)["evidence_fingerprint"]
    ev2 = dict(_GOOD_EV); ev2["ohlc_content_hash"] = "OTHERHASH"
    b = _run(ev2, require=True)["evidence_fingerprint"]
    assert a != b and a is not None and b is not None
