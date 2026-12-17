"""增量13.6 · P0-02 结构化 production_status 单元测试。

验证 build_production_status 逐项 PASS/FAIL/UNKNOWN/NOT_APPLICABLE，且 UNKNOWN 绝不被当 PASS。
"""
import os
import sys

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.prediction_events import build_production_status


def test_all_pass_live_estimate():
    obs = {"data": {"ok": True, "data_as_of": "2026-12-16", "first_observed_at": "2026-12-16T15:00:00",
                     "fetched_at": "2026-12-16T15:00:00"},
           "feature": {"ok": True, "feature_computed_at": "2026-12-16T15:00:00"},
           "evidence_verified": True, "prediction_at": "2026-12-16T15:06:00"}
    ps = build_production_status(obs, prediction_events=[{"model": "statistical_mc", "prediction_event_id": "e1"}],
                                 has_distribution=True, evidence_mode="LIVE_OBSERVED")
    assert ps["data_snapshot_status"] == "PASS"
    assert ps["feature_snapshot_status"] == "PASS"
    assert ps["local_capture_status"] == "PASS"
    assert ps["vendor_vintage_status"] == "NOT_APPLICABLE"
    assert ps["prediction_event_status"] == "PASS"
    assert ps["distribution_status"] == "PASS"
    assert ps["pit_qualification"] == "LIVE_OBSERVED"
    assert ps["decision_readiness"] == "LIVE_ESTIMATE"
    assert ps["data_as_of"] == "2026-12-16"


def test_fail_when_snapshot_missing_becomes_blocked():
    ps = build_production_status({"data": {"ok": False}, "feature": {"ok": False}},
                                 prediction_events=[], has_distribution=False)
    assert ps["data_snapshot_status"] == "FAIL"
    assert ps["feature_snapshot_status"] == "FAIL"
    assert ps["prediction_event_status"] == "UNKNOWN"     # 无事件 ≠ 失败，但绝不是 PASS
    assert ps["distribution_status"] == "FAIL"
    assert ps["decision_readiness"] == "BLOCKED"
    assert "data_snapshot_status" in ps["blocked_reasons"]


def test_unknown_not_pass():
    ps = build_production_status({"data": {"ok": True}, "feature": {"ok": True}}, has_distribution=None)
    # 分布未知 → UNKNOWN（不是 PASS）
    assert ps["distribution_status"] == "UNKNOWN"
    assert ps["distribution_status"] != "PASS"


def test_strict_mode_historical():
    obs = {"data": {"ok": True}, "feature": {"ok": True}, "evidence_verified": True}
    ps = build_production_status(obs, prediction_events=[{"prediction_event_id": "e"}],
                                 has_distribution=True, evidence_mode="STRICT_PIT")
    assert ps["decision_readiness"] == "HISTORICAL_STRICT"
