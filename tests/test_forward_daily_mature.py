"""P0-02/P0-03 回归：Pending Label 持续成熟 + 激活前预热守卫。"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))
import pandas as pd
import pytest
import forward_daily as fd


def _qfq(dates):
    n = len(dates)
    return pd.DataFrame({"date": list(dates), "open": [10.0]*n, "high": [11.0]*n,
                         "low": [9.0]*n, "close": [10.0]*n})


def test_warmup_pre_activation():
    act = {"activation_at_utc": "2026-12-27T03:34:50Z"}
    assert fd._warmup_pre_activation("2026-12-25", act) is True     # 数据早于激活日 → 预热
    assert fd._warmup_pre_activation("2026-12-28", act) is False    # 激活后采集 → 有效
    assert fd._warmup_pre_activation("2026-12-25", {}) is False     # 无激活记录不误判


def test_mature_pending_skips_future(monkeypatch):
    monkeypatch.setattr("app.prediction.phase1_store.list_multitarget_labels",
                        lambda **k: [{"symbol": "600000", "anchor_date": "2026-12-25", "horizon": "T+1",
                                      "target_date": "2026-12-30", "label_status": "pending", "label_id": "L1"}])
    monkeypatch.setattr("app.prediction.prediction_events.list_prediction_events", lambda **k: [])
    r = fd._mature_pending("600000", _qfq(["2026-12-25"]), "2026-12-27", "2026-12-27")
    assert r["count"] == 0  # 目标日未到 → 不成熟


def test_mature_pending_missing_target_bar(monkeypatch):
    monkeypatch.setattr("app.prediction.phase1_store.list_multitarget_labels",
                        lambda **k: [{"symbol": "600000", "anchor_date": "2026-12-24", "horizon": "T+2",
                                      "target_date": "2026-12-27", "label_status": "pending", "label_id": "L2"}])
    monkeypatch.setattr("app.prediction.prediction_events.list_prediction_events", lambda **k: [])
    r = fd._mature_pending("600000", _qfq(["2026-12-24"]), "2026-12-27", "2026-12-27")
    assert any(a["status"] == "pending_missing_target_bar" for a in r["attempts"])


def test_mature_pending_matures(monkeypatch):
    monkeypatch.setattr("app.prediction.phase1_store.list_multitarget_labels",
                        lambda **k: [{"symbol": "600000", "anchor_date": "2026-12-24", "horizon": "T+2",
                                      "target_date": "2026-12-26", "label_status": "pending", "label_id": "L3"}])
    monkeypatch.setattr("app.prediction.prediction_events.list_prediction_events",
                        lambda **k: [{"symbol": "600000", "horizon": "T+2", "data_as_of": "2026-12-24",
                                      "prediction_status": "produced", "prediction_event_id": "pe1",
                                      "input_data_snapshot_id": "ds1", "source_record_id": "ev1"}])
    monkeypatch.setattr("app.prediction.label_engine.compute_multitarget_labels",
                        lambda *a, **k: [{"symbol": "600000", "anchor_date": "2026-12-24", "horizon": "T+2",
                                          "target_date": "2026-12-26", "label_status": "mature",
                                          "label_id": "L3", "label_reason": None}])
    monkeypatch.setattr("app.prediction.phase1_store.save_multitarget_labels", lambda labs: {})
    monkeypatch.setattr("app.prediction.phase1_store.get_multitarget_label",
                        lambda lid: {"label_id": "L3", "label_status": "mature"})
    monkeypatch.setattr("app.prediction.oos_evaluation.forward_capture_validator.validate_forward_oos",
                        lambda eid, lid: {"status": "FORWARD_OOS_ELIGIBLE", "reasons": []})
    r = fd._mature_pending("600000", _qfq(["2026-12-24", "2026-12-25", "2026-12-26"]), "2026-12-27", "2026-12-27")
    assert r["count"] >= 1
    assert any(a.get("status") == "matured" and a.get("verify") == "FORWARD_OOS_ELIGIBLE" for a in r["attempts"])
