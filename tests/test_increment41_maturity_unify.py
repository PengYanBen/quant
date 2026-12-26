"""§二（本轮）：生产标签成熟路径与 collector 统一——rejected_count/数据库回查/四态状态/复算一致。"""
from __future__ import annotations

import pandas as pd


def test_mat_status_four_states():
    from app.prediction.production import scheduler as psched
    assert psched._mat_status(None) == "skipped"
    assert psched._mat_status({"error": "x"}) == "failed"
    assert psched._mat_status({"matured": 3, "pending": 0, "failed": 0}) == "completed"
    assert psched._mat_status({"matured": 0, "pending": 3, "failed": 0}) == "pending"
    assert psched._mat_status({"matured": 3, "pending": 0, "failed": 2}) == "partial"
    assert psched._mat_status({"matured": 0, "pending": 3, "failed": 2}) == "partial"
    assert psched._mat_status({"matured": 0, "pending": 0, "failed": 5}) == "failed"


def test_mat_status_consistent_with_collector():
    from app.prediction.production import scheduler as psched
    from app.prediction.collector import scheduler as csched
    for c in [{"matured": 3, "pending": 0, "failed": 0},
              {"matured": 0, "pending": 3, "failed": 0},
              {"matured": 3, "pending": 0, "failed": 2},
              {"matured": 0, "pending": 3, "failed": 2},
              {"matured": 0, "pending": 0, "failed": 5}]:
        assert psched._mat_status(c) == csched._maturity_status(c), c


def _patch_common(monkeypatch):
    import app.prediction.prediction_events as pe
    import app.prediction.label_engine as le
    from app.prediction.collector import collection_repository as crepo
    monkeypatch.setattr(pe, "list_prediction_events", lambda **k: [
        {"symbol": "600000", "horizon": "T+1", "data_as_of": "2026-12-01",
         "input_data_snapshot_id": "ds1", "source_record_id": "sr1"}])
    monkeypatch.setattr(le, "compute_multitarget_labels", lambda *a, **k: [
        {"symbol": "600000", "horizon": "T+1", "label_status": "mature",
         "label_id": "L1", "label_reason": None, "target_date": "2026-12-02"}])
    monkeypatch.setattr(crepo, "upsert_label_maturity", lambda *a, **k: None)


def _dp(sym):
    return (pd.DataFrame({"date": ["2026-12-01"], "open": [1.0], "high": [1.0],
                          "low": [1.0], "close": [1.0]}), {"ok": True})


def test_mature_events_rejected_not_counted_as_matured(monkeypatch):
    from app.prediction.production import pipeline as ppl
    import app.prediction.phase1_store as ps
    _patch_common(monkeypatch)
    monkeypatch.setattr(ps, "save_multitarget_labels", lambda labs: {"rejected_count": 1, "saved_count": 0})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: None)
    r = ppl.mature_events(symbols=["600000"], data_provider=_dp)
    assert r["matured"] == 0
    assert r["failed"] >= 1


def test_mature_events_persisted_counts_matured(monkeypatch):
    from app.prediction.production import pipeline as ppl
    import app.prediction.phase1_store as ps
    _patch_common(monkeypatch)
    monkeypatch.setattr(ps, "save_multitarget_labels", lambda labs: {"rejected_count": 0, "saved_count": 1})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: {"label_status": "mature"})
    r = ppl.mature_events(symbols=["600000"], data_provider=_dp)
    assert r["matured"] == 1
    assert r["failed"] == 0
