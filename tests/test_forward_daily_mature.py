"""Pending-label maturity integration tests with real persistent SQLite and the real Forward Validator."""
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import forward_daily as fd
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import forward_capture_validator as fcv

_spec = importlib.util.spec_from_file_location(
    "_forward_capture_fixtures", ROOT / "tests" / "test_increment24_forward_capture.py")
fc24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc24)
env = fc24.env

TARGET = "2026-12-16"
TARGET_CAP = "2026-12-16T15:06:00+08:00"
TARGET_AVAIL = "2026-12-16T15:00:00+08:00"


def _qfq(dates):
    n = len(dates)
    return pd.DataFrame({"date": list(dates), "open": [10.0] * n, "high": [11.0] * n,
                         "low": [9.0] * n, "close": [10.0] * n})


def test_warmup_pre_activation():
    act = {"activation_at_utc": "2026-12-27T03:34:50Z"}
    assert fd._warmup_pre_activation("2026-12-25", act) is True
    assert fd._warmup_pre_activation("2026-12-28", act) is False
    assert fd._warmup_pre_activation("2026-12-25", {}) is False


def test_mature_pending_skips_future(monkeypatch):
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda **k: [
        {"symbol": "600000", "anchor_date": "2026-12-25", "horizon": "T+1",
         "target_date": "2026-12-30", "label_status": "pending", "label_id": "L1"}])
    r = fd._mature_pending("600000", _qfq(["2026-12-25"]), "2026-12-27", "2026-12-27")
    assert r["count"] == 0


def test_mature_pending_without_event_fails_closed(monkeypatch):
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda **k: [
        {"symbol": "600000", "anchor_date": "2026-12-24", "horizon": "T+2",
         "target_date": "2026-12-27", "label_status": "pending", "label_id": "L2"}])
    r = fd._mature_pending("600000", _qfq(["2026-12-24"]), "2026-12-27", "2026-12-27",
                           label_snapshot_id="ds-missing", label_capture_evidence_id="ev-missing")
    assert any(a["status"] == "pending_no_bound_event" for a in r["attempts"]), r


def _make_pending():
    """????????? + ?????????????????? pending ???"""
    s = fc24.build(target=TARGET, tgt_cap=TARGET_CAP, avail=TARGET_AVAIL)
    original = ps.get_multitarget_label(s["label_id"])
    target_sid = original["snapshot_id"]
    target_eid = original["local_capture_evidence_id"]
    days = pd.bdate_range(start=fc24.START, end=TARGET).strftime("%Y-%m-%d").tolist()
    cvid = ps.save_calendar_version({
        "version": "test-calendar-v1", "source": "test_fixture", "authoritative": True,
        "coverage_start": days[0], "coverage_end": days[-1], "days": days,
    })
    with ps._lock, ps._conn() as c:
        c.execute(
            "UPDATE multitarget_labels SET label_status='pending', label_matured_at=NULL, "
            "snapshot_id=?, local_capture_evidence_id=?, calendar_version_id=? WHERE label_id=?",
            (s["pred"]["dsid"], s["pred"]["eid"], cvid, s["label_id"]))
    qfq = ps.reconstruct_snapshot_df(target_sid)
    return {**s, "cvid": cvid, "target_sid": target_sid, "target_eid": target_eid, "qfq": qfq}


def _mature(s, *, sid=None, eid=None):
    return fd._mature_pending(
        s["sym"], s["qfq"], TARGET, "2026-12-18",
        label_snapshot_id=s["target_sid"] if sid is None else sid,
        label_capture_evidence_id=s["target_eid"] if eid is None else eid)


def test_real_validator_new_target_snapshot_eligible_and_idempotent(env):
    s = _make_pending()
    r = _mature(s)
    assert r["eligible"] == 1 and r["failed"] == 0, r
    persisted = ps.get_multitarget_label(s["label_id"])
    assert persisted["snapshot_id"] == s["target_sid"]
    assert persisted["local_capture_evidence_id"] == s["target_eid"]
    assert persisted["prediction_event_id"] == s["event_id"]
    assert persisted["calendar_version_id"] == s["cvid"]
    assert persisted["label_matured_at"]
    assert ps.count_forward_oos_eligible() == 1

    r2 = _mature(s)
    assert r2["already_eligible"] == 1 and r2["eligible"] == 1, r2
    assert ps.count_forward_oos_eligible() == 1
    audits = ps.list_forward_oos_audit(prediction_event_id=s["event_id"], label_id=s["label_id"])
    assert sum(1 for a in audits if a["status"] == fcv.FORWARD_OOS_ELIGIBLE) == 1


def test_original_prediction_snapshot_cannot_supply_target_bar(env):
    s = _make_pending()
    r = _mature(s, sid=s["pred"]["dsid"], eid=s["pred"]["eid"])
    assert any(a["status"] == "label_target_not_in_snapshot" for a in r["attempts"]), r
    assert ps.count_forward_oos_eligible() == 0

    with ps._lock, ps._conn() as c:
        c.execute(
            "UPDATE multitarget_labels SET label_status='mature', snapshot_id=?, "
            "local_capture_evidence_id=?, label_matured_at=? WHERE label_id=?",
            (s["pred"]["dsid"], s["pred"]["eid"], fc24.MATURED, s["label_id"]))
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    codes = {x.get("code") for x in v.get("reasons") or []}
    assert "LABEL_TARGET_NOT_FROM_SNAPSHOT" in codes, v


def test_capture_before_prediction_rejected(env):
    early = fc24.build(verification="runner", tgt_cap="2026-12-15T09:00:00+08:00")
    v = fcv.validate_forward_oos(early["event_id"], early["label_id"])
    codes = {x.get("code") for x in v.get("reasons") or []}
    assert v["status"] == fcv.REJECTED and "LABEL_CAPTURED_BEFORE_PREDICTION" in codes


def test_missing_label_matured_at_rejected(env):
    no_matured = fc24.build(verification="runner", include_matured=False)
    v = fcv.validate_forward_oos(no_matured["event_id"], no_matured["label_id"])
    codes = {x.get("code") for x in v.get("reasons") or []}
    assert "LABEL_MATURED_AT_MISSING" in codes


def test_event_id_mismatch_rejected(env):
    wrong = fc24.build(verification="runner")
    with ps._lock, ps._conn() as c:
        c.execute("UPDATE multitarget_labels SET prediction_event_id=? WHERE label_id=?",
                  ("pe-corrupt-other", wrong["label_id"]))
    v = fcv.validate_forward_oos(wrong["event_id"], wrong["label_id"])
    codes = {x.get("code") for x in v.get("reasons") or []}
    assert "LABEL_EVENT_BIND_MISMATCH" in codes


def test_label_save_failure_never_validates_memory_object(env, monkeypatch):
    s = _make_pending()

    def _raise(_labels):
        raise RuntimeError("simulated label write failure")

    called = {"validator": False}
    monkeypatch.setattr(ps, "save_multitarget_labels", _raise)
    monkeypatch.setattr(fcv, "validate_forward_oos",
                        lambda *a, **k: called.__setitem__("validator", True))
    r = _mature(s)
    assert any(a["status"] == "label_save_failed" for a in r["attempts"]), r
    assert called["validator"] is False
    assert ps.count_forward_oos_eligible() == 0


def test_readback_missing_never_gets_oos_eligibility(env, monkeypatch):
    s = _make_pending()
    called = {"validator": False}
    monkeypatch.setattr(ps, "get_multitarget_label", lambda _lid: None)
    monkeypatch.setattr(fcv, "validate_forward_oos",
                        lambda *a, **k: called.__setitem__("validator", True))
    r = _mature(s)
    assert any(a["status"] == "persisted_label_missing" for a in r["attempts"]), r
    assert called["validator"] is False
    assert ps.count_forward_oos_eligible() == 0


def test_unrecoverable_calendar_blocks_instead_of_current_fallback(env, monkeypatch):
    s = _make_pending()
    with ps._lock, ps._conn() as c:
        c.execute("UPDATE multitarget_labels SET calendar_version_id=? WHERE label_id=?",
                  ("cal-does-not-exist", s["label_id"]))
    called = {"validator": False}
    monkeypatch.setattr(fcv, "validate_forward_oos",
                        lambda *a, **k: called.__setitem__("validator", True))
    r = _mature(s)
    assert any(a["status"] == "calendar_version_unrecoverable" for a in r["attempts"]), r
    assert called["validator"] is False
    assert ps.count_forward_oos_eligible() == 0
