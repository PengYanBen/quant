"""第三轮 P1-05（交易日历历史可获得性）回归测试。"""
import os
import sys

import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import pit_validation as pv


def _label(cal="cv1", target="2024-03-14"):
    return {"symbol": "600519", "anchor_date": "2024-03-13", "horizon": "T+1",
            "label_status": "mature", "target_date": target, "trading_calendar_version": cal,
            "price_data_version": "2026-12-01|test|qfq|content=abc"}


def _rec(fetched_at):
    return {"authoritative": 1, "coverage_start": "2020-01-01", "coverage_end": "2027-12-31",
            "fetched_at": fetched_at}


def test_calendar_fetched_before_cutoff_ok():
    r = pv.validate_calendar_authority([_label()], calendar_versions={"cv1": _rec("2020-06-01T00:00:00")},
                                       prediction_cutoff="2026-12-31")
    assert r["ok"] is True, r["reasons"]


def test_calendar_fetched_after_cutoff_rejected():
    r = pv.validate_calendar_authority([_label()], calendar_versions={"cv1": _rec("2027-01-01T00:00:00")},
                                       prediction_cutoff="2026-12-31")
    assert r["ok"] is False and any("calendar_fetched_after_cutoff" in x for x in r["reasons"])


def test_calendar_fetched_missing_rejected():
    r = pv.validate_calendar_authority([_label()], calendar_versions={"cv1": _rec(None)},
                                       prediction_cutoff="2026-12-31")
    assert r["ok"] is False and any("calendar_fetched_at_missing" in x for x in r["reasons"])


def test_calendar_version_mismatch_rejected():
    r = pv.validate_calendar_authority([_label(cal="vX")], calendar_versions={},
                                       prediction_cutoff="2026-12-31")
    assert r["ok"] is False and any("calendar_version_missing" in x for x in r["reasons"])


def test_future_calendar_not_usable_for_past_cutoff():
    r = pv.validate_calendar_authority([_label()], calendar_versions={"cv1": _rec("2025-01-01T00:00:00")},
                                       prediction_cutoff="2024-12-31")
    assert r["ok"] is False and any("calendar_fetched_after_cutoff" in x for x in r["reasons"])


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "cal.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    yield phase1_store
    phase1_store._inited[0] = False


def test_calendar_same_version_diff_content_immutable(db):
    from app.prediction import trading_calendar as tcal
    phase1_store = db
    daysA = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2026-12-31")]
    tcal.set_calendar_for_test(daysA, fetched_at="2020-01-01T00:00:00")
    cidA = phase1_store.save_calendar_version(tcal.calendar_info())
    daysB = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2025-12-31")]
    tcal.set_calendar_for_test(daysB, fetched_at="2020-01-01T00:00:00")
    cidB = phase1_store.save_calendar_version(tcal.calendar_info())
    tcal._reset_for_test()
    assert cidA != cidB
    recs = {r["calendar_version_id"] for r in phase1_store.list_calendar_version_records()}
    assert cidA in recs and cidB in recs                       # 历史版本不被覆盖
    assert phase1_store.reconstruct_calendar_days(cidA) == sorted(daysA)   # 可重建


def test_calendar_fetched_at_persisted(db):
    from app.prediction import trading_calendar as tcal
    phase1_store = db
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", "2026-12-31")]
    tcal.set_calendar_for_test(days, fetched_at="2021-05-05T10:00:00")
    info = tcal.calendar_info()
    assert info["fetched_at"] == "2021-05-05T10:00:00"
    cid = phase1_store.save_calendar_version(info)
    tcal._reset_for_test()
    rec = phase1_store.get_calendar_version_by_id(cid)
    assert rec["fetched_at"] == "2021-05-05T10:00:00"
