"""增量12.2 回归测试：时间/PIT 边界、本地采集证据、证据链路关联、调度器停止诚实性、端到端关联。

诚实原则：全部使用隔离临时 DB + 明确标注的合成/注入数据；不冒充真实行情 / Vendor Vintage。
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import phase1_store as ps
from app.prediction import data_versioning as dv
from app.prediction import timeutil
from app.prediction import trading_calendar as tcal
from app.prediction.collector import snapshot_service as ss
from app.prediction.collector import collection_repository as crepo
from app.prediction.collector import collector_service, maturity_service
from app.prediction.collector import scheduler, run_task_store


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    crepo._inited[0] = False
    crepo.init_collection_tables()
    run_task_store._inited.discard(db)
    run_task_store._ensure()
    yield tmp_path
    ps._inited[0] = False
    crepo._inited[0] = False
    tcal._reset_for_test()


def _df(n=80, end="2026-12-15", seed=1):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.01, n)
    close = 50 * np.exp(np.cumsum(ret))
    df = pd.DataFrame({"date": pd.bdate_range(end=end, periods=n), "open": close,
                       "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e6, "amount": 1e8, "pct_chg": 0.0})
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "data_asof": end, "adjust_factor_version": "qfq1"}
    return df


def _prov(end="2026-12-15", first_observed="2026-12-15T16:00:00"):
    def fetch(sym, days=None):
        class Q:
            ok = True; source = "eastmoney"; adjust = "qfq"; data_asof = end; reason = None
        return _df(end=end), Q(), {"symbol": sym, "provider": "eastmoney", "first_observed_at": first_observed,
                                   "data_as_of": end, "vendor_published_at": None, "ok": True, "reason": None}
    return fetch


def _cal():
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", "2027-12-31")],
                               fetched_at="2020-01-01T00:00:00")


# ============ PIT 时间边界（classify_pit） ============
def test_pit_data_as_of_missing_unknown():
    assert ss.classify_pit(None, "2026-12-15T16:00:00", prediction_cutoff="2026-12-16T15:05:00") == "unknown"


def test_pit_data_as_of_after_cutoff_blocked():
    # 数据日期晚于预测截止日（首次观察仍不晚于截止）→ blocked
    assert ss.classify_pit("2026-12-20", "2026-12-14T10:00:00",
                           prediction_cutoff="2026-12-15T15:05:00") == "blocked"


def test_pit_first_observed_after_cutoff():
    assert ss.classify_pit("2026-12-15", "2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:05:00") == "historical_non_pit"


def test_pit_fetched_after_cutoff():
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00", fetched_at="2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:05:00") == "historical_non_pit"


def test_pit_feature_available_after_cutoff_blocked():
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00", feature_available_at="2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:05:00") == "blocked"


def test_pit_vendor_after_cutoff():
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00", vendor_published_at="2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:05:00") == "historical_non_pit"


def test_pit_no_cutoff_forward_observed_not_strict():
    assert ss.classify_pit("2026-12-15", "2026-12-15T16:00:00") == "forward_observed"


def test_pit_local_evidence_missing_not_strict():
    # vendor 缺失 + 调用方声明本地证据未通过 → forward_observed（绝不 strict）
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00", prediction_cutoff="2026-12-15T15:05:00",
                           local_evidence_verified=False) == "forward_observed"


def test_pit_strict_pass_with_all_time_and_evidence():
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00", fetched_at="2026-12-15T14:30:00",
                           feature_available_at="2026-12-15T14:40:00", prediction_cutoff="2026-12-15T15:05:00",
                           local_evidence_verified=True) == "strict_pit_pass"


def test_pit_tz_independent():
    calls = [
        (dict(data_as_of="2026-12-15", first_observed_at="2026-12-15T16:00:00",
              prediction_cutoff="2026-12-15T15:00:00"), "historical_non_pit"),
        (dict(data_as_of="2026-12-15", first_observed_at="2026-12-15T14:00:00",
              fetched_at="2026-12-15T14:30:00", prediction_cutoff="2026-12-15T15:00:00",
              local_evidence_verified=True), "strict_pit_pass"),
    ]
    old = os.environ.get("TZ")
    res = {}
    try:
        for tz in ("UTC", "America/New_York", "Asia/Shanghai"):
            os.environ["TZ"] = tz
            time.tzset()
            res[tz] = [ss.classify_pit(**kw) for kw, _ in calls]
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()
    assert res["UTC"] == res["America/New_York"] == res["Asia/Shanghai"] == [e for _, e in calls]


# ============ 本地采集证据（P0-02） ============
def test_observe_creates_verified_local_evidence(fresh_db):
    res = ss.observe_and_snapshot("600000", _df(), "2026-12-15", first_observed_at="2026-12-15T16:00:00")
    assert res["data"]["ok"] and res["feature"]["ok"]
    eid = res["local_capture_evidence_id"]
    assert eid
    assert res["evidence_verified"] is True
    assert res["prediction_at"]                      # P0-01 真实预测时点已记录
    ev = ps.get_local_capture_evidence(evidence_id=eid)
    assert ev["evidence_type"] == "local_capture"
    assert ev["verification_status"] == "verified"
    assert ev["data_snapshot_id"] == res["data"]["data_snapshot_id"]


def test_local_evidence_not_auto_verified_then_verify(fresh_db):
    fields = dv.data_snapshot_fields(_df())
    dsid = ps.save_data_snapshot_metadata(
        "600000", fields["source"], fields["adjust"], fields["data_asof"], fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"],
        content_json=fields.get("content_json"), source_version=fields.get("source_version"),
        adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))
    eid = ps.save_local_capture_evidence({
        "provider": fields["source"], "dataset": "ohlcv", "symbol": "600000", "data_snapshot_id": dsid,
        "data_vintage_id": "local_" + dsid, "content_hash": fields["content_hash"],
        "schema_version": fields["schema_version"], "adjust_factor_version": fields.get("adjust_factor_version"),
        "captured_at": "2026-12-15T16:00:00", "fetched_at": "2026-12-15T16:00:00"})
    assert ps.get_local_capture_evidence(evidence_id=eid)["verification_status"] == "pending"  # 不自动 verified
    assert ps.verify_local_capture_evidence(eid)["ok"] is True


def test_local_evidence_content_hash_tamper_rejected(fresh_db):
    res = ss.observe_and_snapshot("600000", _df(), "2026-12-15")
    eid = res["local_capture_evidence_id"]
    with ps._lock, ps._conn() as c:
        c.execute("UPDATE local_capture_evidence SET content_hash=? WHERE evidence_id=?", ("deadbeef", eid))
    vr = ps.verify_local_capture_evidence(eid)
    assert vr["ok"] is False
    assert any("content_hash" in r for r in vr["reasons"])


# ============ 证据链路关联（P0-03） ============
def test_evidence_threaded_through_label(fresh_db):
    _cal()
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-07",
                                           _provider=_prov(end="2026-12-15", first_observed="2026-12-07T16:00:00"))
    st = crepo.get_state("600000", "2026-12-07")
    assert st["status"] == "complete" and st["local_capture_evidence_id"]
    maturity_service.process_maturity(["600000"], today="2026-12-31")
    labs = ps.list_multitarget_labels("600000")
    assert labs
    for l in labs:
        assert l["local_capture_evidence_id"] == st["local_capture_evidence_id"]
        assert l["snapshot_id"] == st["data_snapshot_id"]


def test_e2e_association_chain_complete(fresh_db):
    _cal()
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-07",
                                           _provider=_prov(end="2026-12-15", first_observed="2026-12-07T16:00:00"))
    st = crepo.get_state("600000", "2026-12-07")
    dsid = st["data_snapshot_id"]
    fsid = st["feature_snapshot_id"]
    eid = st["local_capture_evidence_id"]
    assert dsid and fsid and eid
    assert ps.get_data_snapshot_content(dsid)                       # Data Snapshot 存在
    ev = ps.get_local_capture_evidence(evidence_id=eid)
    assert ev["data_snapshot_id"] == dsid                            # 证据精确绑定快照
    fs = ps.get_feature_snapshot(fsid)
    assert fs and fs.get("source_data_snapshot_id") == dsid          # Feature 绑定 Data Snapshot


def test_builder_blocked_without_enough_real_samples(fresh_db):
    # 端到端数据集构建器可运行，但真实样本不足 → 如实 BLOCKED（不伪造 trainable）
    _cal()
    from app.prediction.models import multitarget as mt
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-07",
                                           _provider=_prov(end="2026-12-15", first_observed="2026-12-07T16:00:00"))
    maturity_service.process_maturity(["600000"], today="2026-12-31")
    r = mt.build_multitarget_dataset_from_store("600000", horizon_id="T+1", training_cutoff="2026-12-31")
    assert r.get("trainable") is False
    assert r.get("status") == "blocked"


# ============ 调度器停止诚实性（P1-01） ============
def test_stop_scheduler_returns_real_result_dict(fresh_db):
    r = scheduler.stop_scheduler()
    assert isinstance(r, dict) and "all_stopped" in r and "active_run_tasks" in r


def test_stop_scheduler_reports_active_task(fresh_db):
    acq = run_task_store.acquire("runX", "2026-12-15", 60, stale_after=120, now_iso=timeutil.now_iso())
    assert acq["acquired"] is True
    s = scheduler.Scheduler(lambda: [])
    res = s.stop()                                   # 无 loop 线程，但有活跃后台任务
    assert res["all_stopped"] is False
    assert "runX" in res["active_run_tasks"]
    run_task_store.finish("runX", "completed", timeutil.now_iso())
    assert s.stop()["all_stopped"] is True
