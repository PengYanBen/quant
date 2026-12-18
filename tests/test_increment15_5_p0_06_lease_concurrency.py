"""增量15.5 · P0-06 批次并发原子租约 —— 真实 SQLite 集成测试。

要求：同一 batch_id 不能被两个 Worker 无保护执行；原子领取（SQLite 条件 UPDATE）+ 租约过期可回收 +
恢复结束释放租约。覆盖：原子领取/释放、过期回收、外部持锁时恢复返回 batch_locked、正常恢复后释放租约。
"""
from __future__ import annotations

import time

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import repository as oosrepo, schemas
from app.prediction.oos_evaluation import batch_evaluation_service as B


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    try:
        ps._inited[0] = False
    except Exception:
        pass
    try:
        pe.init_prediction_event_tables()
    except Exception:
        pass
    ps.init_phase1_tables()
    oosrepo.init_oos_tables()
    yield


def _mk_pair(symbol, horizon="T+1", anchor="2026-06-01"):
    lid = "lb-%s-%s" % (symbol, horizon)
    ps.save_multitarget_labels([{
        "label_id": lid, "symbol": symbol, "horizon": horizon, "anchor_date": anchor,
        "target_date": "2026-06-02", "label_status": "mature", "calculation_version": "c1",
        "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
        "provider": "eastmoney", "dataset": "ohlcv", "data_vintage_id": "vint1",
        "vendor_evidence_id": "vv1", "price_data_version": "pdv1", "content_hash": "pdv1",
        "vendor_published_at": "2026-06-02T15:00:00+08:00",
        "label_observed_at": "2026-06-02T15:05:00+08:00",
        "label_available_at": "2026-06-02T15:00:00+08:00",
        "label_availability_source": "vendor_published_at"}])
    ev = pe.create_prediction_event(
        symbol=symbol, horizon=horizon,
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1", feature_version="fv1", calibration_version="cv1",
        prediction_cutoff="2026-06-01T15:00:00+08:00", prediction_status="produced",
        pred_distribution={"high": {"p50": 101.0}, "low": {"p50": 99.0}, "close": {"p50": 100.0}},
        model_artifact_id="art1", data_as_of=anchor)
    return ev["prediction_event_id"], lid


def test_lease_atomic_claim_and_release(env):
    _mk_pair("600000", "T+1")
    bid = B.run_batch_evaluation_isolated_for_tests()["batch_id"]
    assert oosrepo.acquire_batch_lease(bid, "A", ttl_seconds=300) is True
    assert oosrepo.acquire_batch_lease(bid, "B", ttl_seconds=300) is False   # A 持有中
    oosrepo.release_batch_lease(bid, "A")
    assert oosrepo.acquire_batch_lease(bid, "B", ttl_seconds=300) is True   # 释放后可领取


def test_lease_expiry_recovery(env):
    _mk_pair("600000", "T+1")
    bid = B.run_batch_evaluation_isolated_for_tests()["batch_id"]
    assert oosrepo.acquire_batch_lease(bid, "A", ttl_seconds=0.1) is True
    assert oosrepo.acquire_batch_lease(bid, "B", ttl_seconds=300) is False   # 未过期
    time.sleep(0.2)
    assert oosrepo.acquire_batch_lease(bid, "B", ttl_seconds=300) is True    # 过期可回收


def test_resume_locked_when_lease_held(env):
    _mk_pair("600000", "T+1")
    bid = B.run_batch_evaluation_isolated_for_tests()["batch_id"]
    assert oosrepo.acquire_batch_lease(bid, "other-worker", ttl_seconds=300) is True
    r2 = B.resume_batch_evaluation(bid)
    assert r2["status"] == "batch_locked"
    assert "batch_lease_held" in (r2.get("error") or "")
    oosrepo.release_batch_lease(bid, "other-worker")
    r3 = B.resume_batch_evaluation(bid)
    assert r3["status"] != "batch_locked"


def test_resume_releases_lease(env):
    _mk_pair("600000", "T+1")
    bid = B.run_batch_evaluation_isolated_for_tests()["batch_id"]
    B.resume_batch_evaluation(bid)
    lease = oosrepo.get_batch_lease(bid)
    assert lease is not None
    assert lease["lease_owner"] is None   # 处理完必须释放，避免永久占用
