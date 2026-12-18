"""增量15.5 · P0-06 恢复前配置指纹核对 —— 真实 SQLite 集成测试。

缺陷：15.4 恢复时只比较 evaluator_version / calculation_version，未核对 configuration_fingerprint
覆盖的 symbols / horizons / fixture_mode；恢复期间修改这些配置仍被静默接受 → 污染后续批次。
修复：恢复前若显式提供了与原批次不同的 symbols/horizons/fixture_mode → 返回 version_mismatch；
未提供则继承原批次配置续跑；原 config_json 不被覆盖。
"""
from __future__ import annotations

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


def test_resume_same_config_ok(env):
    _mk_pair("600000", "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests()
    r2 = B.resume_batch_evaluation(r1["batch_id"])  # 不提供配置 → 继承原批次
    assert r2["status"] != "version_mismatch", r2


def test_resume_changed_symbols_rejected(env):
    _mk_pair("600000", "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests(symbols=["600000"])
    r2 = B.resume_batch_evaluation(r1["batch_id"], symbols=["600001"])
    assert r2["status"] == "version_mismatch"
    assert "symbols_mismatch" in (r2.get("error") or "")


def test_resume_changed_horizons_rejected(env):
    _mk_pair("600000", "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests(horizons=["T+1"])
    r2 = B.resume_batch_evaluation(r1["batch_id"], horizons=["T+3"])
    assert r2["status"] == "version_mismatch"
    assert "horizons_mismatch" in (r2.get("error") or "")


def test_resume_changed_fixture_mode_rejected(env):
    _mk_pair("600000", "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests()  # fixture_mode=True
    r2 = B.resume_batch_evaluation(r1["batch_id"], fixture_mode=False)
    assert r2["status"] == "version_mismatch"
    assert "fixture_mode_mismatch" in (r2.get("error") or "")


def test_resume_same_config_explicit_ok(env):
    _mk_pair("600000", "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests(symbols=["600000"], horizons=["T+1"])
    r2 = B.resume_batch_evaluation(r1["batch_id"], symbols=["600000"], horizons=["T+1"], fixture_mode=True)
    assert r2["status"] != "version_mismatch", r2
