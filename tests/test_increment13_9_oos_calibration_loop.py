"""增量13.9 收尾 · 校准证据库 + 真实 OOS 生产闭环 验收测试。

覆盖：
- 校准证据库注册/读取/过期语义；
- build_calibration 由真实 ELIGIBLE OOS 残差生成 validated 校准证据（不足→INSUFFICIENT）；
- decision_service._resolve_calibration 真实使用校准证据（validated→split_conformal_oos_validated；
  过期→nominal_uncalibrated + expired）；
- run_oos_evaluation 用「预测事件 + 成熟标签」跑通 ELIGIBLE OOS 闭环。
全部真实断言，不放宽门禁。
"""
from __future__ import annotations

import json
import time

import pytest

import app.prediction.config as pconfig
from app.prediction.oos_evaluation import repository as oosrepo, schemas, pipeline
from app.prediction.calibration import store as cal_store
from app.prediction.decision import decision_service as dsvc
from app.prediction.models import artifact_registry as ar


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    ar.reset_for_tests()
    cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests()
    ar.reset_for_tests()
    cal_store.reset_for_tests()


def _dist(base=100.0):
    return {t: {"p10": base - 2, "p25": base - 1, "p50": base, "p75": base + 1, "p90": base + 2}
            for t in ("high", "low", "close")}


def _actual(base=100.0):
    return {"high": base + 0.5, "low": base - 0.5, "close": base}


def _add_elig(symbol, horizon, mn, mv, dist, actual, i):
    rec = schemas.empty_record()
    rec.update({
        "prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i,
        "symbol": symbol, "horizon": horizon, "model_name": mn, "model_version": mv,
        "feature_version": "fv1", "calibration_version": "cv1",
        "prediction_distribution_json": json.dumps(dist),
        "actual_ohlc_json": json.dumps(actual),
        "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
        "oos_status": schemas.OOS_VALID, "sample_date": "2026-05-%02d" % ((i % 28) + 1),
        "calculation_version": "oos_calculation_v1", "is_test_fixture": 0,
    })
    return oosrepo.save_evaluation(rec)


# ---- 1. 校准证据库注册/读取 ----
def test_cal_store_roundtrip(db):
    cal_store.register_evidence({"model_name": "lightgbm", "model_version": "v1", "horizon": "T+1",
                                 "calibration_version": "cv1", "status": "validated",
                                 "calibrated_coverage": 0.85, "sample_count": 25,
                                 "sample_period": "2026-05-01~2026-05-25", "qhat_json": {"close": 0.5}})
    g = cal_store.get_calibration_evidence(model_name="lightgbm", model_version="v1",
                                           horizon="T+1", calibration_version="cv1")
    assert g is not None
    assert g["validated"] is True and g["expired"] is False
    assert g["sample_count"] == 25 and g["coverage"] == 0.85


# ---- 2. build_calibration 从真实 OOS 生成 validated 证据 ----
def test_build_calibration_from_oos(db):
    for i in range(25):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    assert res["status"] == "OK"
    assert res["sample_count"] == 25
    assert res["calibrated_coverage"] >= 0.8
    g = cal_store.get_calibration_evidence(model_name="lightgbm", model_version="v1",
                                           horizon="T+1", calibration_version="cv1")
    assert g is not None and g["validated"] is True


# ---- 3. 样本不足 → INSUFFICIENT（不登记） ----
def test_build_calibration_insufficient(db):
    for i in range(3):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    assert res["status"] == "INSUFFICIENT"
    assert cal_store.get_calibration_evidence(model_name="lightgbm", model_version="v1",
                                              horizon="T+1") is None


# ---- 4. _resolve_calibration 真实使用校准证据 → 已校准 ----
def test_resolve_calibration_uses_evidence(db):
    for i in range(25):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    ev = {"model_name": "lightgbm", "model_version": "v1", "calibration_version": "cv1"}
    cal = dsvc._resolve_calibration(ev, "T+1")
    assert cal["calibration_version"] == "cv1"
    assert cal["calibration_status"] == "split_conformal_oos_validated"
    assert cal["calibration_expired"] is False
    assert cal["calibration_sample_count"] == 25
    assert dsvc._calib_ok({"calibration_status": cal["calibration_status"],
                           "calibration_expired": cal["calibration_expired"]}) is True


# ---- 5. 过期证据 → 不算已校准 ----
def test_resolve_calibration_expired(db):
    cal_store.register_evidence({"model_name": "lightgbm", "model_version": "v1", "horizon": "T+1",
                                 "calibration_version": "cv1", "status": "validated",
                                 "calibrated_coverage": 0.9, "sample_count": 30,
                                 "expires_at": time.time() - 10})
    ev = {"model_name": "lightgbm", "model_version": "v1", "calibration_version": "cv1"}
    cal = dsvc._resolve_calibration(ev, "T+1")
    assert cal["calibration_expired"] is True
    assert cal["calibration_status"] == "nominal_uncalibrated"
    assert dsvc._calib_ok({"calibration_status": cal["calibration_status"],
                           "calibration_expired": True}) is False


# ---- 6. run_oos_evaluation 端到端闭环 ----
def _event_raw():
    return {"prediction_event_id": "peX", "symbol": "600000", "horizon": "T+1",
            "prediction_status": "ok", "prediction_cutoff": "2026-06-01T15:00:00+08:00",
            "data_as_of": "2026-06-01", "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
            "prediction_started_at": "2026-06-01T15:01:00+08:00",
            "prediction_completed_at": "2026-06-01T15:02:00+08:00",
            "feature_version": "fv1", "calibration_version": "cv1",
            "model_name": "lightgbm", "model_version": "v1",
            "pred_distribution_json": json.dumps(_dist())}


def _label_raw():
    return {"label_id": "lbX", "symbol": "600000", "horizon": "T+1",
            "anchor_date": "2026-06-01", "target_date": "2026-06-02", "label_status": "mature",
            "calculation_version": "calc1", "calculation_rule_version": "rule1",
            "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
            "path_min_return_from_entry": -0.08, "path_max_return_from_entry": 0.05, "target_return": 0.03,
            "reference_return_from_anchor_close": 0.03, "executable_return_from_next_open": 0.028,
            "vendor_evidence_id": "vv1", "snapshot_id": "ds1", "price_data_version": "pdv1",
            "provider": "eastmoney", "label_available_at": "2026-06-02T15:00:00+08:00",
            "label_availability_source": "vendor_published_at"}


def test_run_oos_evaluation_closed_loop(db, monkeypatch):
    import app.prediction.prediction_events as pe
    import app.prediction.phase1_store as ps
    ar.register_artifact({"artifact_id": "A1", "model_name": "lightgbm", "model_version": "v1",
                          "algorithm_version": "reg:quantileerror",
                          "training_cutoff": "2026-05-30T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "artifact_purpose": "production", "training_sample_count": 100})
    ev, lb = _event_raw(), _label_raw()
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda **kw: [lb])
    monkeypatch.setattr(pe, "list_prediction_events", lambda **kw: [ev])
    monkeypatch.setattr(pe, "get_prediction_event",
                        lambda eid: ev if eid == ev["prediction_event_id"] else None)
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: lb if lid == lb["label_id"] else None)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))
    summary = pipeline.run_oos_evaluation(symbol="600000", horizon="T+1")
    assert summary["matched"] >= 1
    assert summary["evaluated"] >= 1
    assert summary["eligible"] >= 1
    # 闭环产物已入库，可被聚合/校准消费
    assert oosrepo.count(eligibility_status=schemas.ELIGIBLE) >= 1
