"""增量13.9 收尾 · 校准证据库 + 真实 OOS 生产闭环 验收测试（13.9c 更新：时间隔离 + 完整身份）。

更新点：
- build_calibration 现按时间隔离（校准集算 qhat / 独立验证集验证），需更多样本 + 登记制品；
- 校准证据绑定 symbol+artifact_id，_resolve_calibration 按完整身份查询。
真实断言，不放宽门禁。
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


def _artifact(mn="lightgbm", mv="v1", aid="A1"):
    ar.register_artifact({"artifact_id": aid, "model_name": mn, "model_version": mv,
                          "algorithm_version": "reg:quantileerror",
                          "training_cutoff": "2026-05-30T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "artifact_purpose": "production", "training_sample_count": 100})


def _add_elig(symbol, horizon, mn, mv, dist, actual, i):
    rec = schemas.empty_record()
    rec.update({
        "prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i,
        "symbol": symbol, "horizon": horizon, "model_name": mn, "model_version": mv,
        "feature_version": "fv1", "calibration_version": "cv1",
        "prediction_distribution_json": json.dumps(dist), "actual_ohlc_json": json.dumps(actual),
        "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
        "oos_status": schemas.OOS_VALID, "sample_date": "2026-05-%02d" % ((i % 28) + 1),
        "calculation_version": "oos_calculation_v1", "is_test_fixture": 0,
    })
    return oosrepo.save_evaluation(rec)


def test_cal_store_roundtrip(db):
    cal_store.register_evidence({"symbol": "600000", "model_name": "lightgbm", "model_version": "v1",
                                 "horizon": "T+1", "artifact_id": "A1", "feature_version": "fv1",
                                 "calibration_version": "cv1", "status": "validated",
                                 "calibrated_coverage": 0.85, "validation_sample_count": 25,
                                 "sample_period": "2026-05-01~2026-05-25", "qhat_json": {"close": 0.5}})
    g = cal_store.get_calibration_evidence(symbol="600000", model_name="lightgbm", model_version="v1",
                                           artifact_id="A1", horizon="T+1", calibration_version="cv1")
    assert g is not None and g["validated"] is True and g["expired"] is False
    assert g["sample_count"] == 25 and g["coverage"] == 0.85
    # P0-02：不同股票 / 不同制品 不共享
    assert cal_store.get_calibration_evidence(symbol="999999", model_name="lightgbm", model_version="v1",
                                              artifact_id="A1", horizon="T+1", calibration_version="cv1") is None


def test_build_calibration_from_oos(db):
    _artifact()
    for i in range(45):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    assert res["status"] == "OK"
    assert res["calibration_sample_count"] >= 20 and res["validation_sample_count"] >= 6
    assert res["calibrated_coverage"] >= 0.8
    assert res["calibration_period"] and res["validation_period"]
    g = cal_store.get_calibration_evidence(symbol="600000", model_name="lightgbm", model_version="v1",
                                           artifact_id="A1", horizon="T+1", calibration_version="cv1")
    assert g is not None and g["validated"] is True
    assert len(g["calibration_sample_ids"]) >= 20 and len(g["validation_sample_ids"]) >= 6


def test_build_calibration_insufficient(db):
    _artifact()
    for i in range(3):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    assert res["status"] == "INSUFFICIENT"


def test_resolve_calibration_uses_evidence(db):
    _artifact()
    for i in range(45):
        _add_elig("600000", "T+1", "lightgbm", "v1", _dist(), _actual(), i)
    pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    ev = {"symbol": "600000", "model_name": "lightgbm", "model_version": "v1", "calibration_version": "cv1"}
    cal = dsvc._resolve_calibration(ev, "T+1")
    assert cal["calibration_version"] == "cv1"
    assert cal["calibration_status"] == "split_conformal_oos_validated"
    assert cal["calibration_expired"] is False
    assert dsvc._calib_ok({"calibration_status": cal["calibration_status"],
                           "calibration_expired": cal["calibration_expired"]}) is True


def test_resolve_calibration_expired(db):
    _artifact()
    cal_store.register_evidence({"symbol": "600000", "model_name": "lightgbm", "model_version": "v1",
                                 "horizon": "T+1", "artifact_id": "A1", "feature_version": "fv1",
                                 "calibration_version": "cv1", "status": "validated",
                                 "calibrated_coverage": 0.9, "validation_sample_count": 30,
                                 "expires_at": time.time() - 10})
    ev = {"symbol": "600000", "model_name": "lightgbm", "model_version": "v1", "calibration_version": "cv1"}
    cal = dsvc._resolve_calibration(ev, "T+1")
    assert cal["calibration_expired"] is True
    assert cal["calibration_status"] == "nominal_uncalibrated"


def _event_raw(eid="peX", mn="lightgbm", mv="v1"):
    return {"prediction_event_id": eid, "symbol": "600000", "horizon": "T+1",
            "prediction_status": "ok", "prediction_cutoff": "2026-06-01T15:00:00+08:00",
            "data_as_of": "2026-06-01", "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
            "prediction_started_at": "2026-06-01T15:01:00+08:00",
            "prediction_completed_at": "2026-06-01T15:02:00+08:00",
            "feature_version": "fv1", "calibration_version": "cv1",
            "model_name": mn, "model_version": mv, "pred_distribution_json": json.dumps(_dist())}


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


def _install(monkeypatch, events, labels):
    import app.prediction.prediction_events as pe
    import app.prediction.phase1_store as ps
    em = {e["prediction_event_id"]: e for e in events}
    lm = {l["label_id"]: l for l in labels}
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda **kw: list(labels))
    monkeypatch.setattr(pe, "list_prediction_events", lambda **kw: list(events))
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: em.get(eid))
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: lm.get(lid))
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))


def test_run_oos_evaluation_closed_loop(db, monkeypatch):
    _artifact()
    _install(monkeypatch, [_event_raw()], [_label_raw()])
    summary = pipeline.run_oos_evaluation(symbol="600000", horizon="T+1")
    assert summary["matched"] >= 1 and summary["evaluated"] >= 1 and summary["eligible"] >= 1
    assert oosrepo.count(eligibility_status=schemas.ELIGIBLE) >= 1


def test_run_oos_evaluation_multimodel_all_events(db, monkeypatch):
    """P0-03：同一标签对应 LightGBM/XGBoost/ARIMA/Ensemble 四条事件 → 各自独立评价记录。"""
    for mn, mv, aid in (("lightgbm", "v1", "Agb"), ("xgboost", "v1", "Axg"),
                        ("arima", "v1", "Aar"), ("ensemble", "v1", "Aen")):
        _artifact(mn, mv, aid)
    events = [_event_raw("pe-gb", "lightgbm", "v1"), _event_raw("pe-xg", "xgboost", "v1"),
              _event_raw("pe-ar", "arima", "v1"), _event_raw("pe-en", "ensemble", "v1")]
    _install(monkeypatch, events, [_label_raw()])
    summary = pipeline.run_oos_evaluation(symbol="600000", horizon="T+1")
    # 4 个模型事件都必须被评价（不再只取 cand[0]）
    assert summary["evaluated"] == 4
    assert summary["eligible"] == 4
    # 每个模型独立分组
    assert set(summary["by_model"].keys()) == {"lightgbm@v1", "xgboost@v1", "arima@v1", "ensemble@v1"}
    assert oosrepo.count(eligibility_status=schemas.ELIGIBLE) == 4
    # 幂等：再跑一次不新增记录
    pipeline.run_oos_evaluation(symbol="600000", horizon="T+1")
    assert oosrepo.count(eligibility_status=schemas.ELIGIBLE) == 4
