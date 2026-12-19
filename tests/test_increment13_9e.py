"""Increment 13.9e 验收测试：预测事件制品身份可信校验与 OOS 隔离修复。"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import trading_rules, prediction_events as pe
from app.prediction.calibration import store as cal_store
from app.prediction.decision import estimate_service as es
from app.prediction.models import artifact_registry as ar
from app.prediction.oos_evaluation import repository as oosrepo, schemas, pipeline, aggregation_service as agg

FV = "fv1"
METHOD = "split_conformal_time_split"
MVER = "v2"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()


def _art(aid="A1", mn="lightgbm", mv="v1", fv=FV, purpose="production"):
    ar.register_artifact({"artifact_id": aid, "model_name": mn, "model_version": mv,
                          "feature_version": fv, "artifact_purpose": purpose,
                          "training_cutoff": "2026-01-01T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1"})


def _ev(aid=None, mn="lightgbm", mv="v1", fv=FV):
    return {"model_name": mn, "model_version": mv, "feature_version": fv, "model_artifact_id": aid}


# ============================================================
# P0-01：统一制品身份验证
# ============================================================
def test_event_artifact_valid_match_ok(db):
    _art()
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A1"))
    assert res["status"] == "OK" and res["artifact_id"] == "A1"


def test_event_artifact_wrong_model_name_reject(db):
    _art()
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A1", mn="xgboost"))
    assert res["status"] == "REJECT" and "artifact_identity_mismatch" in res["reason"]


def test_event_artifact_version_mismatch_reject(db):
    _art()
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A1", mv="v9"))
    assert res["status"] == "REJECT"


def test_event_artifact_feature_version_mismatch_reject(db):
    _art()
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A1", fv="fv9"))
    assert res["status"] == "REJECT"


def test_event_artifact_non_production_blocked(db):
    _art(purpose="fixture")
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A1"))
    assert res["status"] == "BLOCKED"


def test_event_artifact_unregistered_reject(db):
    res = ar.resolve_and_validate_event_artifact(_ev(aid="A_missing"))
    assert res["status"] == "REJECT"


def test_event_artifact_no_id_unique_resolve_ok(db):
    _art()
    res = ar.resolve_and_validate_event_artifact(_ev(aid=None))
    assert res["status"] == "OK" and res["artifact_id"] == "A1"


def test_event_artifact_multiple_ambiguous(db):
    _art(aid="A1"); _art(aid="A2")
    res = ar.resolve_and_validate_event_artifact(_ev(aid=None))
    assert res["status"] == "AMBIGUOUS" and res["artifact_id"] is None


def test_artifact_consistency_across_modules(db):
    """OOS 与决策中心对同一事件必须得到一致制品身份。"""
    _art()
    ev = _ev(aid="A1")
    assert ar.resolve_and_validate_event_artifact(ev)["artifact_id"] == "A1"
    assert pipeline._resolve_artifact_id("lightgbm", "v1", FV, ev) == "A1"


def test_create_event_rejects_mismatched_artifact(db):
    _art()
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-06-01T15:00:00+08:00",
        prediction_completed_at="2026-06-01T15:01:00+08:00",
        feature_available_at="2026-06-01T14:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1", feature_version=FV, model_artifact_id="A1")
    assert ev["model_artifact_id"] == "A1"
    with pytest.raises(pe.PredictionEventError):
        pe.create_prediction_event(
            symbol="600000", horizon="T+1",
            prediction_started_at="2026-06-01T15:00:00+08:00",
            prediction_completed_at="2026-06-01T15:01:00+08:00",
            feature_available_at="2026-06-01T14:00:00+08:00",
            input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
            model_name="xgboost", model_version="v1", feature_version=FV, model_artifact_id="A1")


# ============================================================
# P1-01：严格 PIT 分级（非严格不得标 OK）
# ============================================================
def test_non_strict_pit_cannot_be_ok(db, monkeypatch):
    rule = trading_rules.get_rule("600000", reference_price=10.0)
    cfg = es._cost_cfg()
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    _art()  # 13.9f P0-03：fail-closed 要求制品身份可解析；注册 production 制品 A1
    dist = json.dumps({"close": {"p10": 9.9, "p25": 10.2, "p50": 10.5, "p75": 10.8, "p90": 11.0}})
    ev = {"prediction_event_id": "e1", "prediction_status": "ok", "data_as_of": "2026-06-01",
          "prediction_cutoff": "2026-06-01T14:00:00+08:00", "pit_status": "forward_observed",
          "feature_version": FV, "model_artifact_id": "A1", "pred_distribution_json": dist,
          "feature_available_at": "2026-06-01T13:00:00+08:00",
          "prediction_started_at": "2026-06-01T14:00:00+08:00",
          "prediction_completed_at": "2026-06-01T14:30:00+08:00"}
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "NONE"})
    monkeypatch.setattr(es, "_model_oos", lambda *a, **k: {"status": "OK", "sample_count": 5,
                                                           "mae": 0.02, "mfe": 0.05})
    b = es._event_model_block("lightgbm", "v1", {"T+1": [ev]}, "600000", 10.0, 10.1, "main", False,
                              cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    assert b["status"] != "OK"                       # 非严格 PIT 不得标 OK
    assert b["status"] in ("ESTIMATE", "INSUFFICIENT")
    # 同一事件但 STRICT_PIT → OK
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT"})
    b2 = es._event_model_block("lightgbm", "v1", {"T+1": [ev]}, "600000", 10.0, 10.1, "main", False,
                               cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    assert b2["status"] == "OK"


# ============================================================
# P1-02：OOS 完整身份隔离
# ============================================================
def _oos_rec(i, fv, aid):
    r = schemas.empty_record()
    r.update({"prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i, "symbol": "600000",
              "horizon": "T+1", "model_name": "lightgbm", "model_version": "v1",
              "feature_version": fv, "calibration_version": "cv1", "model_artifact_id": aid,
              "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
              "prediction_distribution_json": json.dumps({"close": {"p10": 98, "p25": 99, "p50": 100,
                                                                     "p75": 101, "p90": 102}}),
              "actual_ohlc_json": json.dumps({"high": 101, "low": 99, "close": 100}),
              "calculation_version": "c1", "is_test_fixture": 0})
    return oosrepo.save_evaluation(r)


def test_oos_full_identity_isolation(db):
    _oos_rec(0, "fv1", "A1"); _oos_rec(1, "fv2", "A2")
    a1 = agg.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1", feature_version="fv1")
    a2 = agg.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1", feature_version="fv2")
    a_all = agg.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1")
    assert a1["sample_count"] == 1 and a2["sample_count"] == 1 and a_all["sample_count"] == 2
    # artifact_id 也隔离
    a_art = agg.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1",
                          feature_version="fv1", model_artifact_id="A1")
    a_art_wrong = agg.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1",
                                feature_version="fv1", model_artifact_id="A2")
    assert a_art["sample_count"] == 1 and a_art_wrong["sample_count"] == 0


# ============================================================
# P1-03：校准登记前必须验证制品身份
# ============================================================
def test_build_calibration_blocks_without_artifact(db):
    for i in range(45):
        _oos_rec(i, "fv1", None)  # 无制品记录
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1",
                                     feature_version="fv1", calibration_version="cv1")
    assert res["status"] == "INSUFFICIENT"
    assert "artifact" in res.get("reason", "")
    # 未写入任何 validated 证据
    assert cal_store.get_calibration_evidence(
        symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1",
        artifact_id="A1", feature_version="fv1", calibration_version="cv1",
        method=METHOD, method_version=MVER) is None


# ============================================================
# P1-04：预测事件时间一致性
# ============================================================
def test_select_valid_event_rejects_future_or_missing_cutoff(monkeypatch):
    def dist():
        return json.dumps({"close": {"p10": 98.0, "p25": 99.0, "p50": 100.0, "p75": 101.0, "p90": 102.0}})
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))
    future_cutoff = {"prediction_event_id": "e1", "prediction_status": "ok", "data_as_of": "2026-06-01",
                     "prediction_cutoff": "2026-06-05", "pred_distribution_json": dist()}
    missing_cutoff = {"prediction_event_id": "e2", "prediction_status": "ok", "data_as_of": "2026-06-01",
                      "pred_distribution_json": dist()}
    ok = {"prediction_event_id": "e3", "prediction_status": "ok", "data_as_of": "2026-06-01",
          "prediction_cutoff": "2026-06-01", "pred_distribution_json": dist()}
    assert es._select_valid_event([future_cutoff], "2026-06-01") is None
    assert es._select_valid_event([missing_cutoff], "2026-06-01") is None
    assert es._select_valid_event([future_cutoff, missing_cutoff, ok], "2026-06-01")["prediction_event_id"] == "e3"
