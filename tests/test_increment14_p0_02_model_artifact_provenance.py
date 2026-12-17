"""增量14.0 · P0-02 模型产物溯源（服务端反查）集成测试（隔离临时 SQLite）。

覆盖：有效产物通过 / 产物不存在 / 无 artifact_id 且 require / 模型版本错配 / 训练指纹缺失 /
fixture 用途 / 特征版本错配 / 统计基准合法 / 调用方伪造 model_info 被忽略。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import model_artifact_registry as mar
from app.prediction.oos_evaluation import validator, schemas


def _dist(base=100.0):
    return {t: {"p10": base * 0.97, "p25": base * 0.99, "p50": base,
                "p75": base * 1.01, "p90": base * 1.03} for t in ("high", "low", "close")}


def _label(**over):
    l = {"label_id": "lb-1", "symbol": "600000", "horizon": "T+1",
         "anchor_date": "2026-06-01", "target_date": "2026-06-02", "label_status": "mature",
         "calculation_version": "calc1", "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
         "path_min_return_from_entry": -0.03, "path_max_return_from_entry": 0.05,
         "target_return": 0.02, "reference_return_from_anchor_close": 0.02,
         "executable_return_from_next_open": 0.018, "vendor_evidence_id": "vv1",
         "snapshot_id": "ds1", "price_data_version": "pdv1", "provider": "eastmoney",
         "label_available_at": "2026-06-02T15:00:00+08:00", "label_availability_source": "vendor_published_at"}
    l.update(over)
    return l


def _mk_event(model_name="lightgbm", model_version="v1", feature_version="fv1", aid=None):
    return pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name=model_name, model_version=model_version, feature_version=feature_version,
        calibration_version="cv1", prediction_cutoff="2026-06-01T15:00:00+08:00",
        prediction_status="produced", pred_distribution=_dist(), model_artifact_id=aid)


def _ml_artifact(**over):
    kw = dict(model_name="lightgbm", model_version="v1", artifact_purpose="production",
              parameters_hash="params1", training_cutoff="2026-05-30T15:00:00+08:00",
              training_dataset_fingerprint="fp1", training_data_available_at="2026-05-30T14:00:00+08:00",
              feature_version="fv1", feature_schema_version="v2", status="active")
    kw.update(over)
    return mar.register_artifact(**kw)


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    mar.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    # 隔离 P0-02：PIT 与标签外部条件置为通过，仅考察模型产物服务端溯源
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: _label() if lid == "lb-1" else None)
    yield
    mar.reset_for_tests()


def _validate(ev, require=True, model_info=None):
    return validator.validate(ev["prediction_event_id"], "lb-1",
                              model_info=model_info, require_artifact_provenance=require)


# ---- registry 基本能力 ----
def test_registry_register_get_idempotent(tmpdb):
    a1 = mar.register_artifact(model_name="lk", model_version="v1", artifact_purpose="production",
                               algorithm_version="a1", parameters_hash="p1", status="active")
    a2 = mar.register_artifact(model_name="lk", model_version="v1", artifact_purpose="production",
                               algorithm_version="a1", parameters_hash="p1", status="active")
    assert a1["model_artifact_id"] == a2["model_artifact_id"]  # 幂等
    assert mar.get_artifact(a1["model_artifact_id"])["model_name"] == "lk"


# ---- 有效产物通过 ----
def test_valid_ml_artifact_eligible(tmpdb):
    aid = _ml_artifact()["model_artifact_id"]
    ev = _mk_event(aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.ELIGIBLE, v["eligibility_reasons"]


def test_statistical_baseline_artifact_eligible(tmpdb):
    aid = mar.register_artifact(model_name="statistical_mc", model_version="v1",
                                artifact_purpose="production", algorithm_version="statistical_mc_v1",
                                parameters_hash="p1", feature_version="fv1", status="active")["model_artifact_id"]
    ev = _mk_event(model_name="statistical_mc", model_version="v1", aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.ELIGIBLE, v["eligibility_reasons"]


# ---- 失败/阻断 ----
def test_artifact_not_found_blocked(tmpdb):
    ev = _mk_event(aid="art-does-not-exist")
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_not_found" in r for r in v["eligibility_reasons"])


def test_missing_artifact_id_with_require_blocked(tmpdb):
    ev = _mk_event(aid=None)
    v = _validate(ev, require=True)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_id_missing" in r for r in v["eligibility_reasons"])


def test_model_version_mismatch_rejected(tmpdb):
    aid = _ml_artifact(model_version="v2")["model_artifact_id"]  # 产物 v2
    ev = _mk_event(model_version="v1", aid=aid)                  # 事件 v1
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("artifact_model_version_mismatch" in r for r in v["eligibility_reasons"])


def test_feature_version_mismatch_blocked(tmpdb):
    aid = _ml_artifact(feature_version="fv2")["model_artifact_id"]
    ev = _mk_event(feature_version="fv1", aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("artifact_feature_version_mismatch" in r for r in v["eligibility_reasons"])


def test_training_fingerprint_missing_blocked(tmpdb):
    aid = _ml_artifact(training_dataset_fingerprint=None)["model_artifact_id"]
    ev = _mk_event(aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_training_fingerprint_missing" in r for r in v["eligibility_reasons"])


def test_training_cutoff_after_prediction_rejected(tmpdb):
    aid = _ml_artifact(training_cutoff="2026-06-05T15:00:00+08:00")["model_artifact_id"]  # 晚于预测
    ev = _mk_event(aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("model_training_cutoff_not_before_prediction" in r for r in v["eligibility_reasons"])


def test_fixture_purpose_blocked(tmpdb):
    aid = _ml_artifact(artifact_purpose="fixture")["model_artifact_id"]
    ev = _mk_event(aid=aid)
    v = _validate(ev)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_not_production_purpose" in r for r in v["eligibility_reasons"])


# ---- 调用方伪造 model_info 被忽略（服务端产物权威）----
def test_caller_model_info_ignored_when_artifact_present(tmpdb):
    # 事件绑定一个不存在的产物；调用方却塞入看似完美的 model_info —— 必须因服务端查不到而 BLOCKED
    forged = {"model_name": "lightgbm", "model_version": "v1", "artifact_purpose": "production",
              "training_cutoff": "2026-05-30T15:00:00+08:00", "training_dataset_fingerprint": "fpX"}
    ev = _mk_event(aid="art-forged-not-real")
    v = _validate(ev, require=True, model_info=forged)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_not_found" in r for r in v["eligibility_reasons"])
