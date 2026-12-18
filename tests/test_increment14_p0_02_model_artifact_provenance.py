"""增量14.0b · P0-02 模型产物溯源 + 正式门禁加固 集成测试（隔离临时 SQLite）。

覆盖 14.0b 审查项：
- 正式 evaluation_service.evaluate 强制 require_artifact_provenance（缺 artifact_id → BLOCKED；伪造 model_info 被忽略）。
- 显式 model_type（ML/STATISTICAL/ENSEMBLE）；ML 训练证据缺失不得被误判为统计模型。
- artifact_purpose 白名单（仅 production）。
- Feature Snapshot 服务端核验（版本/Schema/来源快照绑定）。
- Registry 内容哈希与冲突检测（同 identity 不一致内容 → 冲突）。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import model_artifact_registry as mar
from app.prediction.oos_evaluation import validator, evaluation_service, schemas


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
         "dataset": "ohlcv", "data_vintage_id": "vint1", "content_hash": "pdv1",
         "vendor_published_at": "2026-06-02T15:00:00+08:00",
         "label_observed_at": "2026-06-02T15:05:00+08:00",
         "label_available_at": "2026-06-02T15:00:00+08:00", "label_availability_source": "vendor_published_at"}
    l.update(over)
    return l


def _fs(fv="fv1", fsv="v2"):
    return {"snapshot_id": "fs1", "symbol": "600000", "anchor_date": "2026-06-01",
            "feature_version": fv, "feature_schema_version": fsv, "source_data_version": "sdv1",
            "source_data_snapshot_id": "ds1", "available_at": "2026-06-01T14:00:00+08:00",
            "computed_at": 1.0}


def _mk_event(aid=None, model_name="lightgbm", model_version="v1", feature_version="fv1"):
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
    kw = dict(model_name="lightgbm", model_version="v1", model_family="ML", model_type="ML",
              provenance_policy="require_training", artifact_purpose="production",
              parameters_hash="params1", training_cutoff="2026-05-30T15:00:00+08:00",
              training_dataset_fingerprint="fp1", training_data_available_at="2026-05-30T14:00:00+08:00",
              feature_version="fv1", feature_schema_version="v2", status="active")
    kw.update(over)
    return mar.register_artifact(**kw)


def _stat_artifact(**over):
    kw = dict(model_name="statistical_mc", model_version="v1", model_family="STATISTICAL",
              model_type="STATISTICAL", provenance_policy="statistical_input_snapshot",
              artifact_purpose="production", algorithm_version="statistical_mc_v1",
              parameters_hash="p1", feature_version="fv1", feature_schema_version="v2", status="active")
    kw.update(over)
    return mar.register_artifact(**kw)


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    mar.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: _label() if lid == "lb-1" else None)
    monkeypatch.setattr(ps, "get_feature_snapshot", lambda sid: _fs() if sid == "fs1" else None)
    # 14.0c P0-01：正式 OOS 需从数据库重读真实且已验证的 vendor 证据；happy-path 夹具需提供真实证据行
    if hasattr(ps, "_inited"):
        try:
            ps._inited[0] = False
        except Exception:
            pass
    ps.init_phase1_tables()
    ps.save_data_snapshot_metadata("600000", "eastmoney", "qfq", "2026-01-01", "fp-ds1",
        content_hash="pdv1", snapshot_id="ds1",
        source_version="sv1", adjust_method="qfq", adjust_factor_version="qfq_v1")
    ps.save_vendor_vintage_evidence({
        "evidence_id": "vv1", "provider": "eastmoney", "dataset": "ohlcv", "symbol": "600000",
        "data_vintage_id": "vint1", "vendor_published_at": "2026-06-02T15:00:00+08:00",
        "content_hash": "pdv1", "source": "vendor_api", "adjust_method": "qfq",
        "adjust_factor_version": "qfq_v1", "schema_version": "v1",
        "verification_status": "verified", "verified_at": "2026-06-02T15:00:00+08:00"})
    yield
    mar.reset_for_tests()


def _validate(ev, require=True, model_info=None):
    return validator.validate(ev["prediction_event_id"], "lb-1",
                              model_info=model_info, require_artifact_provenance=require)


# ---- Registry: 幂等 / 冲突 ----
def test_registry_idempotent_same_content(tmpdb):
    a1 = _ml_artifact()
    a2 = _ml_artifact()
    assert a1["model_artifact_id"] == a2["model_artifact_id"]


def test_registry_content_conflict(tmpdb):
    _ml_artifact(parameters_hash="params1")
    with pytest.raises(mar.ArtifactConflictError):
        _ml_artifact(parameters_hash="params2")  # 同 identity 不同内容 → 冲突


# ---- 有效通过 ----
def test_valid_ml_eligible(tmpdb):
    aid = _ml_artifact()["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.ELIGIBLE, v["eligibility_reasons"]


def test_valid_statistical_eligible(tmpdb):
    aid = _stat_artifact()["model_artifact_id"]
    v = _validate(_mk_event(aid=aid, model_name="statistical_mc"))
    assert v["eligibility_status"] == schemas.ELIGIBLE, v["eligibility_reasons"]


# ---- 失败/阻断（正式门禁）----
def test_artifact_not_found_blocked(tmpdb):
    v = _validate(_mk_event(aid="art-nope"))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_not_found" in r for r in v["eligibility_reasons"])


def test_missing_artifact_id_blocked(tmpdb):
    v = _validate(_mk_event(aid=None), require=True)
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_id_missing" in r for r in v["eligibility_reasons"])


def test_model_version_mismatch_rejected(tmpdb):
    aid = _ml_artifact(model_version="v2")["model_artifact_id"]
    v = _validate(_mk_event(aid=aid, model_version="v1"))
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("artifact_model_version_mismatch" in r for r in v["eligibility_reasons"])


def test_training_fingerprint_missing_blocked(tmpdb):
    aid = _ml_artifact(training_dataset_fingerprint=None)["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_training_fingerprint_missing" in r for r in v["eligibility_reasons"])


def test_training_cutoff_after_prediction_rejected(tmpdb):
    aid = _ml_artifact(training_cutoff="2026-06-05T15:00:00+08:00")["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("model_training_cutoff_not_before_prediction" in r for r in v["eligibility_reasons"])


def test_purpose_whitelist_non_production_blocked(tmpdb):
    aid = _ml_artifact(artifact_purpose="research")["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("artifact_not_production_purpose" in r for r in v["eligibility_reasons"])


def test_model_type_missing_blocked(tmpdb):
    aid = _ml_artifact(model_type=None, model_family=None)["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_type_missing_or_unknown" in r for r in v["eligibility_reasons"])


def test_ml_training_missing_not_misclassified_as_statistical(tmpdb):
    # ML 但训练截止缺失：绝不能被当成统计模型放行，必须 BLOCKED 训练证据
    aid = _ml_artifact(training_cutoff=None, training_dataset_fingerprint=None)["model_artifact_id"]
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_training_cutoff_missing" in r for r in v["eligibility_reasons"])


def test_feature_snapshot_mismatch_blocked(tmpdb, monkeypatch):
    aid = _ml_artifact()["model_artifact_id"]
    # 服务端 Feature Snapshot 的 feature_version 与事件/产物不一致
    monkeypatch.setattr(ps, "get_feature_snapshot", lambda sid: _fs(fv="fvX"))
    v = _validate(_mk_event(aid=aid))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("feature_version_mismatch" in r for r in v["eligibility_reasons"])


# ---- 正式 evaluation_service.evaluate 门禁（真实调用链）----
def test_formal_evaluate_missing_artifact_blocked(tmpdb):
    ev = _mk_event(aid=None)
    rec = evaluation_service.evaluate(ev["prediction_event_id"], "lb-1", fixture_mode=False)
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "model_artifact_id_missing" in (rec["eligibility_reasons_json"] or "")


def test_formal_evaluate_ignores_forged_model_info(tmpdb):
    ev = _mk_event(aid=None)
    forged = {"model_name": "lightgbm", "model_version": "v1", "artifact_purpose": "production",
              "training_cutoff": "2026-05-30T15:00:00+08:00", "training_dataset_fingerprint": "fpX",
              "is_statistical_baseline": False, "is_ensemble": False}
    rec = evaluation_service.evaluate(ev["prediction_event_id"], "lb-1",
                                      model_info=forged, fixture_mode=False)
    # 正式路径忽略调用方 model_info → 缺 artifact_id → BLOCKED，伪造证据无法通过
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "model_artifact_id_missing" in (rec["eligibility_reasons_json"] or "")


def test_formal_evaluate_happy_path_records_artifact_and_fingerprint(tmpdb):
    aid = _ml_artifact()["model_artifact_id"]
    ev = _mk_event(aid=aid)
    rec = evaluation_service.evaluate(ev["prediction_event_id"], "lb-1", fixture_mode=False)
    assert rec["eligibility_status"] == schemas.ELIGIBLE, rec.get("eligibility_reasons_json")
    assert rec["model_artifact_id"] == aid
    assert rec["evidence_fingerprint"]
    assert rec["evaluation_status"] == schemas.EVAL_EVALUATED
