"""增量13.9 · OOS Evidence Integrity + Model-Specific Decision Risk 测试。

覆盖本增量已实现的三块（隔离临时 SQLite）：
- P0-01 Prediction Event 状态协议：真实 created 事件 produced 不被状态误拒；failed 被拒。
- P0-04 严格时间 fail-closed：无时区/非法时间 → BLOCKED；训练截止 >= 预测截止 → REJECTED；合法时区时间 → 通过。
- P0-05 模型专属风险：MAE/MFE 精确按 model/version/feature/calibration 匹配；MFE 缺失不默认 0；trace 字段齐全；不同模型不混合。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import event_status
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import validator, evaluation_service, aggregation_service, repository as oosrepo, schemas
from app.prediction.decision import decision_service


# ---------------- builders ----------------
def _dist(base=100.0):
    return {t: {"p10": base * 0.97, "p25": base * 0.99, "p50": base, "p75": base * 1.01, "p90": base * 1.03}
            for t in ("high", "low", "close")}


def _event(**over):
    e = {
        "prediction_event_id": over.get("prediction_event_id", "pe-1"),
        "symbol": over.get("symbol", "600000"),
        "horizon": over.get("horizon", "T+1"),
        "prediction_status": over.get("prediction_status", "produced"),
        "prediction_cutoff": over.get("prediction_cutoff", "2026-06-01T15:00:00+08:00"),
        "prediction_started_at": over.get("prediction_started_at", "2026-06-01T15:01:00+08:00"),
        "prediction_completed_at": over.get("prediction_completed_at", "2026-06-01T15:02:00+08:00"),
        "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
        "model_name": "lightgbm", "model_version": "v1",
        "feature_version": over.get("feature_version", "fv1"),
        "calibration_version": "cv1",
        "pred_distribution_json": json.dumps(_dist()),
    }
    e.update(over)
    return e


def _label(**over):
    l = {
        "label_id": "lb-1", "symbol": "600000", "horizon": "T+1",
        "anchor_date": "2026-06-01", "target_date": "2026-06-02", "label_status": "mature",
        "calculation_version": "calc1", "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
        "path_min_return_from_entry": -0.03, "path_max_return_from_entry": 0.05,
        "target_return": 0.02, "reference_return_from_anchor_close": 0.02,
        "executable_return_from_next_open": 0.018, "vendor_evidence_id": "vv1",
        "snapshot_id": "ds1", "price_data_version": "pdv1", "provider": "eastmoney",
        "label_available_at": "2026-06-02T15:00:00+08:00", "label_availability_source": "vendor_published_at",
    }
    l.update(over)
    return l


def _mi(**over):
    m = {"model_name": "lightgbm", "model_version": "v1", "artifact_purpose": "production",
         "training_cutoff": "2026-05-30T15:00:00+08:00", "training_dataset_fingerprint": "fp1"}
    m.update(over)
    return m


def _install(monkeypatch, event, label, mode="STRICT_PIT"):
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: event if eid == event["prediction_event_id"] else None)
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: label if lid == label["label_id"] else None)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": mode, "issues": []})


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    pe._inited.clear() if hasattr(pe, "_inited") else None
    yield
    oosrepo.reset_for_tests()


# ==================== P0-01 event status ====================
def test_event_status_enum():
    assert event_status.is_producible_status("produced") is True
    assert event_status.is_producible_status("ok") is True
    assert event_status.is_failed_status("failed") is True
    assert event_status.is_producible_status("failed") is False
    assert event_status.is_producible_status(None) is False


def test_real_produced_event_not_rejected_by_status(tmpdb, monkeypatch):
    # 真实 create_prediction_event（生产同款 status="produced"）+ 真实 SQLite 读取
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1", feature_version="fv1", calibration_version="cv1",
        prediction_cutoff="2026-06-01T15:00:00+08:00", prediction_status="produced",
        pred_distribution=_dist())
    readback = pe.get_prediction_event(ev["prediction_event_id"])
    assert readback is not None and readback["prediction_status"] == "produced"
    # 只隔离状态维度：把 PIT 与标签外部条件都置为通过，验证"不因状态名称被误拒"
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: _label())
    v = validator.validate(readback["prediction_event_id"], "lb-1", model_info=_mi())
    reasons = " ".join(v["eligibility_reasons"])
    assert "prediction_status_invalid" not in reasons
    assert "prediction_failed" not in reasons


def test_failed_event_rejected(tmpdb, monkeypatch):
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1",
        prediction_cutoff="2026-06-01T15:00:00+08:00", prediction_status="failed",
        pred_distribution=_dist())
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: _label())
    v = validator.validate(ev["prediction_event_id"], "lb-1", model_info=_mi())
    assert v["eligibility_status"] != schemas.ELIGIBLE
    assert any("prediction_failed" in r for r in v["eligibility_reasons"])


# ==================== P0-04 strict timestamps ====================
def test_happy_path_eligible(monkeypatch):
    _install(monkeypatch, _event(), _label())
    v = validator.validate("pe-1", "lb-1", model_info=_mi())
    assert v["eligibility_status"] == schemas.ELIGIBLE, v["eligibility_reasons"]


def test_naive_label_time_blocked(monkeypatch):
    _install(monkeypatch, _event(), _label(label_available_at="2026-06-02T15:00:00"))  # 无时区
    v = validator.validate("pe-1", "lb-1", model_info=_mi())
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("label_available_at_unparseable_or_naive" in r for r in v["eligibility_reasons"])


def test_invalid_label_time_blocked(monkeypatch):
    _install(monkeypatch, _event(), _label(label_available_at="not-a-time"))
    v = validator.validate("pe-1", "lb-1", model_info=_mi())
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("label_available_at_unparseable_or_naive" in r for r in v["eligibility_reasons"])


def test_naive_prediction_cutoff_blocked(monkeypatch):
    _install(monkeypatch, _event(prediction_cutoff="2026-06-01T15:00:00"), _label())
    v = validator.validate("pe-1", "lb-1", model_info=_mi())
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("prediction_cutoff_unparseable_or_naive" in r for r in v["eligibility_reasons"])


def test_training_after_prediction_rejected(monkeypatch):
    _install(monkeypatch, _event(), _label())
    mi = _mi(training_cutoff="2026-06-03T15:00:00+08:00")  # 晚于预测截止 06-01
    v = validator.validate("pe-1", "lb-1", model_info=mi)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("training_cutoff_not_before_prediction" in r for r in v["eligibility_reasons"])


def test_training_equal_prediction_rejected(monkeypatch):
    _install(monkeypatch, _event(), _label())
    mi = _mi(training_cutoff="2026-06-01T15:00:00+08:00")  # == 预测截止
    v = validator.validate("pe-1", "lb-1", model_info=mi)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("training_cutoff_not_before_prediction" in r for r in v["eligibility_reasons"])


# ==================== P0-05 model-specific risk ====================
def test_from_oos_passes_model_identity_and_trace(monkeypatch):
    captured = {}

    def fake_aggregate(**kw):
        captured.update(kw)
        return {"status": "OK", "sample_count": 25, "sample_period": "2026-01-01~2026-06-01",
                "metrics": {"path_mae": 0.03, "path_mfe": 0.05, "calculation_version": "cvX"},
                "evaluation_ids": ["e1", "e2"], "model_versions": ["v2"], "feature_versions": ["fv3"]}

    import app.prediction.oos_evaluation.aggregation_service as aggmod
    monkeypatch.setattr(aggmod, "aggregate", fake_aggregate)
    out = decision_service._load_mae_mfe_provenance_from_oos(
        "600000", "T+1", model_name="lightgbm", model_version="v2",
        feature_version="fv3", calibration_version="cv1")
    # 精确按模型身份查询
    assert captured.get("model_name") == "lightgbm"
    assert captured.get("model_version") == "v2"
    assert captured.get("feature_version") == "fv3"
    assert captured.get("calibration_version") == "cv1"
    # 返回真值 + 追溯字段
    assert abs(out["expected_mae"] - 0.03) < 1e-9
    assert abs(out["expected_mfe"] - 0.05) < 1e-9
    assert out["oos_sample_count"] == 25
    assert out["oos_evaluation_ids"] == ["e1", "e2"]
    assert out["risk_evidence_fingerprint"]
    assert out["oos_status"] == "valid"


def test_from_oos_missing_mfe_returns_empty(monkeypatch):
    import app.prediction.oos_evaluation.aggregation_service as aggmod
    monkeypatch.setattr(aggmod, "aggregate", lambda **kw: {
        "status": "OK", "sample_count": 25, "sample_period": "2026-01-01~2026-06-01",
        "metrics": {"path_mae": 0.03, "path_mfe": None}})
    out = decision_service._load_mae_mfe_provenance_from_oos("600000", "T+1", model_name="lightgbm", model_version="v2")
    assert out == {}  # 绝不默认 MFE=0


def test_from_oos_insufficient_returns_empty(monkeypatch):
    import app.prediction.oos_evaluation.aggregation_service as aggmod
    monkeypatch.setattr(aggmod, "aggregate", lambda **kw: {"status": "INSUFFICIENT", "sample_count": 3, "metrics": {}})
    out = decision_service._load_mae_mfe_provenance_from_oos("600000", "T+1", model_name="lightgbm", model_version="v2")
    assert out == {}


def test_aggregate_does_not_mix_models(tmpdb, monkeypatch):
    # 两条 ELIGIBLE fixture，分属两个模型
    def mk(eid, lid, name):
        ev = _event(prediction_event_id=eid)
        lb = _label(label_id=lid)
        _install(monkeypatch, ev, lb)
        evaluation_service.evaluate(eid, lid, model_info=_mi(model_name=name), fixture_mode=True)
    mk("pe-lgb", "lb-lgb", "lightgbm")
    mk("pe-xgb", "lb-xgb", "xgboost")
    r_lgb = aggregation_service.aggregate(model_name="lightgbm", include_fixtures=True)
    r_xgb = aggregation_service.aggregate(model_name="xgboost", include_fixtures=True)
    assert r_lgb["sample_count"] == 1 and r_xgb["sample_count"] == 1
    # 不混合：按模型分别聚合各自 1 条
    assert r_lgb["model_versions"] == ["v1"]
