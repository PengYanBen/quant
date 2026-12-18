"""增量14.0c · 真实标签证据链闭环 + 正式 OOS 门禁残余问题修复 —— 测试。

覆盖任务书第四节（20 项）+ 第五节端到端。全部使用隔离临时 SQLite（不污染真实 prediction.db）。

原则：正式路径（fixture_mode=False）必须服务端**从数据库重读**真实证据；缺证据/未验证/哈希不符/
时间序错误一律 BLOCKED 或 REJECTED；绝不使用合成/伪造证据或名义时间冒充真实 OOS。
"""
from __future__ import annotations

import inspect
import json
import sqlite3

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import model_artifact_registry as mar
from app.prediction.oos_evaluation import (
    repository as oosrepo, schemas, evaluation_service, validator, aggregation_service,
    batch_evaluation_service,
)


def _dist(base=100.0):
    return {t: {"p10": base * 0.97, "p25": base * 0.99, "p50": base, "p75": base * 1.01, "p90": base * 1.03}
            for t in ("high", "low", "close")}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    mar.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    try:
        ps._inited[0] = False
    except Exception:
        pass
    ps.init_phase1_tables()
    mar.init_artifact_tables()
    oosrepo.init_oos_tables()
    # P0-05：为标签提供真实不可变 OHLC 快照 "ds1"(content_hash=pdv1)，使正式路径标签快照强制校验可满足
    ps.save_data_snapshot_metadata("600000", "eastmoney", "qfq", "2026-01-01", "fp-ds1",
        content_hash="pdv1", snapshot_id="ds1",
        source_version="sv1", adjust_method="qfq", adjust_factor_version="qfq_v1")
    # 正式路径的 PIT 证据模式用桩（个别用例覆盖为 NONE/LIVE）
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    yield


# ---------------------- builders (real DB records) ----------------------
def _save_fs(**over):
    d = {"snapshot_id": "fs1", "symbol": "600000", "anchor_date": "2026-06-01", "feature_version": "fv1",
         "feature_schema_version": "v2", "source_data_version": "sdv1", "source_data_snapshot_id": "ds1",
         "available_at": "2026-06-01T14:00:00+08:00", "feature_values": {}, "feature_quality": {}}
    d.update(over)
    return ps.save_feature_snapshot(d)


def _save_evidence(**over):
    d = {"evidence_id": "vv1", "provider": "eastmoney", "dataset": "ohlcv", "symbol": "600000",
         "data_vintage_id": "vint1", "vendor_published_at": "2026-06-02T15:00:00+08:00",
         "content_hash": "pdv1", "source": "vendor_api", "adjust_method": "qfq",
         "adjust_factor_version": "qfq_v1", "schema_version": "v1",
         "verification_status": "verified", "verified_at": "2026-06-02T15:00:00+08:00"}
    d.update(over)
    return ps.save_vendor_vintage_evidence(d)


def _reg_artifact(**over):
    kw = dict(model_name="lightgbm", model_version="v1", model_family="ML", model_type="ML",
              provenance_policy="require_training", artifact_purpose="production",
              parameters_hash="ph1", training_cutoff="2026-05-30T15:00:00+08:00",
              training_dataset_fingerprint="fp1", training_data_available_at="2026-05-30T14:00:00+08:00",
              feature_version="fv1", feature_schema_version="v2", status="active")
    kw.update(over)
    return mar.register_artifact(**kw)


def _mk_event(aid, **over):
    kw = dict(symbol="600000", horizon="T+1",
              prediction_started_at="2026-06-01T15:01:00+08:00",
              prediction_completed_at="2026-06-01T15:02:00+08:00",
              feature_available_at="2026-06-01T15:00:00+08:00",
              input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
              model_name="lightgbm", model_version="v1", feature_version="fv1",
              calibration_version="cv1", prediction_cutoff="2026-06-01T15:00:00+08:00",
              prediction_status="produced", pred_distribution=_dist(), model_artifact_id=aid)
    kw.update(over)
    return pe.create_prediction_event(**kw)


def _label(**over):
    d = {"label_id": "lb-1", "symbol": "600000", "horizon": "T+1", "anchor_date": "2026-06-01",
         "target_date": "2026-06-02", "label_status": "mature", "calculation_version": "calc1",
         "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
         "path_min_return_from_entry": -0.03, "path_max_return_from_entry": 0.05,
         "target_return": 0.02, "reference_return_from_anchor_close": 0.02,
         "executable_return_from_next_open": 0.018,
         "provider": "eastmoney", "dataset": "ohlcv", "data_vintage_id": "vint1",
         "vendor_evidence_id": "vv1", "snapshot_id": "ds1", "price_data_version": "pdv1", "content_hash": "pdv1",
         "vendor_published_at": "2026-06-02T15:00:00+08:00",
         "label_observed_at": "2026-06-02T15:05:00+08:00",
         "label_available_at": "2026-06-02T15:00:00+08:00",
         "label_availability_source": "vendor_published_at"}
    d.update(over)
    return d


def _save_label(**over):
    ps.save_multitarget_labels([_label(**over)])


def _happy():
    """构建完整合法的证据闭环，返回 (event_id, label_id, artifact_id)。"""
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence()
    _save_label()
    ev = _mk_event(aid)
    return ev["prediction_event_id"], "lb-1", aid


def _eval(eid, lid, model_info=None):
    return evaluation_service.evaluate(eid, lid, model_info=model_info, fixture_mode=False)


# ===================== P0-01 Vendor/证据数据库重读 =====================
def test_20_vendor_full_loop_eligible(env):
    eid, lid, aid = _happy()
    rec = _eval(eid, lid)
    assert rec["eligibility_status"] == schemas.ELIGIBLE, rec["eligibility_reasons_json"]
    assert rec["evaluation_status"] == schemas.EVAL_EVALUATED
    assert rec["evidence_fingerprint"]
    assert rec["model_artifact_id"] == aid


def test_01_vendor_evidence_missing_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_label()  # 不写 vendor 证据
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "vendor_evidence_db_missing" in rec["eligibility_reasons_json"]


def test_02_vendor_evidence_not_verified_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence(verification_status="pending", verified_at=None)
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "vendor_evidence_not_verified" in rec["eligibility_reasons_json"]


def test_03_vendor_symbol_mismatch_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence(symbol="000001")  # 与标签/事件 symbol 不一致 → 按 600000 查不到
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED


def test_04_vendor_provider_mismatch_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence(provider="sina")  # 与标签 provider=eastmoney 不一致
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED


def test_05_vendor_content_hash_mismatch_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence(content_hash="DIFFERENT_HASH")  # 与 label.price_data_version=pdv1 不符
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "content_hash" in rec["eligibility_reasons_json"]


def test_06_vendor_published_after_label_available(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence(vendor_published_at="2026-06-05T15:00:00+08:00")  # 晚于 label_available_at
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] in (schemas.BLOCKED, schemas.REJECTED)
    assert "vendor_published_after_label_available" in rec["eligibility_reasons_json"]


# ===================== P0-01/P0-03 Local Capture =====================
def test_07_local_capture_db_missing_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_label(vendor_evidence_id=None, data_vintage_id=None,
                local_capture_evidence_id="lce-none", label_availability_source="local_capture_observed")
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED


def test_08_local_capture_reverify_failed_blocked(env, monkeypatch):
    label = _label(vendor_evidence_id=None, data_vintage_id=None,
                   local_capture_evidence_id="lce1", label_availability_source="local_capture_observed")
    event = {"symbol": "600000", "input_data_snapshot_id": "ds1"}
    monkeypatch.setattr(ps, "get_local_capture_evidence",
                        lambda evidence_id=None, symbol=None, data_snapshot_id=None:
                        {"evidence_id": "lce1", "symbol": "600000", "content_hash": "X",
                         "verification_status": "verified", "captured_at": "2026-06-02T15:00:00+08:00"})
    monkeypatch.setattr(ps, "verify_local_capture_evidence",
                        lambda eid: {"ok": False, "reasons": ["content_hash_mismatch"]})
    blk, rej = validator._verify_label_evidence_formal(label, event, None, False)
    assert any("local_capture_reverify_failed" in b for b in blk)


def test_09_local_capture_not_strict_pit_blocked(env):
    # 即便 PIT 桩为 STRICT，本地采集也不得进入正式 OOS
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_label(vendor_evidence_id=None, data_vintage_id=None,
                local_capture_evidence_id="lce-none", label_availability_source="local_capture_observed")
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED


# ===================== P0-03 时间关系 =====================
def test_10_label_available_missing_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence()
    _save_label(label_available_at=None)
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "label_available_at_missing" in rec["eligibility_reasons_json"]


def test_11_label_observed_missing_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_evidence()
    _save_label(label_observed_at=None)
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "label_observed_at_missing" in rec["eligibility_reasons_json"]


def test_12_historical_label_without_evidence_blocked(env):
    _save_fs()
    aid = _reg_artifact()["model_artifact_id"]
    _save_label(vendor_evidence_id=None, data_vintage_id=None, local_capture_evidence_id=None)
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "label_actual_evidence_missing" in rec["eligibility_reasons_json"]


# ===================== P0-04 Feature Snapshot Schema NULL =====================
def test_13_feature_snapshot_schema_null_blocked(env, monkeypatch):
    event = {"feature_snapshot_id": "fs1", "symbol": "600000",
             "input_data_snapshot_id": "ds1", "feature_version": "fv1"}
    fs = {"snapshot_id": "fs1", "symbol": "600000", "source_data_snapshot_id": "ds1",
          "feature_version": "fv1", "feature_schema_version": None}
    monkeypatch.setattr(ps, "get_feature_snapshot", lambda sid: fs if sid == "fs1" else None)
    issues = validator._verify_feature_snapshot(event, {"feature_version": "fv1", "feature_schema_version": "v2"})
    assert "feature_snapshot_feature_schema_version_null" in issues


# ===================== P0-05 ML training_data_available_at 必填 =====================
def test_14_ml_training_data_available_missing_blocked(env):
    _save_fs()
    aid = _reg_artifact(training_data_available_at=None)["model_artifact_id"]
    _save_evidence()
    _save_label()
    ev = _mk_event(aid)
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "model_training_data_available_at_missing" in rec["eligibility_reasons_json"]


# ===================== P0-06 fixture 隔离 =====================
def test_15_production_batch_has_no_fixture_param(env):
    sig = inspect.signature(batch_evaluation_service.run_batch_evaluation)
    assert "fixture_mode" not in sig.parameters
    assert hasattr(batch_evaluation_service, "run_batch_evaluation_isolated_for_tests")


def test_16_production_batch_rejects_fixture_kwarg(env):
    with pytest.raises(TypeError):
        batch_evaluation_service.run_batch_evaluation(fixture_mode=True)


# ===================== P1-01 Registry legacy NULL hash =====================
def test_17_registry_legacy_null_hash(env):
    conn = sqlite3.connect(pconfig.PREDICTION_DB_PATH)
    conn.execute("INSERT INTO model_artifacts(model_artifact_id,model_name,model_version,model_type,"
                 "artifact_purpose,artifact_content_hash,status) VALUES(?,?,?,?,?,?,?)",
                 ("art-legacy1", "lightgbm", "v9", "ML", "production", None, "active"))
    conn.execute("INSERT INTO model_artifacts(model_artifact_id,model_name,model_version,model_type,"
                 "artifact_purpose,artifact_content_hash,status) VALUES(?,?,?,?,?,?,?)",
                 ("art-legacy2", "lightgbm", "v8", None, "production", None, "active"))
    conn.commit()
    conn.close()
    st1, _ = mar.resolve_artifact_hash_status(mar.get_artifact("art-legacy1"))
    st2, _ = mar.resolve_artifact_hash_status(mar.get_artifact("art-legacy2"))
    assert st1 == "rebuilt"            # 关键字段齐全 → 可重建
    assert st2 == "legacy_unverified"  # 缺 model_type → 不可重建，不得静默放行
    # 正式 OOS：legacy_unverified 必须被阻断
    _save_fs()
    _save_evidence()
    _save_label()
    ev = _mk_event("art-legacy2", model_version="v8")
    rec = _eval(ev["prediction_event_id"], "lb-1")
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "artifact_content_hash_legacy_unverified" in rec["eligibility_reasons_json"]


# ===================== P1-03 Fingerprint 随证据变化 =====================
def test_18_fingerprint_changes_with_evidence(env):
    ev = {"pred_distribution_json": json.dumps(_dist()), "model_name": "lightgbm", "model_version": "v1"}
    mi = {"model_artifact_id": "art-x", "artifact_content_hash": "h", "parameters_hash": "p", "model_type": "ML"}
    fp1 = evaluation_service._evidence_fingerprint("e", ev, _label(content_hash="pdv1"), mi, "calc")
    fp2 = evaluation_service._evidence_fingerprint("e", ev, _label(content_hash="pdv2"), mi, "calc")
    assert fp1 != fp2


# ===================== P1-04 high/low/close 独立覆盖 =====================
def test_19_independent_coverage(env):
    dist = {t: {"p10": 98.0, "p25": 99.0, "p50": 100.0, "p75": 101.0, "p90": 102.0}
            for t in ("high", "low", "close")}
    label = {"target_high": 100.0, "target_low": 90.0, "target_close": 100.0}
    m = evaluation_service._metrics_from_distribution(dist, label)
    assert m["high_coverage_80"] == 1.0
    assert m["low_coverage_80"] == 0.0     # 90 落在 [98,102] 之外
    assert m["close_coverage_80"] == 1.0
    assert abs(m["high_interval_width_80"] - 4.0) < 1e-9
    assert abs(m["coverage_80"] - round((1.0 + 0.0 + 1.0) / 3, 4)) < 1e-9  # 兼容旧字段=均值(4位舍入)


# ===================== 端到端补充证明 =====================
def test_e2e_empty_oos_blocks_decision(env):
    ov = aggregation_service.overview()
    assert ov["OOS_STATUS"] == "BLOCKED"
    assert ov["ELIGIBLE_SAMPLE_COUNT"] == 0


def test_e2e_forged_model_info_cannot_pass(env):
    _save_fs()
    _save_evidence()
    _save_label()  # 故意不登记产物
    ev = _mk_event(aid=None)
    forged = {"model_name": "lightgbm", "model_version": "v1", "artifact_purpose": "production",
              "training_cutoff": "2026-05-30T15:00:00+08:00", "training_dataset_fingerprint": "fp1",
              "training_data_available_at": "2026-05-30T14:00:00+08:00", "parameters_hash": "ph1",
              "feature_version": "fv1", "model_type": "ML",
              "is_statistical_baseline": False, "is_ensemble": False}
    rec = _eval(ev["prediction_event_id"], "lb-1", model_info=forged)
    assert rec["eligibility_status"] == schemas.BLOCKED
    assert "model_artifact_id_missing" in rec["eligibility_reasons_json"]
