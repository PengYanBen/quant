"""增量13.9b · P1-02 不可变/可重试 OOS 记录 + P1-01 批量评估服务 测试（隔离临时 SQLite）。"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import (
    repository as oosrepo, schemas, evaluation_service, validator, batch_evaluation_service,
)


# ---------------- builders ----------------
def _dist(base=100.0):
    return {t: {"p10": base * 0.97, "p25": base * 0.99, "p50": base, "p75": base * 1.01, "p90": base * 1.03}
            for t in ("high", "low", "close")}


def _event(**over):
    e = {
        "prediction_event_id": over.get("prediction_event_id", "pe-1"),
        "symbol": over.get("symbol", "600000"), "horizon": over.get("horizon", "T+1"),
        "prediction_status": "produced",
        "prediction_cutoff": "2026-06-01T15:00:00+08:00",
        "prediction_started_at": "2026-06-01T15:01:00+08:00",
        "prediction_completed_at": "2026-06-01T15:02:00+08:00",
        "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
        "model_name": "lightgbm", "model_version": "v1",
        "feature_version": "fv1", "calibration_version": "cv1",
        "data_as_of": "2026-06-01",
        "pred_distribution_json": json.dumps(_dist()),
    }
    e.update(over)
    return e


def _label(**over):
    l = {
        "label_id": over.get("label_id", "lb-1"), "symbol": "600000", "horizon": "T+1",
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


def _install_single(monkeypatch, event, label, mode="STRICT_PIT"):
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: event if eid == event["prediction_event_id"] else None)
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: label if lid == label["label_id"] else None)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": mode, "issues": []})


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    yield
    oosrepo.reset_for_tests()


# ==================== P1-02 immutable / retry ====================
def test_same_evidence_idempotent(tmpdb, monkeypatch):
    _install_single(monkeypatch, _event(), _label())
    r1 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    r2 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    assert r1["eligibility_status"] == schemas.ELIGIBLE
    assert r1["evaluation_id"] == r2["evaluation_id"]
    assert oosrepo.count(include_fixtures=True) == 1  # 同证据幂等


def test_evidence_change_creates_new_record(tmpdb, monkeypatch):
    ev, lb = _event(), _label()
    _install_single(monkeypatch, ev, lb)
    r1 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    # 证据变化：预测分布改变 → fingerprint 变 → 新记录，旧记录保留
    ev["pred_distribution_json"] = json.dumps(_dist(base=120.0))
    r2 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    assert r1["evaluation_id"] != r2["evaluation_id"]
    assert oosrepo.count(include_fixtures=True) == 2
    # 旧记录仍可查且未被覆盖
    assert oosrepo.get_evaluation(r1["evaluation_id"]) is not None


def test_blocked_then_fixed_produces_new_eligible(tmpdb, monkeypatch):
    ev, lb = _event(), _label()
    ev["pred_distribution_json"] = "{}"  # 分布缺失 → BLOCKED
    _install_single(monkeypatch, ev, lb)
    r1 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    assert r1["eligibility_status"] == schemas.BLOCKED
    assert "pred_distribution_missing" in (r1["eligibility_reasons_json"] or "")
    # 修复证据 → 重新评估产生新记录（不可变，不覆盖旧 BLOCKED）
    ev["pred_distribution_json"] = json.dumps(_dist())
    r2 = evaluation_service.evaluate("pe-1", "lb-1", model_info=_mi(), fixture_mode=True)
    assert r2["eligibility_status"] == schemas.ELIGIBLE
    assert r1["evaluation_id"] != r2["evaluation_id"]
    assert oosrepo.count(include_fixtures=True) == 2
    old = oosrepo.get_evaluation(r1["evaluation_id"])
    assert old["eligibility_status"] == schemas.BLOCKED  # 旧 BLOCKED 历史保留


# ==================== P1-01 batch evaluation service ====================
def _install_batch(monkeypatch, events, labels, mode="STRICT_PIT"):
    emap = {e["prediction_event_id"]: e for e in events}
    lmap = {l["label_id"]: l for l in labels}
    monkeypatch.setattr(pe, "list_prediction_events", lambda **kw: list(events))
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda **kw: list(labels))
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: emap.get(eid))
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: lmap.get(lid))
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": mode, "issues": []})


def test_batch_pairs_eligible_idempotent(tmpdb, monkeypatch):
    ev = _event(prediction_event_id="pe-1", data_as_of="2026-06-01")
    lb = _label(label_id="lb-1", anchor_date="2026-06-01")
    _install_batch(monkeypatch, [ev], [lb])
    run = batch_evaluation_service.run_batch_evaluation_isolated_for_tests(
        model_info_resolver=lambda e, l: _mi())
    assert run["discovered"] == 1 and run["processed"] == 1 and run["eligible"] == 1
    assert oosrepo.get_batch_run(run["batch_id"]) is not None
    n1 = oosrepo.count(include_fixtures=True)
    # 重复调度幂等：同证据不产生新记录
    run2 = batch_evaluation_service.run_batch_evaluation_isolated_for_tests(
        model_info_resolver=lambda e, l: _mi())
    assert oosrepo.count(include_fixtures=True) == n1


def test_batch_default_no_artifact_blocked(tmpdb, monkeypatch):
    ev = _event(prediction_event_id="pe-2", data_as_of="2026-06-01")
    lb = _label(label_id="lb-2", anchor_date="2026-06-01")
    _install_batch(monkeypatch, [ev], [lb])
    run = batch_evaluation_service.run_batch_evaluation_isolated_for_tests()  # 无 resolver → 无产物溯源
    assert run["discovered"] == 1 and run["processed"] == 1
    assert run["blocked"] >= 1  # artifact_purpose 缺失等 → BLOCKED（诚实）


def test_batch_no_pair_when_date_mismatch(tmpdb, monkeypatch):
    ev = _event(prediction_event_id="pe-3", data_as_of="2026-06-09")
    lb = _label(label_id="lb-3", anchor_date="2026-06-01")  # 日期不匹配
    _install_batch(monkeypatch, [ev], [lb])
    run = batch_evaluation_service.run_batch_evaluation_isolated_for_tests()
    assert run["discovered"] == 0 and run["processed"] == 0
