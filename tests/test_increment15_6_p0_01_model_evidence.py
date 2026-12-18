"""增量15.6 · P0-01 模型证据解析必须 fail-closed —— 真实 SQLite 集成测试（生产入口 run_decision_backtest）。

要求：_recompute_source_evidence_fp 在模型证据解析异常 / _b / _r / Feature Snapshot / Training Manifest /
Ensemble 组件 / Artifact 内容哈希 任一失败时，一律 BLOCKED，绝不使用空字典继续重算。
全部覆盖负向 + 正向，均从正式生产入口 run_decision_backtest() 触发。
"""
from __future__ import annotations

import sqlite3

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import model_artifact_registry as mar
from app.prediction.oos_evaluation import repository as oosrepo
from app.prediction.oos_evaluation import validator
from app.prediction.decision import decision_backtest as bt
from test_increment15_4_p0_01_server_event import _build_chain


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
    mar.reset_for_tests()
    mar.init_artifact_tables()
    yield


def _recompute_mismatch(out):
    return "source_evidence_fingerprint_recompute_mismatch" in str(out.get("excluded_reasons"))


# ---- 正向 ----
def test_happy_model_evidence_consistent(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out.get("used_evidence") and len(out["used_evidence"]) == 1, out.get("excluded_reasons")


# ---- 负向：模型证据各类失败 → BLOCKED ----
def test_model_artifact_missing_blocked(env):
    eid = _build_chain(register_artifact=False)
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "model_evidence" in str(out.get("excluded_reasons"))


def test_artifact_status_invalid_blocked(env):
    eid = _build_chain(artifact_over={"status": "draft"})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_artifact_content_hash_tampered_blocked(env):
    eid = _build_chain()
    conn = sqlite3.connect(pconfig.PREDICTION_DB_PATH)
    try:
        conn.execute("UPDATE model_artifacts SET artifact_content_hash=? WHERE model_artifact_id=?",
                     ("TAMPERED_HASH", "art1"))
        conn.commit()
    finally:
        conn.close()
    out = bt.run_decision_backtest([eid])
    assert _recompute_mismatch(out)


def test_feature_snapshot_missing_blocked(env):
    eid = _build_chain(feature_snapshot=False)
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_feature_version_mismatch_blocked(env):
    eid = _build_chain(fs_over={"feature_version": "fvX"})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_training_manifest_missing_blocked(env):
    eid = _build_chain(artifact_over={"training_dataset_fingerprint": None})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_ensemble_components_missing_blocked(env):
    eid = _build_chain(artifact_over={"model_type": "ENSEMBLE", "component_artifact_ids_json": []})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_resolve_model_evidence_exception_blocked(env, monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("resolve boom")
    monkeypatch.setattr(validator, "_resolve_model_evidence", _boom)
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_resolve_model_evidence_block_result_blocked(env, monkeypatch):
    monkeypatch.setattr(validator, "_resolve_model_evidence",
                        lambda *a, **k: ({}, ["forced_block"], []))
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_resolve_model_evidence_reject_result_blocked(env, monkeypatch):
    monkeypatch.setattr(validator, "_resolve_model_evidence",
                        lambda *a, **k: ({}, [], ["forced_reject"]))
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
