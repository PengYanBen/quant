"""增量15.5 · P0-01 同一 Prediction Event 多条 ELIGIBLE 评估必须唯一(BLOCKED) —— 真实 SQLite 集成测试。

核心缺陷修复：_resolve_server_event 曾对同一 prediction_event_id 的多条不同 evidence_fingerprint 的 ELIGIBLE
Evaluation 仅记录 evaluation_conflicts 但返回 ok=True，使冲突证据仍可进入正式回测。修复后：无法选出唯一版本
（evaluation_id / label_id / evidence_fingerprint 任一不同）→ 一律 BLOCKED；仅"是 ELIGIBLE"不得直接使用；
None==None 不作为有效身份匹配。
"""
from __future__ import annotations

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import repository as oosrepo, schemas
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
    yield


def _add_eval(eid, evaluation_id, **over):
    rec = {**schemas.empty_record(),
           "evaluation_id": evaluation_id, "prediction_event_id": eid, "label_id": "lb-1",
           "symbol": "600000", "horizon": "T+3", "model_name": "lightgbm", "model_version": "v1",
           "feature_version": "fv1", "calibration_version": "cv1", "model_artifact_id": "art1",
           "eligibility_status": schemas.ELIGIBLE, "is_test_fixture": 0,
           "evaluator_version": "v", "calculation_version": "c",
           "evidence_fingerprint": "fp-e2", "created_at": 2.0}
    rec.update(over or {})
    oosrepo.save_evaluation(rec)


def test_single_eval_resolves(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out.get("used_evidence") and len(out["used_evidence"]) == 1


def test_two_evals_different_fingerprint_blocked(env):
    eid = _build_chain()  # 第一条 evidence_fingerprint=fp-e1
    _add_eval(eid, "oos2-" + eid, evidence_fingerprint="fp-e2")  # 第二条不同指纹
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "ambiguous_multiple_eligible_evaluations" in str(out.get("excluded_reasons"))


def test_two_evals_different_label_blocked(env):
    eid = _build_chain()
    _add_eval(eid, "oos3-" + eid, label_id="lb-OTHER")
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "ambiguous_multiple_eligible_evaluations" in str(out.get("excluded_reasons"))


def test_duplicate_identical_eval_not_ambiguous(env):
    # 完全相同幂等键的重复写入不算歧义，仍可解析出唯一版本
    eid = _build_chain()
    _add_eval(eid, "oos-" + eid, evidence_fingerprint="fp-e1")  # 与首条 evaluation_id+fingerprint 相同
    out = bt.run_decision_backtest([eid])
    assert out.get("used_evidence") and len(out["used_evidence"]) == 1
