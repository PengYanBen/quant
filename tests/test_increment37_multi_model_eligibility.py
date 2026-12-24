"""增量37 回归测试：多模型 PRODUCTION_ELIGIBLE 必须绑定完整证据（P1）。

覆盖任务书 §四 反例：PIT 版本A / OOS 版本B 不得资格；PIT/OOS 周期不同不得资格；
OOS 与制品身份不一致不得资格；校准未通过不得资格；制品无法唯一解析→BLOCKED；
仅当所有证据身份完全一致且正式门禁通过时才 PRODUCTION_ELIGIBLE。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

import pytest

from app.prediction.production import status as st


class _FakeAR:
    def __init__(self, artifacts):
        # artifacts: dict {(model, mv, fv): artifact_id}
        self.artifacts = dict(artifacts)

    def resolve_artifact_identity(self, model_name, model_version=None, purpose="production",
                                  feature_version=None):
        if model_version is not None or feature_version is not None:
            key = (model_name, model_version, feature_version)
            if key in self.artifacts:
                return {"status": "OK", "artifact_id": self.artifacts[key], "candidates": []}
            return {"status": "NOT_FOUND", "artifact_id": None, "candidates": []}
        matches = [aid for (mn, mv, fv), aid in self.artifacts.items() if mn == model_name]
        if len(matches) == 0:
            return {"status": "NOT_FOUND", "artifact_id": None, "candidates": []}
        if len(matches) > 1:
            return {"status": "AMBIGUOUS_ARTIFACT", "artifact_id": None,
                    "candidates": [{"artifact_id": x} for x in matches]}
        return {"status": "OK", "artifact_id": matches[0], "candidates": []}


def _ev(sym="600000", h="T+1", m="lightgbm", mv="v1", fv="f1", cv="c1", aid="A1",
        pit="strict_pit_pass", eid="pe1"):
    return {"prediction_event_id": eid, "symbol": sym, "horizon": h, "model_name": m,
            "model_version": mv, "feature_version": fv, "calibration_version": cv,
            "model_artifact_id": aid, "pit_status": pit}


def _oos(sym="600000", h="T+1", m="lightgbm", mv="v1", fv="f1", cv="c1", aid="A1"):
    return {"symbol": sym, "horizon": h, "model_name": m, "model_version": mv,
            "feature_version": fv, "calibration_version": cv, "model_artifact_id": aid,
            "eligibility_status": "ELIGIBLE"}


# ---------- unit: _model_eligibility ----------
def test_pit_versionA_oos_versionB_not_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    ar = _FakeAR({("lightgbm", "v1", "f1"): "A1", ("lightgbm", "v2", "f1"): "A2"})
    res = st._model_eligibility("600000", "lightgbm", [_ev(mv="v1", aid="A1")],
                                [_oos(mv="v2", aid="A2")], ar)
    assert res["eligible"] is False
    assert any("no_matching_strict_pit_event" in r for r in res["reasons"])


def test_horizon_mismatch_not_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    ar = _FakeAR({("lightgbm", "v1", "f1"): "A1"})
    res = st._model_eligibility("600000", "lightgbm", [_ev(h="T+1")], [_oos(h="T+3")], ar)
    assert res["eligible"] is False
    assert any("no_matching_strict_pit_event" in r for r in res["reasons"])


def test_oos_artifact_mismatch_not_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    ar = _FakeAR({("lightgbm", "v1", "f1"): "A1"})
    res = st._model_eligibility("600000", "lightgbm", [_ev(aid="A1")], [_oos(aid="A9")], ar)
    assert res["eligible"] is False
    assert any("oos_artifact_mismatch" in r for r in res["reasons"])


def test_calibration_not_validated_not_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: False)
    ar = _FakeAR({("lightgbm", "v1", "f1"): "A1"})
    res = st._model_eligibility("600000", "lightgbm", [_ev()], [_oos()], ar)
    assert res["eligible"] is False
    assert any("calibration_not_validated" in r for r in res["reasons"])


def test_artifact_not_found_not_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    ar = _FakeAR({})
    res = st._model_eligibility("600000", "lightgbm", [_ev()], [_oos()], ar)
    assert res["eligible"] is False
    assert any("artifact_NOT_FOUND" in r for r in res["reasons"])


def test_all_identical_and_gates_pass_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    ar = _FakeAR({("lightgbm", "v1", "f1"): "A1"})
    res = st._model_eligibility("600000", "lightgbm", [_ev()], [_oos()], ar)
    assert res["eligible"] is True and res["verdict"] == "PRODUCTION_ELIGIBLE"
    assert res["bound"]["model_artifact_id"] == "A1" and res["bound"]["horizon"] == "T+1"


# ---------- integration via multi_model_status ----------
def _patch_stores(monkeypatch, events, oos_by_model, artifacts):
    import app.prediction.prediction_events as pe
    import app.prediction.oos_evaluation.repository as repo
    import app.prediction.phase1_store as ps
    import app.prediction.models.artifact_registry as armod
    monkeypatch.setattr(pe, "list_prediction_events", lambda symbol=None, limit=100: list(events))
    monkeypatch.setattr(ps, "list_multitarget_labels", lambda symbol=None: [])

    def _list(**kw):
        return list(oos_by_model.get(kw.get("model_name"), []))
    monkeypatch.setattr(repo, "list_evaluations", _list)
    fake = _FakeAR(artifacts)
    monkeypatch.setattr(armod, "resolve_artifact_identity", fake.resolve_artifact_identity)


def test_integration_full_match_production_eligible(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    _patch_stores(monkeypatch, events=[_ev()],
                  oos_by_model={"lightgbm": [_oos()]},
                  artifacts={("lightgbm", "v1", "f1"): "A1"})
    res = st.multi_model_status(symbol="600000")
    assert res["models"]["lightgbm"]["verdict"] == "PRODUCTION_ELIGIBLE"
    assert res["models"]["lightgbm"]["eligible_binding"]["model_artifact_id"] == "A1"


def test_integration_ambiguous_artifact_blocked(monkeypatch):
    monkeypatch.setattr(st, "_calibration_validated", lambda *a, **k: True)
    _patch_stores(monkeypatch, events=[_ev(mv="v1", aid="A1")],
                  oos_by_model={"lightgbm": [_oos(mv="v1", aid="A1")]},
                  artifacts={("lightgbm", "v1", "f1"): "A1", ("lightgbm", "v2", "f1"): "A2"})
    res = st.multi_model_status(symbol="600000")
    assert res["models"]["lightgbm"]["verdict"] == "BLOCKED"
    assert res["models"]["lightgbm"]["verdict_reason"] == "artifact_ambiguous"
