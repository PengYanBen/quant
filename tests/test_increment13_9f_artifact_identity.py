"""Increment 13.9f 验收测试：制品身份 fail-closed（P0-01 / P0-02 / P0-03 / P1-01）。

覆盖任务要求的 16 个回归场景。除验证 resolve_and_validate_event_artifact 的判定外，
还通过 _event_model_block 验证「实际决策结果 + OOS/校准调用行为」，而非只测辅助函数返回值。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import trading_rules, prediction_events as pe
from app.prediction.calibration import store as cal_store
from app.prediction.decision import estimate_service as es
from app.prediction.models import artifact_registry as ar
from app.prediction.oos_evaluation import repository as oosrepo

FV = "fv1"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()


def _art(aid="A1", mn="lightgbm", mv="v1", fv=FV, purpose="production", **over):
    rec = {"artifact_id": aid, "model_name": mn, "model_version": mv,
           "feature_version": fv, "artifact_purpose": purpose,
           "training_cutoff": "2026-01-01T15:00:00+08:00",
           "training_dataset_fingerprint": "fp1"}
    rec.update(over)
    ar.register_artifact(rec)


def _ev(aid="A1", mn="lightgbm", mv="v1", fv=FV):
    ev = {"model_name": mn, "model_version": mv, "feature_version": fv}
    if aid is not None:
        ev["model_artifact_id"] = aid
    return ev


def _dist_close():
    return json.dumps({"close": {"p10": 9.9, "p25": 10.2, "p50": 10.5, "p75": 10.8, "p90": 11.0}})


def _decision_event(aid="A1", fv=FV, time_fields="default", **over):
    """构造可进入决策中心的事件（含分布/时间/PIT）。time_fields='default' 用合法时间。"""
    ev = {"prediction_event_id": "e1", "prediction_status": "ok",
          "data_as_of": "2026-06-01", "prediction_cutoff": "2026-06-01T14:00:00+08:00",
          "pit_status": "forward_observed", "feature_version": fv,
          "pred_distribution_json": _dist_close()}
    if aid is not None:
        ev["model_artifact_id"] = aid
    if time_fields == "default":
        time_fields = {"feature_available_at": "2026-06-01T13:00:00+08:00",
                       "prediction_started_at": "2026-06-01T14:00:00+08:00",
                       "prediction_completed_at": "2026-06-01T14:30:00+08:00"}
    ev.update(time_fields or {})
    ev.update(over)
    return ev


def _run_block(ev_by_h, monkeypatch, *, evidence_mode="STRICT_PIT", oos=None, cal=None):
    """驱动真实决策路径 _event_model_block；spy 记录 OOS/校准实际调用的 artifact_id。"""
    rule = trading_rules.get_rule("600000", reference_price=10.0)
    cfg = es._cost_cfg()
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    monkeypatch.setattr(
        pe, "get_event_distribution",
        lambda e: json.loads(e["pred_distribution_json"]) if e.get("pred_distribution_json") else None)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": evidence_mode})

    calls = {"oos": [], "cal": []}

    def _oos_spy(symbol, horizon, model_name, model_version, feature_version=None,
                 calibration_version=None, artifact_id=None):
        calls["oos"].append(artifact_id)
        if oos is None:
            return {"status": "OK", "sample_count": 5, "mae": 0.02, "mfe": 0.05}
        return oos(artifact_id)

    def _cal_spy(*a, **kw):
        calls["cal"].append(kw.get("artifact_id"))
        return None if cal is None else cal(**kw)

    monkeypatch.setattr(es, "_model_oos", _oos_spy)
    monkeypatch.setattr(cal_store, "get_calibration_evidence", _cal_spy)
    b = es._event_model_block("lightgbm", "v1", ev_by_h, "600000", 10.0, 10.1, "main", False,
                              cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    return b, calls


# ============================================================
# P0-01 制品身份缺字段 / P0-02 用途严格白名单 → BLOCKED（1-6）
# ============================================================
def test_registry_model_name_missing_blocked(db):
    _art(model_name=None)
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_registry_model_version_missing_blocked(db):
    _art(model_version=None)
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_registry_feature_version_missing_blocked(db):
    _art(feature_version=None)
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_artifact_purpose_empty_blocked(db):
    _art(purpose="")
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_artifact_purpose_research_blocked(db):
    _art(purpose="research")
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_artifact_purpose_experimental_blocked(db):
    _art(purpose="experimental")
    assert ar.resolve_and_validate_event_artifact(_ev())["status"] == "BLOCKED"


def test_artifact_purpose_production_complete_ok(db):
    _art(purpose="production")
    res = ar.resolve_and_validate_event_artifact(_ev())
    assert res["status"] == "OK" and res["artifact_id"] == "A1"


# ============================================================
# P0-02 / P0-03：用途非 production → 决策阻断，且不调用 OOS/校准
# ============================================================
def test_non_production_purpose_decision_no_oos_no_cal(db, monkeypatch):
    _art(purpose="research")
    b, calls = _run_block({"T+1": [_decision_event(aid="A1")]}, monkeypatch)
    assert b["status"] != "OK"
    assert b["status"] in ("INSUFFICIENT", "BLOCKED")
    assert b["oos"]["status"] == "BLOCKED"
    assert calls["oos"] == []        # 未执行正式模型 OOS 风险计算
    assert calls["cal"] == []        # 未消费校准证据


# ============================================================
# P0-03：制品解析失败（AMBIGUOUS / NOT_FOUND / aid=None）→ 不继续计算、不调 OOS（8-10）
# ============================================================
def test_ambiguous_artifact_decision_not_ok_no_oos(db, monkeypatch):
    _art(aid="A1"); _art(aid="A2")   # 同身份多个 production 制品，事件无 artifact_id → AMBIGUOUS
    b, calls = _run_block({"T+1": [_decision_event(aid=None)]}, monkeypatch)
    assert b["status"] != "OK"
    assert calls["oos"] == [] and calls["cal"] == []


def test_not_found_artifact_no_oos_aggregation(db, monkeypatch):
    _art(aid="A1")                   # 事件声明未登记制品 → NOT_FOUND/REJECT
    b, calls = _run_block({"T+1": [_decision_event(aid="A_missing")]}, monkeypatch)
    assert b["status"] != "OK"
    assert calls["oos"] == []        # 不允许调用正式 OOS 聚合


def test_aid_none_no_cross_artifact_mae_mfe(db, monkeypatch):
    # 事件无 artifact_id 且无匹配 production 制品 → aid=None；不得跨 artifact 聚合 MAE/MFE
    b, calls = _run_block({"T+1": [_decision_event(aid=None)]}, monkeypatch)
    assert b["status"] != "OK"
    assert calls["oos"] == []


# ============================================================
# 事件 / OOS / 校准 必须绑定同一个 artifact_id（11-12）
# ============================================================
def test_oos_bound_to_same_artifact_id(db, monkeypatch):
    _art(aid="A1", fv=FV); _art(aid="A2", fv="fv2")

    def oos(artifact_id):
        if artifact_id == "A1":
            return {"status": "OK", "sample_count": 5, "mae": 0.021, "mfe": 0.05}
        return {"status": "OK", "sample_count": 5, "mae": 0.999, "mfe": 0.999}   # 其他制品的“毒值”

    b, calls = _run_block({"T+1": [_decision_event(aid="A1", fv=FV)]}, monkeypatch, oos=oos)
    assert set(calls["oos"]) == {"A1"}                       # 只用 A1 的 OOS
    assert b["horizons"]["T+1"]["risk"]["mae"] == 0.021      # 不是 A2 的 0.999


def test_calibration_bound_to_same_artifact_id(db, monkeypatch):
    _art(aid="A1", fv=FV); _art(aid="A2", fv="fv2")
    b, calls = _run_block({"T+1": [_decision_event(aid="A1", fv=FV)]}, monkeypatch, cal=lambda **kw: None)
    assert calls["cal"] and all(a == "A1" for a in calls["cal"])   # 校准查询只按同一 artifact_id


# ============================================================
# P1-01：时间字段缺失/不可解析/顺序错误 → 正式决策降级（不进严格可信 OK）（13-16）
# ============================================================
def _assert_time_degrade(db, monkeypatch, time_fields):
    _art(aid="A1", fv=FV)
    ev = _decision_event(aid="A1", fv=FV, time_fields=time_fields)
    b, _ = _run_block({"T+1": [ev]}, monkeypatch, evidence_mode="STRICT_PIT")
    assert b["status"] != "OK"                                # 不得进入严格可信
    h = b["horizons"].get("T+1") or {}
    assert h.get("pit_strict") in (False, None)


def test_time_control_valid_time_ok(db, monkeypatch):
    # 对照组：时间合法 + STRICT_PIT → 允许 OK，证明降级确由时间字段触发
    _art(aid="A1", fv=FV)
    b, _ = _run_block({"T+1": [_decision_event(aid="A1", fv=FV)]}, monkeypatch, evidence_mode="STRICT_PIT")
    assert b["status"] == "OK"


def test_missing_prediction_started_at_degrades(db, monkeypatch):
    _assert_time_degrade(db, monkeypatch, {"feature_available_at": "2026-06-01T13:00:00+08:00",
                                           "prediction_completed_at": "2026-06-01T14:30:00+08:00"})


def test_unparseable_prediction_completed_at_degrades(db, monkeypatch):
    _assert_time_degrade(db, monkeypatch, {"feature_available_at": "2026-06-01T13:00:00+08:00",
                                           "prediction_started_at": "2026-06-01T14:00:00+08:00",
                                           "prediction_completed_at": "not-a-timestamp"})


def test_missing_feature_available_at_degrades(db, monkeypatch):
    _assert_time_degrade(db, monkeypatch, {"prediction_started_at": "2026-06-01T14:00:00+08:00",
                                           "prediction_completed_at": "2026-06-01T14:30:00+08:00"})


def test_time_order_violation_degrades(db, monkeypatch):
    # feature_available_at 晚于 prediction_started_at（顺序错误）
    _assert_time_degrade(db, monkeypatch, {"feature_available_at": "2026-06-01T15:00:00+08:00",
                                           "prediction_started_at": "2026-06-01T14:00:00+08:00",
                                           "prediction_completed_at": "2026-06-01T14:30:00+08:00"})
