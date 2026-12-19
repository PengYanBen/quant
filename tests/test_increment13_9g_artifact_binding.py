"""Increment 13.9g 验收测试：决策候选事件逐条制品绑定 + 校准样本隔离。

覆盖要求的 14 个场景，验证真实决策链（_event_model_block）与校准链（build_calibration），
并用 spy / 毒值确认错误 artifact_id 的 OOS、校准记录没有被调用或消费。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction import trading_rules, prediction_events as pe
from app.prediction.calibration import store as cal_store
from app.prediction.decision import estimate_service as es
from app.prediction.models import artifact_registry as ar
from app.prediction.oos_evaluation import repository as oosrepo, schemas, pipeline

FV = "fv1"
FV2 = "fv2"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()


def _art(aid="A1", mn="lightgbm", mv="v1", fv=FV, purpose="production", **over):
    rec = {"artifact_id": aid, "model_name": mn, "model_version": mv, "feature_version": fv,
           "artifact_purpose": purpose, "training_cutoff": "2026-01-01T15:00:00+08:00",
           "training_dataset_fingerprint": "fp1"}
    rec.update(over)
    ar.register_artifact(rec)


def _dist(p50=10.5):
    return {"close": {"p10": round(p50 - 0.6, 3), "p25": round(p50 - 0.3, 3), "p50": p50,
                      "p75": round(p50 + 0.3, 3), "p90": round(p50 + 0.5, 3)}}


def _ev(aid="A1", mn="lightgbm", mv="v1", fv=FV, p50=10.5, data_as_of="2026-06-01", include_id=True, **over):
    ev = {"prediction_event_id": "e-%s-%s" % (aid, p50), "prediction_status": "ok",
          "data_as_of": data_as_of, "prediction_cutoff": "2026-06-01T14:00:00+08:00",
          "pit_status": "forward_observed", "model_name": mn, "model_version": mv, "feature_version": fv,
          "pred_distribution_json": json.dumps(_dist(p50)),
          "feature_available_at": "2026-06-01T13:00:00+08:00",
          "prediction_started_at": "2026-06-01T14:00:00+08:00",
          "prediction_completed_at": "2026-06-01T14:30:00+08:00"}
    if include_id and aid is not None:
        ev["model_artifact_id"] = aid
    ev.update(over)
    return ev


def _run(events_by_h, monkeypatch, *, evidence_mode="STRICT_PIT", oos=None, cal=None):
    rule = trading_rules.get_rule("600000", reference_price=10.0)
    cfg = es._cost_cfg()
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    monkeypatch.setattr(pe, "get_event_distribution",
                        lambda e: json.loads(e["pred_distribution_json"]) if e.get("pred_distribution_json") else None)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": evidence_mode})
    calls = {"oos": [], "cal": []}

    def _oos(symbol, horizon, model_name, model_version, feature_version=None,
             calibration_version=None, artifact_id=None):
        calls["oos"].append(artifact_id)
        return {"status": "OK", "sample_count": 5, "mae": 0.02, "mfe": 0.05} if oos is None else oos(artifact_id)

    def _cal(*a, **kw):
        calls["cal"].append(kw.get("artifact_id"))
        return None if cal is None else cal(**kw)

    monkeypatch.setattr(es, "_model_oos", _oos)
    monkeypatch.setattr(cal_store, "get_calibration_evidence", _cal)
    b = es._event_model_block("lightgbm", "v1", events_by_h, "600000", 10.0, 10.1, "main", False,
                              cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    return b, calls


# ============================================================
# 场景 1/2/3：A1、A2 同身份并存；首个事件绑定 A1、后续较新无 ID 事件
#            必须独立解析为 AMBIGUOUS，不能继承 A1（用毒值证明未被采用）
# ============================================================
def test_noid_single_event_ambiguous_not_ok_no_oos(db, monkeypatch):
    """A1、A2 同身份并存，唯一候选又是无 ID 事件 → 独立解析 AMBIGUOUS，不能靠 A1 通过。"""
    _art(aid="A1", fv=FV); _art(aid="A2", fv=FV)   # 第 1 条：两个相同模型身份的 production 制品
    b, calls = _run({"T+1": [_ev(aid=None, p50=20.0)]}, monkeypatch)
    assert b["status"] != "OK"
    assert calls["oos"] == [] and calls["cal"] == []


def test_later_noid_cannot_inherit_first_a1(db, monkeypatch):
    """同组首个事件绑定 A1，后续较新事件无 ID → AMBIGUOUS 被丢弃，决策用 A1 的分布(p50≈10.5)非毒值20。"""
    _art(aid="A1", fv=FV); _art(aid="A2", fv=FV)
    ev_a1 = _ev(aid="A1", p50=10.5, data_as_of="2026-06-01")
    ev_noid_newer = _ev(aid=None, p50=20.0, data_as_of="2026-06-10")   # 更晚、毒值，无 ID
    b, calls = _run({"T+1": [ev_a1, ev_noid_newer]}, monkeypatch)
    assert b["status"] == "OK"                                   # A1 事件有效
    assert set(calls["oos"]) == {"A1"}                          # 仅使用 A1 的 OOS
    assert abs(b["horizons"]["T+1"]["quantiles"]["close"]["p50"] - 10.5) < 1e-6   # 用 A1 分布，不是 20


# ============================================================
# 场景 4：后续事件绑定 A2 → 使用 A2 自己的 OOS/校准，绝不使用 A1 的
# ============================================================
def test_event_bound_a2_uses_a2_oos_not_a1(db, monkeypatch):
    _art(aid="A1", fv=FV); _art(aid="A2", fv=FV2)

    def oos(aid):
        return {"status": "OK", "sample_count": 5, "mae": (0.5 if aid == "A2" else 0.02), "mfe": 0.05}

    b, calls = _run({"T+1": [_ev(aid="A2", fv=FV2, p50=10.5)]}, monkeypatch, oos=oos)
    assert set(calls["oos"]) == {"A2"}                          # 只用 A2 的 OOS，不用 A1
    assert set(calls["cal"]) <= {"A2"}
    assert abs(b["horizons"]["T+1"]["risk"]["mae"] - 0.5) < 1e-9   # A2 的 OOS(0.5) 而非 A1 的 0.02


# ============================================================
# 场景 5：事件 feature_version 与 A1 不一致 → 不能使用 A1 的 OOS/校准
# ============================================================
def test_event_fv_mismatch_cannot_use_a1(db, monkeypatch):
    _art(aid="A1", fv=FV)
    b, calls = _run({"T+1": [_ev(aid=None, fv=FV2, p50=10.5)]}, monkeypatch)   # 无 ID 且 fv 与 A1 不一致
    assert b["status"] != "OK"
    assert calls["oos"] == [] and calls["cal"] == []


# ============================================================
# 场景 6/7/8：事件自身身份字段缺失（即使调用方补齐）→ 必须拒绝（P1-01）
# ============================================================
def test_event_missing_model_name_rejected(db):
    _art()
    ev = {"model_version": "v1", "feature_version": FV, "model_artifact_id": "A1"}   # 缺 model_name
    res = ar.resolve_and_validate_event_artifact(ev, model_name="lightgbm", model_version="v1", feature_version=FV)
    assert res["status"] in ("BLOCKED", "REJECT")


def test_event_missing_model_version_rejected(db):
    _art()
    ev = {"model_name": "lightgbm", "feature_version": FV, "model_artifact_id": "A1"}  # 缺 model_version
    res = ar.resolve_and_validate_event_artifact(ev, model_name="lightgbm", model_version="v1", feature_version=FV)
    assert res["status"] in ("BLOCKED", "REJECT")


def test_event_missing_feature_version_rejected(db):
    _art()
    ev = {"model_name": "lightgbm", "model_version": "v1", "model_artifact_id": "A1"}  # 缺 feature_version
    res = ar.resolve_and_validate_event_artifact(ev, model_name="lightgbm", model_version="v1", feature_version=FV)
    assert res["status"] in ("BLOCKED", "REJECT")


# ============================================================
# 场景 9：事件自身身份与调用方期望身份不一致 → 拒绝
# ============================================================
def test_event_identity_conflicts_caller_rejected(db):
    _art(mn="lightgbm", mv="v1", fv=FV)
    ev = {"model_name": "xgboost", "model_version": "v1", "feature_version": FV, "model_artifact_id": "A1"}
    res = ar.resolve_and_validate_event_artifact(ev, model_name="lightgbm", model_version="v1", feature_version=FV)
    assert res["status"] in ("REJECT", "BLOCKED")


# ============================================================
# 场景 10/11/12：create_prediction_event 不传 artifact_id
# ============================================================
def _mk_event(**over):
    kw = dict(symbol="600000", horizon="T+1",
              prediction_started_at="2026-06-01T15:00:00+08:00",
              prediction_completed_at="2026-06-01T15:01:00+08:00",
              feature_available_at="2026-06-01T14:00:00+08:00",
              input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
              model_name="lightgbm", model_version="v1", feature_version=FV)
    kw.update(over)
    return pe.create_prediction_event(**kw)


def test_create_no_id_no_match_rejected(db):
    # 无匹配制品（lightgbm 为强制绑定模型）→ 拒绝写入
    with pytest.raises(pe.PredictionEventError):
        _mk_event()


def test_create_no_id_multiple_candidates_rejected(db):
    _art(aid="A1", fv=FV); _art(aid="A2", fv=FV)   # 多候选（同身份）
    with pytest.raises(pe.PredictionEventError):
        _mk_event()


def test_create_no_id_unique_binds_artifact(db):
    _art(aid="A1", fv=FV)
    ev = _mk_event()
    assert ev["model_artifact_id"] == "A1"                  # 唯一解析成功 → 自动绑定正确 ID


# ============================================================
# 场景 13/14：校准样本隔离
# ============================================================
def _dist100():
    return {t: {"p10": 98, "p25": 99, "p50": 100, "p75": 101, "p90": 102} for t in ("high", "low", "close")}


def _actual100():
    return {"high": 100.5, "low": 99.5, "close": 100}


def _oos_rec(i, aid, sample_date=None):
    rec = schemas.empty_record()
    rec.update({"prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i, "symbol": "600000", "horizon": "T+1",
                "model_name": "lightgbm", "model_version": "v1", "feature_version": FV,
                "calibration_version": "cv1", "model_artifact_id": aid,
                "prediction_distribution_json": json.dumps(_dist100()),
                "actual_ohlc_json": json.dumps(_actual100()),
                "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
                "oos_status": schemas.OOS_VALID, "sample_date": sample_date or ("2026-01-%02d" % ((i % 28) + 1)),
                "calculation_version": "c1", "is_test_fixture": 0})
    return oosrepo.save_evaluation(rec)


def test_calibration_only_uses_target_artifact(db, monkeypatch):
    """A1 与其他 artifact 的 OOS 记录并存 → 校准只能使用 A1（样本总数=A1 的 45 条，而非 90）。"""
    _art(aid="A1", fv=FV)   # 仅 A1 为唯一 production；A2 只作为"其他 artifact_id"的 OOS 记录出现
    for i in range(45):
        _oos_rec(i, "A1", sample_date="2026-01-%02d" % (i + 1))
    for i in range(45):
        _oos_rec(1000 + i, "A2", sample_date="2026-01-%02d" % (i + 1))   # 其他 artifact 的毒记录
    # spy：确认 list_evaluations 以 model_artifact_id="A1" 过滤
    seen = {}
    orig = oosrepo.list_evaluations
    def _spy(**kw):
        seen["aid"] = kw.get("model_artifact_id")
        return orig(**kw)
    monkeypatch.setattr(oosrepo, "list_evaluations", _spy)
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", feature_version=FV, calibration_version="cv1")
    assert res["status"] == "OK"
    assert res["artifact_id"] == "A1"
    assert seen.get("aid") == "A1"                                       # 按 A1 过滤取样本
    total = res["calibration_sample_count"] + res["validation_sample_count"]
    assert total == 45                                                    # 只有 A1 的 45 条，未混入 A2


def test_calibration_insufficient_when_records_not_bound(db):
    """OOS 记录无法证明属于目标 artifact（均为 NULL）→ 不得生成 validated。"""
    _art(aid="A1", fv=FV)
    for i in range(45):
        _oos_rec(i, None)                                                 # 无 artifact_id
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", feature_version=FV, calibration_version="cv1")
    assert res["status"] == "INSUFFICIENT"
    assert cal_store.get_calibration_evidence(
        symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1", artifact_id="A1",
        feature_version=FV, calibration_version="cv1",
        method="split_conformal_time_split", method_version="v2") is None
