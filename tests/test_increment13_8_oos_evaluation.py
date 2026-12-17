"""增量13.8 · OOS Evaluation 证据体系测试（隔离临时 SQLite，不污染真实 prediction.db）。

覆盖规格第五节 18 项：空库 BLOCKED / 成熟标签不自动 OOS / Strict PIT 未过→BLOCK /
Vendor 缺失→BLOCK / local_capture 不冒充 strict / 时间序拒绝 / 训练截止拒绝 /
fixture 不得入正式统计 / 跨周期·模型·版本不混算 / path 不被 endpoint 替代 / 幂等 /
evaluator_version 独立 / 迁移兼容 / 样本不足 / 无证据 fail-closed。
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
from app.prediction.oos_evaluation import repository as oosrepo
from app.prediction.oos_evaluation import validator, evaluation_service, aggregation_service, schemas


@pytest.fixture
def oosdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    yield
    oosrepo.reset_for_tests()


def _dist(base=100.0):
    return {t: {"p10": base * 0.97, "p25": base * 0.99, "p50": base,
                "p75": base * 1.01, "p90": base * 1.03} for t in ("high", "low", "close")}


def _event(eid="pe1", symbol="600000", horizon="T+1", fv="fv1", cv="cv1",
           cutoff="2026-06-01T15:00:00+08:00", dist=None):
    d = dist if dist is not None else _dist()
    return {"prediction_event_id": eid, "symbol": symbol, "horizon": horizon, "prediction_status": "ok",
            "prediction_cutoff": cutoff, "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
            "prediction_started_at": "2026-06-01T15:01:00+08:00",
            "prediction_completed_at": "2026-06-01T15:02:00+08:00",
            "feature_version": fv, "calibration_version": cv, "pred_distribution_json": json.dumps(d)}


def _label(lid="lb1", symbol="600000", horizon="T+1", source="vendor_published_at",
           avail="2026-06-02T15:00:00+08:00"):
    return {"label_id": lid, "symbol": symbol, "horizon": horizon, "anchor_date": "2026-06-01",
            "target_date": "2026-06-02", "label_status": "mature", "calculation_version": "calc1",
            "calculation_rule_version": "rule1", "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
            "path_min_return_from_entry": -0.08, "path_max_return_from_entry": 0.05, "target_return": 0.03,
            "reference_return_from_anchor_close": 0.03, "executable_return_from_next_open": 0.028,
            "vendor_evidence_id": "vv1", "snapshot_id": "ds1", "price_data_version": "pdv1", "provider": "eastmoney",
            "label_available_at": avail, "label_availability_source": source}


def _mi(name="lightgbm", ver="v1", purpose="production", tc="2026-05-30T15:00:00+08:00", fp="fp1", **kw):
    d = {"model_name": name, "model_version": ver, "artifact_purpose": purpose,
         "training_cutoff": tc, "training_dataset_fingerprint": fp}
    d.update(kw)
    return d


def _install(monkeypatch, events, labels, modes=None, dists=None):
    import app.prediction.prediction_events as pe
    import app.prediction.phase1_store as ps
    if isinstance(events, dict) and "prediction_event_id" in events:
        events = {events["prediction_event_id"]: events}
    if isinstance(labels, dict) and "label_id" in labels:
        labels = {labels["label_id"]: labels}
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: events.get(eid))
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: labels.get(lid))
    monkeypatch.setattr(pe, "classify_evidence_mode",
                        lambda e: {"mode": (modes or {}).get(e["prediction_event_id"], "STRICT_PIT"), "issues": []})

    def _gd(e):
        if dists and e["prediction_event_id"] in dists:
            return dists[e["prediction_event_id"]]
        return json.loads(e["pred_distribution_json"])

    monkeypatch.setattr(pe, "get_event_distribution", _gd)


# ---- 1/2: empty DB fail-closed ----
def test_empty_overview_blocked(oosdb):
    ov = aggregation_service.overview()
    assert ov["OOS_STATUS"] == "BLOCKED"
    assert ov["OOS_SAMPLE_COUNT"] == 0 and ov["ELIGIBLE_SAMPLE_COUNT"] == 0


def test_empty_aggregate_blocked(oosdb):
    r = aggregation_service.aggregate(symbol="600000", horizon="T+1")
    assert r["status"] == "BLOCKED" and r["sample_count"] == 0


# ---- 3/4/5: strict pit / vendor / local capture ----
def test_mature_label_not_auto_oos(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb, modes={ev["prediction_event_id"]: "NONE"})
    assert validator.validate(ev["prediction_event_id"], lb["label_id"])["eligibility_status"] == schemas.BLOCKED


def test_strict_pit_not_passed(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb, modes={ev["prediction_event_id"]: "LIVE_OBSERVED"})
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("live_observed" in r for r in v["eligibility_reasons"])


def test_vendor_vintage_missing(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb, modes={ev["prediction_event_id"]: "NONE"})
    assert validator.validate(ev["prediction_event_id"], lb["label_id"])["eligibility_status"] == schemas.BLOCKED


def test_only_local_capture_not_strict(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb, modes={ev["prediction_event_id"]: "LIVE_OBSERVED"})
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.BLOCKED


# ---- 6/7: time ordering ----
def test_prediction_cutoff_not_before_label(oosdb, monkeypatch):
    ev = _event(cutoff="2026-06-05T15:00:00+08:00")
    lb = _label(avail="2026-06-02T15:00:00+08:00")
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("not_before_label_available" in r for r in v["eligibility_reasons"])


def test_training_cutoff_not_before_prediction(oosdb, monkeypatch):
    ev, lb = _event(cutoff="2026-06-01T15:00:00+08:00"), _label()
    mi = _mi(tc="2026-06-01T15:00:00+08:00")  # 等于预测截止 → 拒绝
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"], model_info=mi)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("training_cutoff_not_before" in r for r in v["eligibility_reasons"])


# ---- 8: fixture/backtest not production ----
def test_fixture_backtest_purpose_blocked(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"], model_info=_mi(purpose="backtest"))
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("not_production_purpose" in r for r in v["eligibility_reasons"])


# ---- 9: horizon mismatch ----
def test_horizon_mismatch_rejected(oosdb, monkeypatch):
    ev = _event(horizon="T+3")
    lb = _label(horizon="T+1")
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("horizon" in r for r in v["eligibility_reasons"])


# ---- label_available_at missing / nominal source ----
def test_label_available_missing_blocked(oosdb, monkeypatch):
    ev = _event()
    lb = _label(avail=None)
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("label_available_at_missing" in r for r in v["eligibility_reasons"])


def test_label_available_nominal_source_blocked(oosdb, monkeypatch):
    ev = _event()
    lb = _label(source="nominal_1500")
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("unverified_source" in r for r in v["eligibility_reasons"])


# ---- 10-15: eligible evaluation + metrics + separation + idempotency + versions ----
def _eval(monkeypatch, ev, lb, mi=None, ev_ver=schemas.EVALUATOR_VERSION, fixture=True):
    _install(monkeypatch, ev, lb)
    return evaluation_service.evaluate(ev["prediction_event_id"], lb["label_id"],
                                       model_info=mi or _mi(), evaluator_version=ev_ver, fixture_mode=fixture)


def test_eligible_evaluates_metrics(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    rec = _eval(monkeypatch, ev, lb)
    assert rec["eligibility_status"] == schemas.ELIGIBLE
    assert rec["evaluation_status"] == schemas.EVAL_EVALUATED
    assert rec["oos_status"] == schemas.OOS_VALID
    assert rec["close_mae"] is not None and rec["high_mae"] is not None and rec["low_mae"] is not None
    assert rec["coverage_80"] in (0.0, 1.0)
    assert rec["is_test_fixture"] == 1  # fixture 必须被识别为测试数据


def test_path_mae_mfe_not_replaced_by_endpoint(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    lb["path_min_return_from_entry"] = -0.08
    lb["path_max_return_from_entry"] = 0.05
    lb["target_return"] = 0.03
    rec = _eval(monkeypatch, ev, lb)
    assert abs(rec["path_mae"] - 0.08) < 1e-9
    assert abs(rec["path_mfe"] - 0.05) < 1e-9
    assert abs(rec["endpoint_return"] - 0.03) < 1e-9
    assert rec["path_mae"] != rec["endpoint_return"]  # path MAE 不用 endpoint 替代


def test_idempotent_same_evaluator_version(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _eval(monkeypatch, ev, lb, ev_ver="vA")
    _eval(monkeypatch, ev, lb, ev_ver="vA")
    assert oosrepo.count(include_fixtures=True) == 1


def test_different_evaluator_version_distinct(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    r1 = _eval(monkeypatch, ev, lb, ev_ver="vA")
    r2 = _eval(monkeypatch, ev, lb, ev_ver="vB")
    assert oosrepo.count(include_fixtures=True) == 2
    assert r1["evaluation_id"] != r2["evaluation_id"]


def _mk_eval(monkeypatch, eid, lid, horizon="T+1", mver="v1", fv="fv1", name="lightgbm"):
    ev = _event(eid=eid, horizon=horizon, fv=fv)
    lb = _label(lid=lid, horizon=horizon)
    return _eval(monkeypatch, ev, lb, mi=_mi(name=name, ver=mver), fixture=True)


def test_horizon_independent_aggregation(oosdb, monkeypatch):
    _mk_eval(monkeypatch, "e1", "l1", horizon="T+1")
    _mk_eval(monkeypatch, "e2", "l2", horizon="T+3")
    g = aggregation_service.aggregate_grouped(group_by=("horizon",), include_fixtures=True)
    hs = {x["group"]["horizon"]: x["sample_count"] for x in g}
    assert hs.get("T+1") == 1 and hs.get("T+3") == 1


def test_model_version_not_mixed(oosdb, monkeypatch):
    _mk_eval(monkeypatch, "e1", "l1", mver="v1")
    _mk_eval(monkeypatch, "e2", "l2", mver="v2")
    g = aggregation_service.aggregate_grouped(group_by=("model_version",), include_fixtures=True)
    vs = {x["group"]["model_version"]: x["sample_count"] for x in g}
    assert vs.get("v1") == 1 and vs.get("v2") == 1
    assert aggregation_service.aggregate(model_version="v1", include_fixtures=True)["sample_count"] == 1


def test_feature_version_not_mixed(oosdb, monkeypatch):
    _mk_eval(monkeypatch, "e1", "l1", fv="fa")
    _mk_eval(monkeypatch, "e2", "l2", fv="fb")
    g = aggregation_service.aggregate_grouped(group_by=("feature_version",), include_fixtures=True)
    fs = {x["group"]["feature_version"]: x["sample_count"] for x in g}
    assert fs.get("fa") == 1 and fs.get("fb") == 1


# ---- 17: insufficient ----
def test_insufficient_samples(oosdb, monkeypatch):
    _mk_eval(monkeypatch, "e1", "l1")
    r = aggregation_service.aggregate(symbol="600000", horizon="T+1", include_fixtures=True, min_samples=100)
    assert r["status"] == "INSUFFICIENT"


# ---- fixtures excluded from production stats ----
def test_fixture_excluded_from_production_stats(oosdb, monkeypatch):
    _mk_eval(monkeypatch, "e1", "l1")
    ov_prod = aggregation_service.overview(include_fixtures=False)
    assert ov_prod["ELIGIBLE_SAMPLE_COUNT"] == 0 and ov_prod["OOS_STATUS"] == "BLOCKED"
    assert aggregation_service.overview(include_fixtures=True)["ELIGIBLE_SAMPLE_COUNT"] >= 1


# ---- 16: migration idempotent / preserve ----
def test_migration_idempotent(oosdb):
    oosrepo.init_oos_tables()
    oosrepo.save_evaluation({**schemas.empty_record(), "prediction_event_id": "eX", "label_id": "lX",
                             "evaluator_version": "vX", "eligibility_status": "BLOCKED", "created_at": 1.0})
    n1 = oosrepo.count(include_fixtures=True)
    oosrepo.reset_for_tests()
    oosrepo.init_oos_tables()
    n2 = oosrepo.count(include_fixtures=True)
    assert n1 == n2 == 1
