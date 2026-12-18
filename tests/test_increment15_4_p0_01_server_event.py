"""增量15.4 · P0-01 正式回测从服务端重读原始 Prediction Event —— 真实 SQLite 集成测试。

真实创建 data_snapshot_metadata(含 content_json+content_hash) + vendor_vintage_evidence + multitarget_labels
+ prediction_events + ELIGIBLE oos_evaluation，验证 run_decision_backtest：
使用服务端原始事件的预测分布 + 可信 label.anchor_price + P0-02 已验证 OHLC；调用方伪造内容不生效；
Evaluation 与原始事件不一致 / 缺指纹 / fixture / 缺 event / 缺 OHLC 快照 → BLOCKED。
"""
from __future__ import annotations

import pytest
import pandas as pd

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import data_versioning as dv
from app.prediction.oos_evaluation import repository as oosrepo, schemas
from app.prediction import model_artifact_registry as mar
from app.prediction.decision import decision_backtest as bt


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


def _df():
    dates = ["2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"]
    return pd.DataFrame({
        "date": dates, "open": [100, 100, 103, 108], "high": [101, 104, 109, 110],
        "low": [99, 99, 102, 107], "close": [100, 103, 108, 109], "volume": [1000, 1000, 1000, 1000]})


def _build_chain(eval_over=None, label_over=None, snap_ok=True,
                 register_artifact=True, artifact_over=None, feature_snapshot=True, fs_over=None):
    df = _df()
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "adjust_factor_version": "qfq_v1",
                "data_asof": "2026-06-05"}
    fields = dv.data_snapshot_fields(df)
    ch = fields["content_hash"]
    sid = ps.save_data_snapshot_metadata(
        "600000", fields["source"], fields["adjust"], fields["data_asof"], "fp-snap-" + ch[:8],
        content_hash=ch, row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
        content_json=fields["content_json"], source_version=fields["source_version"],
        adjust_method=fields["adjust_method"], adjust_factor_version=fields["adjust_factor_version"])
    ps.save_vendor_vintage_evidence({
        "evidence_id": "vv1", "provider": "eastmoney", "dataset": "ohlcv", "symbol": "600000",
        "data_vintage_id": "vint1", "vendor_published_at": "2026-06-05T15:00:00+08:00",
        "content_hash": ch, "source": "eastmoney", "adjust_method": "qfq",
        "adjust_factor_version": "qfq_v1", "schema_version": "v1",
        "verification_status": "verified", "verified_at": "2026-06-05T15:00:00+08:00"})
    label = {"label_id": "lb-1", "symbol": "600000", "horizon": "T+3", "anchor_date": "2026-06-01",
             "target_date": "2026-06-05", "label_status": "mature", "calculation_version": "c1",
             "anchor_price": 100.0, "target_high": 109.0, "target_low": 99.0, "target_close": 108.0,
             "snapshot_id": (sid if snap_ok else "no-such-snap"),
             "provider": "eastmoney", "dataset": "ohlcv", "data_vintage_id": "vint1",
             "adjustment_version": "qfq_v1", "vendor_evidence_id": "vv1", "content_hash": ch,
             "price_data_version": "pdv1", "label_observed_at": "2026-06-05T15:05:00+08:00",
             "label_available_at": "2026-06-05T15:00:00+08:00",
             "label_availability_source": "vendor_published_at"}
    label.update(label_over or {})
    ps.save_multitarget_labels([label])
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+3",
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="dside1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1", feature_version="fv1", calibration_version="cv1",
        prediction_cutoff="2026-06-01T15:00:00+08:00", prediction_status="produced",
        pred_distribution={"high": {"p50": 103.0, "p90": 108.0}, "low": {"p10": 97.0, "p50": 99.0},
                           "close": {"p50": 100.0}},
        model_artifact_id="art1", data_as_of="2026-06-01")
    eid = ev["prediction_event_id"]
    # P0-01(15.6)：注册真实模型产物 + 特征快照，供 fail-closed 重算核验（可关闭用于负向测试）
    if register_artifact:
        art = {"model_artifact_id": "art1", "model_name": "lightgbm", "model_version": "v1",
               "model_family": "GBDT", "model_type": "ML", "artifact_purpose": "production",
               "provenance_policy": "strict", "algorithm_version": "alg1", "parameters_hash": "ph1",
               "training_cutoff": "2026-05-01T00:00:00+08:00",
               "training_dataset_fingerprint": "train-fp-1",
               "training_data_available_at": "2026-04-30T00:00:00+08:00",
               "feature_version": "fv1", "feature_schema_version": "v2",
               "dependency_versions_json": {"lightgbm": "4.7.0"}, "status": "production"}
        art.update(artifact_over or {})
        mar.register_artifact(**art)
    if feature_snapshot:
        _fs = {"snapshot_id": "fs1", "symbol": "600000", "anchor_date": "2026-06-01",
               "feature_version": "fv1", "feature_schema_version": "v2",
               "source_data_version": "sv1", "source_data_snapshot_id": "dside1"}
        _fs.update(fs_over or {})
        ps.save_feature_snapshot(_fs)
    rec = {**schemas.empty_record(),
           "evaluation_id": "oos-" + eid, "prediction_event_id": eid, "label_id": "lb-1",
           "symbol": "600000", "horizon": "T+3", "model_name": "lightgbm", "model_version": "v1",
           "feature_version": "fv1", "calibration_version": "cv1", "model_artifact_id": "art1",
           "eligibility_status": schemas.ELIGIBLE, "is_test_fixture": 0,
           "evaluator_version": "v", "calculation_version": "c",
           "evidence_fingerprint": "fp-e1", "created_at": 1.0}
    rec.update(eval_over or {})
    if "evidence_fingerprint" not in (eval_over or {}):
        # P0-01：存入可按原始规则重算的 source evidence 指纹（与生产 _resolve_server_event 同源重算）
        from app.prediction.decision.decision_backtest import _recompute_source_evidence_fp as _rfp
        _fp, _rs = _rfp(pe.get_prediction_event(eid), ps.get_multitarget_label("lb-1"), rec)
        rec["evidence_fingerprint"] = _fp if _fp else "UNRESOLVABLE"
    oosrepo.save_evaluation(rec)
    return eid


def test_uses_server_distribution_not_forged(env):
    eid = _build_chain()
    forged = {"high": {"p50": 200.0, "p90": 210.0}, "low": {"p10": 50.0}, "close": {"p50": 150.0}}
    out = bt.run_decision_backtest([{"prediction_event_id": eid, "pred_distribution": forged,
                                     "anchor_close": 999.0}])
    assert out.get("trades"), out
    t = out["trades"][0]
    assert t["filled"] is True
    # DB 分布 high.p50=103 -> TP1=103；伪造(200/210)将无法命中这些 bar
    assert t["take_profit_1"] == 103.0


def test_uses_label_anchor_not_forged(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([{"prediction_event_id": eid, "anchor_close": 999.0}])
    t = out["trades"][0]
    assert t["filled"] is True
    assert abs(t["entry_candidate_price"] - 99.5) < 0.01   # 来自可信 anchor_price=100，而非 999


def test_caller_identity_forgery_ignored(env):
    eid = _build_chain()
    # 调用方伪造 symbol/model_version，但服务端只按 id 重读，身份用 DB 事件 -> 仍可解析
    out = bt.run_decision_backtest([{"prediction_event_id": eid, "symbol": "000001",
                                     "model_version": "EVIL"}])
    assert out.get("trades"), out
    assert out["trades"][0]["symbol"] == "600000"


def test_eval_artifact_mismatch_blocked(env):
    eid = _build_chain(eval_over={"model_artifact_id": "art_OTHER"})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert out.get("reason") == "no_server_verified_eligible_oos_samples"


def test_missing_evidence_fingerprint_blocked(env):
    eid = _build_chain(eval_over={"evidence_fingerprint": ""})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_fixture_evaluation_excluded(env):
    eid = _build_chain(eval_over={"is_test_fixture": 1})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"


def test_no_db_event_blocked(env):
    out = bt.run_decision_backtest(["nonexistent-event-id"])
    assert out["status"] == "BLOCKED"
    assert out.get("reason") == "no_server_verified_eligible_oos_samples"


def test_missing_ohlc_snapshot_excluded(env):
    eid = _build_chain(snap_ok=False)   # label.snapshot_id 指向不存在的快照
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    reasons = str(out.get("excluded_reasons"))
    assert "ohlc_snapshot_missing" in reasons


def test_used_evidence_returned(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    ue = out.get("used_evidence")
    assert ue and len(ue) == 1
    u = ue[0]
    assert u["prediction_event_id"] == eid
    assert u["evaluation_id"] and u["label_id"] and u["evidence_fingerprint"]
    assert u["ohlc_evidence"].get("snapshot_id") and u["ohlc_evidence"].get("content_hash")
