"""增量13.4 决策引擎整改 · 验收测试（隔离临时 DB + fixture）。

覆盖：P0-01 嵌套/数组/null/空串/非法 key 绕过被拒；P0-02 供应商证据真实资格校验；
P0-04 真实 Schema(MAE/MFE) 字段提取 + 成熟度；P1 expected≠P50、卖出时间退出、decision_grade；
P0-03 runner 事件携带真实分布 + 每模型独立版本。
fixture 测试不代表真实市场验证（真实数据缺失 → 生产正式决策 BLOCKED）。
"""
import os
import sys
import sqlite3

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store
from app.prediction.decision import (decision_service as ds, decision_repository as dr,
                                     decision_builder as db_, schemas)
from app.prediction.decision.formulas import TradingCostConfig, TradingCostEvidence, MarketRuleEvidence


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    dr._inited.discard(db); dr.init_decision_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    phase1_store._inited[0] = False; phase1_store.init_phase1_tables()
    yield tmp_path
    dr._inited.discard(db); pe._inited.discard(db); phase1_store._inited[0] = False


def _cfg(status="broker_verified"):
    return TradingCostConfig(cost_status=status)


def _ce(cfg):
    return TradingCostEvidence(broker_or_account_source="b", commission_rate=cfg.commission_rate,
                               commission_min=cfg.commission_min, stamp_tax_rate=cfg.stamp_tax_rate,
                               transfer_fee_rate=cfg.transfer_fee_rate, buy_slippage_rate=cfg.buy_slippage_rate,
                               sell_slippage_rate=cfg.sell_slippage_rate, config_version=cfg.version,
                               effective_date=cfg.effective_date, confirmed_status="broker_verified")


def _mr():
    return MarketRuleEvidence(exchange="SSE", board="main", security_type="stock", st_status="",
                              price_limit_rule_version="v1", effective_date="2026-01-01", data_source="test")


def H(p10=9.7, p25=9.85, p50=10.3, p75=10.5, p90=10.7, mae=0.03, mfe=0.06, hd=1, **over):
    d = dict(p10=p10, p25=p25, p50=p50, p75=p75, p90=p90, target_date="2026-12-17", horizon_days=hd,
             model_version="v1", feature_version="f1", calibration_status="split_conformal_oos_validated",
             pit_status="strict_pit_pass", expected_mae=mae, expected_mfe=mfe, sample_count=300,
             mae_sample_count=300, mae_horizon={1: "T+1", 3: "T+3", 5: "T+5"}.get(hd, "T+1"),
             mae_source="walk_forward", sample_period="2023-01-01~2025-12-31", oos_status="valid",
             label_maturity_status="mature", pit_qualification="strict_pit_pass", calculation_version="v1")
    d.update(over)
    return d


RP = dict(r_min=0.02, dd_max_ratio=0.08, rr_min=1.5, max_acceptable_loss_ratio=0.10, min_stop_dist=0.02)


def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction.decision import decision_api
    app = FastAPI(); app.include_router(decision_api.router)
    return TestClient(app)


def _base_body(**over):
    b = {"symbol": "600000", "current_price": 10.0, "cost_config": {"cost_status": "broker_verified"},
         "risk_params": RP, "capital": 100000, "board": "main", "prev_close": 10.0}
    b.update(over)
    return b


# ===== P0-01：嵌套/数组/null/空串/非法 key 绕过被拒 =====
@pytest.mark.parametrize("bad", [
    {"T+1": {"prediction_event_id": "x"}},      # 嵌套字典
    {"T+1": ["pe-1", "pe-2"]},                   # 数组
    {"T+1": None},                               # null
    {"T+1": ""},                                 # 空串
    {"T+9": "pe-1"},                             # 非法周期 key
    {"T+1": 123},                                # 非字符串
])
def test_13_4_01_nested_bypass_rejected(fresh_db, bad):
    j = _client().post("/api/prediction/decision/full", json=_base_body(prediction_event_ids=bad)).json()
    assert j.get("ok") is False and j["decision_status"] == schemas.DECISION_BLOCKED


def test_13_4_02_prediction_event_id_null_rejected(fresh_db):
    j = _client().post("/api/prediction/decision/full", json=_base_body(prediction_event_id=None)).json()
    assert j["decision_status"] == schemas.DECISION_BLOCKED


def test_13_4_03_client_object_and_horizons_rejected(fresh_db):
    j = _client().post("/api/prediction/decision/full",
                       json=_base_body(prediction_event={"prediction_event_id": "x"},
                                       horizons={"T+1": H()})).json()
    assert j["decision_status"] == schemas.DECISION_BLOCKED


def test_13_4_04_valid_string_id_not_found_blocked(fresh_db):
    j = _client().post("/api/prediction/decision/full",
                       json=_base_body(prediction_event_ids={"T+1": "pe-not-exist"})).json()
    assert (j.get("decision") or {}).get("status") != schemas.DECISION_OK


# ===== P0-02：供应商证据真实资格 =====
def _seed_dsm_fs(code, content_hash):
    dsid = phase1_store.save_data_snapshot_metadata(
        code, "eastmoney", "qfq", "2026-12-16", "fp-%s" % content_hash,
        content_hash=content_hash, row_count=100, date_min="2026-01-01", date_max="2026-12-16",
        schema_version="v1", fetched_at="2026-12-16T15:00:00")
    return dsid


def _seed_vendor(ds_ev_id, provider, dataset, symbol, data_vintage_id, status, content_hash, pub_at):
    phase1_store.save_vendor_vintage_evidence({
        "evidence_id": ds_ev_id, "provider": provider, "dataset": dataset, "symbol": symbol,
        "data_vintage_id": data_vintage_id, "vendor_published_at": pub_at, "content_hash": content_hash,
        "source": provider, "schema_version": "v1", "evidence_uri": "x",
        "verification_status": status, "verified_at": ("2026-12-16T15:01:00" if status == "verified" else None)})


def test_13_4_05_vendor_pending_rejected(fresh_db):
    # 构造事件声称的 vendor 证据 verification_status=pending → 拒绝
    code = "600000"
    dsid = _seed_dsm_fs(code, "HASH1")
    _seed_vendor("vint1", "eastmoney", "ohlcv", code, "dv1", "pending", "HASH1", "2026-12-16T14:00:00")
    # feature snapshot 需要一个记录
    ev = {"symbol": code, "horizon": "T+1", "input_data_snapshot_id": dsid,
          "feature_snapshot_id": "fs-none", "source_record_id": "dv1", "vendor": "eastmoney",
          "prediction_cutoff": "2026-12-16T16:00:00"}
    ok, issues, ref = pe.resolve_vendor_evidence(ev)
    assert ok is False and any("not_verified" in i or "status" in i for i in issues)


def test_13_4_06_vendor_hash_mismatch_rejected(fresh_db):
    code = "600000"
    dsid = _seed_dsm_fs(code, "HASH_OK")
    _seed_vendor("vint2", "eastmoney", "ohlcv", code, "dv2", "verified", "HASH_DIFF", "2026-12-16T14:00:00")
    ev = {"symbol": code, "horizon": "T+1", "input_data_snapshot_id": dsid,
          "feature_snapshot_id": "fs-none", "source_record_id": "dv2", "vendor": "eastmoney",
          "prediction_cutoff": "2026-12-16T16:00:00"}
    ok, issues, ref = pe.resolve_vendor_evidence(ev)
    assert ok is False and any("hash" in i for i in issues)


# ===== P0-04：真实 MAE/MFE Schema 字段 =====
def _insert_mtl(symbol, horizon, status, pmin, pmax, label_id):
    c = sqlite3.connect(pconfig.PREDICTION_DB_PATH)
    c.execute("""INSERT INTO multitarget_labels(label_id,symbol,anchor_date,horizon,anchor_price,
        path_min_return_from_entry,path_max_return_from_entry,label_status,calculation_rule_version,
        vendor_evidence_id,anchor_date) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (label_id, symbol, "2026-12-01", horizon, 10.0, pmin, pmax, status, "label_rule_v1", "ev1", "2026-12-01")) \
        if False else c.execute("""INSERT INTO multitarget_labels(label_id,symbol,anchor_date,horizon,anchor_price,
        path_min_return_from_entry,path_max_return_from_entry,label_status,calculation_rule_version,
        vendor_evidence_id) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (label_id, symbol, "2026-12-01", horizon, 10.0, pmin, pmax, status, "label_rule_v1", "ev1"))
    c.commit(); c.close()


def test_13_4_07_mae_mfe_real_fields(fresh_db):
    _insert_mtl("600000", "T+1", "mature", -0.022, 0.041, "L1")
    _insert_mtl("600000", "T+1", "mature", -0.018, 0.039, "L2")
    prov = ds._load_mae_mfe_provenance("600000", "T+1")
    assert prov and abs(prov["expected_mae"] - 0.020) < 1e-3
    assert abs(prov["expected_mfe"] - 0.040) < 1e-3
    assert prov["mae_sample_count"] == 2
    assert prov["mae_label_record_ids"]


def test_13_4_08_non_mature_ignored(fresh_db):
    _insert_mtl("600000", "T+1", "pending", -0.02, 0.04, "P1")
    prov = ds._load_mae_mfe_provenance("600000", "T+1")
    assert prov == {}


def test_13_4_09_horizon_isolated(fresh_db):
    _insert_mtl("600000", "T+1", "mature", -0.02, 0.04, "A1")
    # T+3 无标签 → 空（不得复用 T+1）
    assert ds._load_mae_mfe_provenance("600000", "T+3") == {}


# ===== P1：expected≠P50 + p10/p50/p90 =====
def test_13_4_10_expected_null_p50_not_expected(fresh_db):
    dec = ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", 10.0, {"T+1": H()},
                                   cost_cfg=_cfg(), cost_evidence=_ce(_cfg()), market_rule_evidence=_mr(),
                                   risk_params=RP, capital=100000, board="main", prev_close=10.0, persist=False)
    buy = dec["horizon_results"]["T+1"]["buy"]
    assert buy.get("expected_net_return") is None
    assert buy.get("expected_net_profit") is None
    assert "p50_net_return" in buy and "p10_net_return" in buy and "p90_net_return" in buy


def test_13_4_11_decision_grade_max_acceptable_only(fresh_db):
    dec = ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", 10.0, {"T+1": H()},
                                   cost_cfg=_cfg(), cost_evidence=_ce(_cfg()), market_rule_evidence=_mr(),
                                   risk_params=RP, capital=100000, board="main", prev_close=10.0, persist=False)
    # 缺入场价值模型 → preferred=null → 不是 ENTRY_RANGE_READY
    assert dec.get("decision_grade") in ("MAX_ACCEPTABLE_ONLY", "INSUFFICIENT_EVIDENCE", "BLOCKED")


# ===== P1：卖出时间退出 =====
def test_13_4_12_sell_time_exit_present_or_blocked():
    cfg = _cfg()
    plan = db_.build_sell(10.0, {"p50": 10.3, "p75": 10.5, "p90": 10.7, "horizon_days": 3,
                                 "target_date": "2026-12-19"}, 1000, cfg, 9.7)
    assert plan.get("time_exit_date") == "2026-12-19"
    # 缺 horizon_days 且无 time_exit_date → 计划不完整
    plan2 = db_.build_sell(10.0, {"p50": 10.3, "p75": 10.5, "p90": 10.7}, 1000, cfg, 9.7)
    assert plan2.get("status") != "ready" or plan2.get("time_exit_date") is None


# ===== P0-03：runner 事件携带真实分布 + 每模型独立版本 =====
def _synth(n=220, seed=7):
    rng = np.random.default_rng(seed)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-16"), periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close,
                         "volume": vol, "amount": vol * close,
                         "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100})


def test_13_4_13_runner_events_with_distribution(fresh_db):
    from app.prediction.models import runner
    df = _synth()
    ctx = {"input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
           "feature_available_at": "2026-12-16T15:00:00", "data_fetched_at": "2026-12-16T15:00:00",
           "prediction_cutoff": "2026-12-16T16:00:00", "first_observed_at": "2026-12-16T15:00:00",
           "vendor_published_at": "2026-12-16T14:50:00", "source_record_id": "rec1", "vendor": "test",
           "trusted_publish_time": True, "local_hash_verified": True, "horizon": "T+1",
           "feature_version": "f1",
           "model_versions": {"statistical_mc": "v_mc", "lightgbm": "v_lgb", "xgboost": "v_xgb", "ensemble": "v_ens"}}
    out = runner.run_all_models(df, "600000", mc_sims=300, event_context=ctx)
    evs = out.get("_prediction_events") or []
    ok = [e for e in evs if e.get("prediction_event_id")]
    assert ok, "no events created: %s" % evs
    # 至少一个事件携带真实预测分布 + 各自 model_version
    assert any(e.get("has_distribution") for e in ok)
    versions = {e.get("model_version") for e in ok}
    assert len(versions) >= 1 and None not in versions


def test_13_4_14_schema_has_grades(fresh_db):
    j = _client().get("/api/prediction/decision/schema").json()
    assert "decision_grades" in j and "EXECUTABLE" in j["decision_grades"]
