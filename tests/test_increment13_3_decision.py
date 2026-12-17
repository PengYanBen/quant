"""增量13.3 决策引擎整改 · 验收测试（隔离临时 DB + fixture；不冒充真实数据）。

覆盖：正式 API 拒绝客户端 prediction_event/horizons；只接受服务器端 event id；不存在 id → BLOCKED；
事件分布 roundtrip；缺供应商证据 / 缺 DB 成熟 OOS MAE → BLOCKED；P1 买卖价语义（legal vs reasonable /
preferred=null / max=no_buy）；期望收益仅在有模型分布证据时非空；/schema 五区域。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction.decision import (decision_service as ds, decision_repository as dr,
                                     decision_builder as db_, schemas)
from app.prediction.decision.formulas import (TradingCostConfig, TradingCostEvidence, MarketRuleEvidence)


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    dr._inited.discard(db); dr.init_decision_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    yield tmp_path
    dr._inited.discard(db); pe._inited.discard(db)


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


def _ev_with_dist(**over):
    base = dict(symbol="600000", horizon="T+1",
                prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
                feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds-x",
                feature_snapshot_id="fs-x", model_name="statistical_mc", model_version="v1", feature_version="f1",
                source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
                trusted_publish_time=True, data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
                data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00",
                local_hash_verified=True,
                pred_distribution={"close": {"p10": 9.7, "p25": 9.9, "p50": 10.3, "p75": 10.5, "p90": 10.7},
                                   "high": {"p10": 10.0, "p25": 10.2, "p50": 10.5, "p75": 10.7, "p90": 11.0},
                                   "low": {"p10": 9.3, "p25": 9.5, "p50": 9.9, "p75": 10.1, "p90": 10.3}})
    base.update(over)
    return pe.create_prediction_event(**base)


# ============ P0-01/P0-02：API 服务器端绑定，拒绝客户端载荷 ============
def test_13_3_01_api_reject_client_event_object(fresh_db):
    c = _client()
    body = {"symbol": "600000", "current_price": 10.0, "horizons": {"T+1": H()},
            "prediction_event": {"prediction_event_id": "x", "symbol": "600000", "horizon": "T+1"}}
    j = c.post("/api/prediction/decision/full", json=body).json()
    assert j.get("ok") is False and j["decision_status"] == schemas.DECISION_BLOCKED


def test_13_3_02_api_reject_client_horizons(fresh_db):
    c = _client()
    body = {"symbol": "600000", "current_price": 10.0, "horizons": {"T+1": H()}}
    j = c.post("/api/prediction/decision/full", json=body).json()
    assert j.get("ok") is False and j["decision_status"] == schemas.DECISION_BLOCKED


def test_13_3_03_api_event_id_not_found_blocked(fresh_db):
    c = _client()
    body = {"symbol": "600000", "current_price": 10.0, "prediction_event_id": "pe-not-exist"}
    j = c.post("/api/prediction/decision/full", json=body).json()
    assert (j.get("decision") or {}).get("status") != schemas.DECISION_OK


# ============ 事件分布 roundtrip + 供应商证据 ============
def test_13_3_04_distribution_roundtrip(fresh_db):
    ev = _ev_with_dist()
    got = pe.get_prediction_event(ev["prediction_event_id"])
    dist = pe.get_event_distribution(got)
    assert dist and dist["close"]["p50"] == 10.3


def test_13_3_05_vendor_evidence_missing_rejected(fresh_db):
    ev = _ev_with_dist()   # data_snapshot ds-x 未在 DB → 供应商/快照证据缺失
    ok, issues = pe.validate_event_for_formal(ev, require_vendor_evidence=True, require_distribution=True)
    assert ok is False
    assert any(("snapshot_not_found" in i) or ("vendor_evidence" in i) for i in issues)


def test_13_3_06_require_distribution_when_missing(fresh_db):
    ev = pe.create_prediction_event(symbol="600000", horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds-x", feature_snapshot_id="fs-x",
        model_name="m", model_version="v1", source_record_id="rec1", vendor="e", vendor_published_at="2026-12-16T14:50:00",
        trusted_publish_time=True, data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
        data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00", local_hash_verified=True)
    ok, issues = pe.validate_event_for_formal(ev, require_distribution=True)
    assert ok is False and any("pred_distribution_missing" in i for i in issues)


# ============ 服务器端绑定：缺供应商证据 / 缺 DB 成熟 MAE → BLOCKED ============
def test_13_3_07_server_bound_no_evidence_blocked(fresh_db):
    ev = _ev_with_dist()   # 有分布，但 DB 无 快照/供应商证据/成熟标签
    dec = ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", 10.0, {},
                                   cost_cfg=_cfg(), cost_evidence=_ce(_cfg()), market_rule_evidence=_mr(),
                                   risk_params=RP, capital=100000, board="main", prev_close=10.0,
                                   persist=False, server_bound=True,
                                   prediction_event_ids={"T+1": ev["prediction_event_id"]})
    assert dec["status"] != schemas.DECISION_OK
    assert dec.get("server_bound") is True


def test_13_3_08_db_mae_absent_reported(fresh_db):
    # 无成熟 OOS 标签 → MAE 来源为空（BLOCKED 依据）
    from app.prediction.decision.decision_service import _load_mae_mfe_provenance
    assert _load_mae_mfe_provenance("600000", "T+1") == {}


# ============ P1 买卖价语义（lenient 计算路径检视 buy_price_plan）============
def _lenient_dec(fresh_db):
    return ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", 10.0, {"T+1": H()},
                                    cost_cfg=_cfg(), cost_evidence=_ce(_cfg()), market_rule_evidence=_mr(),
                                    risk_params=RP, capital=100000, board="main", prev_close=10.0,
                                    persist=False)


def test_13_3_09_buy_price_plan_semantics(fresh_db):
    dec = _lenient_dec(fresh_db)
    plan = dec["horizon_results"]["T+1"]["buy"]["buy_price_plan"]
    # 法律涨跌停边界与合理区间分离
    assert "legal_price_limit_low" in plan and "legal_price_limit_high" in plan
    # 首选挂单价不得直接等于最高可接受价（缺入场模型 → null）
    assert plan["preferred_entry_price"] is None
    # 合理买入下限不得用涨跌停下沿冒充（缺价值依据 → null）
    assert plan["reasonable_buy_low"] is None
    assert plan["max_acceptable_buy_price"] == plan["no_buy_above_price"]


def test_13_3_10_expected_null_without_model_distribution():
    # hpred 缺 base_time 且无 model_name → prediction_meta 不完整 → scenario_type=assumption → 期望收益 null
    cfg = _cfg(); ce = _ce(cfg); mr = _mr()
    risk = {"status": schemas.DECISION_OK, "mae": 0.03, "mfe": 0.06, "volatility": 0.03, "reasons": []}
    hpred = {"p10": 9.7, "p25": 9.85, "p50": 10.3, "p75": 10.5, "p90": 10.7, "horizon": "T+1",
             "horizon_days": 1, "target_date": "2026-12-17", "model_version": "v1",
             "calibration_status": "split_conformal_oos_validated", "pit_status": "strict_pit_pass"}
    r = db_.build_buy(10.0, hpred, risk, dict(RP), cfg, ce, mr, capital=100000, board="main",
                      prev_close=10.0, base_time=None)
    assert r.get("expected_net_return") is None
    assert r.get("expected_basis") == "insufficient_distribution_evidence_null"


def test_13_3_11_schema_endpoint(fresh_db):
    j = _client().get("/api/prediction/decision/schema").json()
    assert j["ok"] is True and len(j["regions"]) == 5
