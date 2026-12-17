"""增量13.1 决策引擎可靠性整改 · 验收测试。

诚实原则：全部使用隔离临时 DB + 明确标注的合成/fixture 数据；不冒充真实行情/Vendor Vintage/真实 PIT。
逐条覆盖任务书第五节要求的 20 项验收（P0-01/02/03/04 + P1），以及 P0-03 预测事件严格时间/PIT 规则。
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
                                     horizon_selector as hs, decision_builder as db_,
                                     decision_repository, schemas)
from app.prediction.decision.formulas import (TradingCostConfig, TradingCostEvidence, MarketRuleEvidence)


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    dr._inited.discard(db)
    dr.init_decision_tables()
    pe._inited.discard(db)
    pe.init_prediction_event_tables()
    yield tmp_path
    dr._inited.discard(db)
    pe._inited.discard(db)


def _cfg(status="broker_verified"):
    return TradingCostConfig(cost_status=status)


def _ce(cfg):
    return TradingCostEvidence(broker_or_account_source="test-broker",
                               commission_rate=cfg.commission_rate, commission_min=cfg.commission_min,
                               stamp_tax_rate=cfg.stamp_tax_rate, transfer_fee_rate=cfg.transfer_fee_rate,
                               buy_slippage_rate=cfg.buy_slippage_rate, sell_slippage_rate=cfg.sell_slippage_rate,
                               config_version=cfg.version, effective_date=cfg.effective_date,
                               confirmed_status="broker_verified")


def _mr(board="main", st=""):
    return MarketRuleEvidence(exchange="SSE", board=board, security_type="stock", st_status=st,
                              price_limit_rule_version="v1", effective_date="2026-01-01", data_source="test")


def H(p10=9.7, p25=9.85, p50=10.3, p75=10.5, p90=10.7, mae=0.03, mfe=0.06,
      cal="split_conformal_oos_validated", pit="strict_pit_pass", model="v1", hd=1, **over):
    d = dict(p10=p10, p25=p25, p50=p50, p75=p75, p90=p90, target_date="2026-12-17", horizon_days=hd,
             model_version=model, feature_version="f1", calibration_status=cal, pit_status=pit,
             expected_mae=mae, expected_mfe=mfe, sample_count=300, mae_sample_count=300,
             mae_horizon={1: "T+1", 3: "T+3", 5: "T+5"}.get(hd, "T+1"),
             mae_source="walk_forward", sample_period="2023-01-01~2025-12-31",
             oos_status="valid", label_maturity_status="mature",
             pit_qualification="strict_pit_pass", calculation_version="v1")
    d.update(over)
    return d


RP = dict(r_min=0.02, dd_max_ratio=0.08, rr_min=1.5, max_acceptable_loss_ratio=0.10, min_stop_dist=0.02)


def _dec(h, cfg=None, ce=None, mr=None, rp=None, capital=100000, price=10.0, prev=10.0,
         board="main", st=False, persist=True, **kw):
    cfg = cfg or _cfg()
    return ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", price, h,
                                    cost_cfg=cfg, cost_evidence=ce or _ce(cfg),
                                    market_rule_evidence=mr or _mr(board, "st" if st else ""),
                                    risk_params=rp or RP, capital=capital, board=board, is_st=st,
                                    prev_close=prev, persist=persist, **kw)


# ================= P0-01 多周期资格 =================
def test_01_high_return_but_unqualified_not_recommended(fresh_db):
    # T+1 收益最高但资格不足（BLOCKED）；T+3 收益较低但 OK → 必选 T+3
    hr = {"T+1": {"status": schemas.DECISION_BLOCKED, "buy_status": "READY",
                  "net_return": 0.50, "net_rr": 3.0, "bearish_net": -0.02, "reliability": 300},
          "T+3": {"status": schemas.DECISION_OK, "buy_status": "READY",
                  "net_return": 0.10, "net_rr": 2.0, "bearish_net": -0.02, "reliability": 300}}
    sel = hs.select(hr)
    assert sel["recommended"] == "T+3"
    assert any(x["horizon"] == "T+1" for x in sel["rejected"])


def test_01b_estimate_only_goes_to_simulated_not_formal(fresh_db):
    hr = {"T+1": {"status": schemas.DECISION_OK, "buy_status": "ESTIMATE_ONLY",
                  "net_return": 0.50, "net_rr": 3.0, "bearish_net": -0.02, "reliability": 300},
          "T+3": {"status": schemas.DECISION_OK, "buy_status": "READY",
                  "net_return": 0.10, "net_rr": 2.0, "bearish_net": -0.02, "reliability": 300}}
    sel = hs.select(hr)
    assert sel["recommended"] == "T+3"
    assert any(x["horizon"] == "T+1" for x in sel["simulated_candidates"])


def test_02_all_unqualified_no_recommendation(fresh_db):
    hr = {"T+1": {"status": schemas.DECISION_INSUFFICIENT, "buy_status": "READY", "net_return": 0.5},
          "T+3": {"status": schemas.DECISION_NA, "buy_status": "READY", "net_return": 0.2}}
    sel = hs.select(hr)
    assert sel["recommended"] is None
    assert sel["ranking"] == []


def test_02b_service_high_return_unqualified_over_qualified(fresh_db):
    # 集成：T+1 收益更大但 pit 非 strict（不合格），T+3 合格 → 选 T+3
    h = {"T+1": H(p50=11.0, pit="forward_observed"),
         "T+3": H(p50=10.3, hd=3, target_date="2026-12-19")}
    dec = _dec(h, persist=False)
    assert dec["status"] == schemas.DECISION_OK
    assert dec["selection"]["recommended"] == "T+3"


# ================= P0-02 P10/最大亏损 =================
def test_03_missing_maxloss_not_pass(fresh_db):
    rp = dict(RP); del rp["max_acceptable_loss_ratio"]
    dec = _dec({"T+1": H()}, rp=rp)
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    b = dec["horizon_results"]["T+1"]["buy"]
    assert b.get("p10_risk", {}).get("check") == "maxloss_missing"
    assert b.get("p10_risk_ok") is False


def test_04_missing_p10_not_pass(fresh_db):
    cfg = _cfg(); ce = _ce(cfg); mr = _mr()
    risk = {"status": schemas.DECISION_OK, "mae": 0.03, "mfe": 0.06, "volatility": 0.03, "reasons": []}
    hpred = {"p50": 10.3, "p25": 9.85, "p75": 10.5, "p90": 10.7, "horizon": "T+1", "horizon_days": 1,
             "target_date": "2026-12-17", "model_version": "v1",
             "calibration_status": "split_conformal_oos_validated", "pit_status": "strict_pit_pass"}
    r = db_.build_buy(10.0, hpred, risk, dict(RP), cfg, ce, mr, capital=100000, board="main", prev_close=10.0)
    assert r.get("p10_risk", {}).get("check") == "p10_missing"
    assert r.get("p10_risk_ok") is False
    assert r.get("decision_status") == schemas.DECISION_INSUFFICIENT


def test_04b_p10_exceeds_maxloss_na(fresh_db):
    rp = dict(RP); rp["max_acceptable_loss_ratio"] = 0.03
    dec = _dec({"T+1": H(p10=8.0, p25=8.6)}, rp=rp, persist=False)
    assert dec["horizon_results"]["T+1"]["buy"]["p10_risk_ok"] is False
    assert dec["status"] == schemas.DECISION_NA


# ================= P1-02 MAE/MFE 证据质量 =================
def test_05_mae_horizon_mismatch_rejected(fresh_db):
    dec = _dec({"T+1": H(mae=0.03, mae_horizon="T+3")})
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    assert any("mae_horizon_mismatch" in str(x) for x in dec["horizon_results"]["T+1"]["validation_reasons"])


def test_06_mae_historical_backfill_not_oos(fresh_db):
    dec = _dec({"T+1": H(mae_source="historical_backfill")})
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    assert any("mae_source_not_oos" in str(x) for x in dec["horizon_results"]["T+1"]["validation_reasons"])


# ================= P0-03 预测事件：PIT/时间/快照 =================
def test_07_local_hash_not_strict_pit(fresh_db):
    # 本地 hash 正确但无可信发布时间 → 不得自动 strict
    st = pe.classify_pit_status(data_as_of="2026-12-15", first_observed_at="2026-12-15T14:00:00",
                                vendor_published_at="2026-12-15T15:10:00", fetched_at="2026-12-15T15:12:00",
                                prediction_cutoff="2026-12-15T15:20:00", feature_available_at="2026-12-15T15:05:00",
                                has_trusted_publish_time=False, local_hash_verified=True)
    assert st == pe.PIT_FORWARD
    st2 = pe.classify_pit_status(data_as_of="2026-12-15", first_observed_at="2026-12-15T14:00:00",
                                 vendor_published_at="2026-12-15T15:10:00", fetched_at="2026-12-15T15:12:00",
                                 prediction_cutoff="2026-12-15T15:20:00", feature_available_at="2026-12-15T15:05:00",
                                 has_trusted_publish_time=True, local_hash_verified=True)
    assert st2 == pe.PIT_STRICT


def _mk_event(**over):
    base = dict(symbol="600000", horizon="T+1",
                prediction_started_at="2026-12-15T15:06:00", prediction_completed_at="2026-12-15T15:06:05",
                feature_available_at="2026-12-15T15:05:00", input_data_snapshot_id="ds1",
                feature_snapshot_id="fs1", model_name="statistical_mc", model_version="v1", feature_version="f1",
                source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-15T15:04:00",
                trusted_publish_time=True, data_as_of="2026-12-15", first_observed_at="2026-12-15T15:05:00",
                data_fetched_at="2026-12-15T15:05:00", prediction_cutoff="2026-12-15T15:20:00",
                local_hash_verified=True)
    base.update(over)
    return pe.create_prediction_event(**base)


def test_08_feature_after_start_rejected(fresh_db):
    with pytest.raises(pe.PredictionEventError):
        _mk_event(feature_available_at="2026-12-15T15:10:00")  # > started 15:06


def test_09_complete_before_start_rejected(fresh_db):
    with pytest.raises(pe.PredictionEventError):
        _mk_event(prediction_completed_at="2026-12-15T15:05:59")  # < started 15:06


def test_10_missing_input_snapshot_rejected(fresh_db):
    with pytest.raises(pe.PredictionEventError):
        _mk_event(input_data_snapshot_id="")


def test_10b_valid_event_roundtrip_and_read(fresh_db):
    e = _mk_event()
    got = pe.get_prediction_event(e["prediction_event_id"])
    assert got["symbol"] == "600000" and got["pit_status"] == pe.PIT_STRICT
    ok, issues = pe.validate_event_for_formal(got)
    assert ok and not issues


def test_10c_require_event_gates_formal(fresh_db):
    # 无事件但要求绑定 → OK 降级 INSUFFICIENT
    dec = _dec({"T+1": H()}, persist=False, require_prediction_event=True)
    assert dec["status"] != schemas.DECISION_OK
    assert dec["horizon_results"]["T+1"]["status"] == schemas.DECISION_INSUFFICIENT
    # 绑定有效 strict 事件 → OK
    e = _mk_event()
    dec2 = _dec({"T+1": H()}, persist=False, require_prediction_event=True, prediction_event=e)
    assert dec2["status"] == schemas.DECISION_OK
    assert dec2["prediction_event_id"] == e["prediction_event_id"]


# ================= P0-04 持久化可靠性 =================
def test_11_persistence_failure_status(fresh_db, monkeypatch):
    def _boom(rec):
        raise RuntimeError("db write failed")
    monkeypatch.setattr(decision_repository, "save_decision", _boom)
    dec = _dec({"T+1": H()}, persist=True)
    assert dec["persistence_status"] == "PERSISTENCE_FAILED"
    assert dec["decision_ids"] == []
    assert dec.get("persistence_warning")  # 正式 OK 不得显示完整成功


def test_12_partial_persistence_not_persisted(fresh_db, monkeypatch):
    orig = decision_repository.save_decision

    def _maybe(rec):
        if rec.get("horizon") == "T+3":
            raise RuntimeError("t+3 write failed")
        return orig(rec)
    monkeypatch.setattr(decision_repository, "save_decision", _maybe)
    dec = _dec({"T+1": H(), "T+3": H(hd=3, target_date="2026-12-19")}, persist=True)
    assert dec["persistence_status"] == "PERSISTENCE_PARTIAL"
    assert dec["persistence_status"] != "PERSISTED"
    assert len(dec["decision_ids"]) == 1


def test_13_history_not_overwritten(fresh_db):
    _dec({"T+1": H()})
    _dec({"T+1": H(p50=10.4)})
    rows = dr.list_decisions("600000")
    assert len(rows) >= 2
    # 每条 decision_id 唯一
    assert len({r["decision_id"] for r in rows}) == len(rows)


def test_14_versions_traceable(fresh_db):
    dec = _dec({"T+1": H()})
    rec = dr.get_decision(dec["decision_ids"][0])
    assert rec["formula_version"] == "decision_engine_v1"
    assert rec["cost_version"] == _cfg().version
    assert rec["calculation_trace_json"]


# ================= P1 成本/敏感度/卖出约束 =================
def test_15_pnl_deducts_full_cost(fresh_db):
    dec = _dec({"T+1": H(p50=10.3)}, persist=False)
    buy = dec["horizon_results"]["T+1"]["buy"]; sell = dec["horizon_results"]["T+1"]["sell"]
    bh = buy["buy_high"]; pnl = sell["scenario_pnl"]["p50"]
    gross = pnl["terminal_price"] / bh - 1.0
    assert pnl["net_return"] < gross          # 净收益 < 毛收益（扣除双边佣金/印花/过户/滑点）
    assert pnl["net_pnl"] < (pnl["terminal_price"] - bh) * buy["order_shares"]


def test_16_tick_sensitivity_monotonic(fresh_db):
    dec = _dec({"T+1": H()}, persist=False)
    ps = dec["horizon_results"]["T+1"]["buy"]["price_sensitivity"]
    assert ps and len(ps["points"]) == 4
    pts = {p["label"]: p["net_return"] for p in ps["points"]}
    assert pts["+1tick"] < pts["buy_high"]      # 买入价提高一 tick → 净收益下降
    assert pts["+2%"] <= pts["+1%"]


def test_17_constraints_covered(fresh_db):
    from app.prediction.decision import formulas as F
    assert F.round_lot(150, 100) == 100         # 整手
    dec = _dec({"T+1": H()}, board="main", st=True, mr=_mr("main", "ST"), persist=False)
    assert dec["horizon_results"]["T+1"]["buy"]["price_limit_info"]["limit_pct"] == 0.05  # ST 5%
    sell = _dec({"T+1": H()}, persist=False)["horizon_results"]["T+1"]["sell"]
    assert sell["risk_notes"]["t_plus_1"]          # T+1 提示
    assert sell["risk_notes"]["limit_move_unfillable"]


def test_18_same_day_tp_sl_conservative(fresh_db):
    sell = _dec({"T+1": H()}, persist=False)["horizon_results"]["T+1"]["sell"]
    assert sell["conservative_fill_order"] == "stop_loss_before_take_profit_on_same_day"


def test_19_sim_vs_real_isolation(fresh_db):
    # persist=False：不写库；与真实库隔离（临时 DB）
    dec = _dec({"T+1": H()}, persist=False)
    assert dec["persistence_status"] == "COMPUTED_NOT_PERSISTED"
    assert dec.get("decision_ids") is None
    assert dr.list_decisions("600000") == []


def test_20_api_to_db_to_history_end_to_end(fresh_db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction.decision import decision_api
    app = FastAPI(); app.include_router(decision_api.router)
    c = TestClient(app)
    cfg = _cfg()
    body = {"symbol": "600000", "base_time": "2026-12-16T15:06:00+08:00", "current_price": 10.0,
            "horizons": {"T+1": H()},
            "cost_config": {"cost_status": "broker_verified"},
            "cost_evidence": {"broker_or_account_source": "b", "commission_rate": cfg.commission_rate,
                              "commission_min": cfg.commission_min, "stamp_tax_rate": cfg.stamp_tax_rate,
                              "transfer_fee_rate": cfg.transfer_fee_rate, "buy_slippage_rate": cfg.buy_slippage_rate,
                              "sell_slippage_rate": cfg.sell_slippage_rate, "config_version": cfg.version,
                              "effective_date": cfg.effective_date, "confirmed_status": "broker_verified"},
            "market_rule_evidence": {"exchange": "SSE", "board": "main", "security_type": "stock",
                                     "price_limit_rule_version": "v1", "effective_date": "2026-01-01",
                                     "data_source": "test"},
            "prediction_event": _api_event(), "risk_params": RP, "capital": 100000, "board": "main", "prev_close": 10.0, "persist": True}
    r = c.post("/api/prediction/decision/full", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["ok"] is True and j["decision"]["status"] == schemas.DECISION_OK
    assert j["decision"]["persistence_status"] == "PERSISTED"
    did = j["decision"]["decision_ids"][0]
    assert c.get("/api/prediction/decision/%s" % did).json()["decision"]["symbol"] == "600000"
    assert c.get("/api/prediction/decision/history?symbol=600000").json()["count"] >= 1


def _api_event(horizon="T+1"):
    """API 端到端测试用：真正 Strict PIT 的预测事件（证据可被 validate 重算为 strict）。"""
    import json as _j
    return {"prediction_event_id": "pe-apitest", "symbol": "600000", "horizon": horizon,
            "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
            "model_version": "v1", "feature_version": "f1",
            "feature_available_at": "2026-12-16T15:00:00", "prediction_started_at": "2026-12-16T15:06:00",
            "prediction_completed_at": "2026-12-16T15:06:05", "pit_status": "strict_pit_pass",
            "pit_evidence_json": _j.dumps({"data_as_of": "2026-12-16", "first_observed_at": "2026-12-16T15:00:00",
                "vendor_published_at": "2026-12-16T14:50:00", "fetched_at": "2026-12-16T15:00:00",
                "prediction_cutoff": "2026-12-16T16:00:00", "feature_available_at": "2026-12-16T15:00:00",
                "source_record_id": "rec1", "trusted_publish_time": True, "local_hash_verified": True})}
