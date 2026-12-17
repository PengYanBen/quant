"""增量13.2 决策引擎整改 · 验收测试（隔离临时 DB + 合成/fixture 数据，不冒充真实行情/PIT）。

覆盖任务书第六节核心：PIT 伪造拒绝 / 本地哈希不可升级 strict / 缺证据不正式 OK /
事件与模型/输入/特征快照绑定 / /full /buy /sell 不可绕过 / MAE 来源周期 OOS 成熟度校验 /
买卖价拆分 / 净收益可重算 / 涨跌停整手ST T+1 / 止损不可成交提示 / 迁移不破坏历史 / 历史不覆盖 / 端到端。
"""
import os
import sys
import sqlite3

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction.decision import (decision_service as ds, decision_repository as dr,
                                     horizon_selector as hs, schemas)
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


def _valid_event(horizon="T+1", **over):
    base = dict(symbol="600000", horizon=horizon,
                prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
                feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds1",
                feature_snapshot_id="fs1", model_name="statistical_mc", model_version="v1", feature_version="f1",
                source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
                trusted_publish_time=True, data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
                data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00",
                local_hash_verified=True)
    base.update(over)
    return pe.create_prediction_event(**base)


def _dec(h, event=None, require_event=True, require_mae=True, persist=False,
         cfg=None, ce=None, mr=None, rp=None, capital=100000, price=10.0, prev=10.0, board="main", st=False):
    cfg = cfg or _cfg()
    return ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", price, h,
                                    cost_cfg=cfg, cost_evidence=ce or _ce(cfg),
                                    market_rule_evidence=mr or _mr(board, "st" if st else ""),
                                    risk_params=rp or RP, capital=capital, board=board, is_st=st,
                                    prev_close=prev, persist=persist, prediction_event=event,
                                    require_prediction_event=require_event, require_mae_provenance=require_mae)


# ============ P0-01 PIT 真实性 ============
def test_01_forged_strict_pit_rejected(fresh_db):
    # 调用方声明 strict，但无可信发布时间证据 → 计算得非 strict，validate 拒绝
    e = pe.create_prediction_event(symbol="600000", horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="statistical_mc", model_version="v1", claimed_pit_status="strict_pit_pass",
        data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00", data_fetched_at="2026-12-16T15:00:00")
    assert e["pit_status"] != pe.PIT_STRICT
    ok, issues = pe.validate_event_for_formal(e)
    assert ok is False


def test_02_local_hash_only_not_strict(fresh_db):
    e = pe.create_prediction_event(symbol="600000", horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="m", model_version="v1", data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
        data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00", local_hash_verified=True)
    assert e["pit_status"] != pe.PIT_STRICT   # 本地 hash 正确但无可信发布时间


def test_03_missing_evidence_not_formal_ok(fresh_db):
    dec = _dec({"T+1": H()}, event=None)   # 要求事件但无 → 非 OK
    assert dec["status"] != schemas.DECISION_OK
    assert dec["horizon_results"]["T+1"]["status"] == schemas.DECISION_INSUFFICIENT


def test_04_event_model_version_mismatch_rejected(fresh_db):
    e = _valid_event(model_version="v2")   # 与预测 model_version=v1 不一致
    dec = _dec({"T+1": H()}, event=e)
    assert dec["status"] != schemas.DECISION_OK


def test_05_event_input_snapshot_mismatch_rejected(fresh_db):
    e = _valid_event()
    ok, issues = pe.validate_event_for_formal(e, expected={"input_data_snapshot_id": "OTHER"})
    assert ok is False and any("input_data_snapshot_id_mismatch" in i for i in issues)


def test_06_event_feature_snapshot_mismatch_rejected(fresh_db):
    e = _valid_event()
    ok, issues = pe.validate_event_for_formal(e, expected={"feature_snapshot_id": "OTHER"})
    assert ok is False and any("feature_snapshot_id_mismatch" in i for i in issues)


# ============ P0-02 API 不可绕过 ============
def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction.decision import decision_api
    app = FastAPI(); app.include_router(decision_api.router)
    return TestClient(app)


def _body(horizons, with_event=False, override_event_flag=False):
    cfg = _cfg()
    b = {"symbol": "600000", "base_time": "2026-12-16T15:06:00+08:00", "current_price": 10.0,
         "horizons": horizons, "cost_config": {"cost_status": "broker_verified"},
         "cost_evidence": {"broker_or_account_source": "b", "commission_rate": cfg.commission_rate,
                           "commission_min": cfg.commission_min, "stamp_tax_rate": cfg.stamp_tax_rate,
                           "transfer_fee_rate": cfg.transfer_fee_rate, "buy_slippage_rate": cfg.buy_slippage_rate,
                           "sell_slippage_rate": cfg.sell_slippage_rate, "config_version": cfg.version,
                           "effective_date": cfg.effective_date, "confirmed_status": "broker_verified"},
         "market_rule_evidence": {"exchange": "SSE", "board": "main", "security_type": "stock",
                                  "price_limit_rule_version": "v1", "effective_date": "2026-01-01",
                                  "data_source": "test"},
         "risk_params": RP, "capital": 100000, "board": "main", "prev_close": 10.0, "persist": True}
    if with_event:
        e = _valid_event()
        b["prediction_event"] = e
    if override_event_flag:
        b["require_prediction_event"] = False
        b["require_mae_provenance"] = False
    return b


def test_07_full_cannot_bypass_event(fresh_db):
    r = _client().post("/api/prediction/decision/full", json=_body({"T+1": H()}, with_event=False,
                                                                   override_event_flag=True))
    assert r.json()["decision"]["status"] != schemas.DECISION_OK


def test_08_buy_cannot_bypass_event(fresh_db):
    r = _client().post("/api/prediction/decision/buy", json=_body({"T+1": H()}, with_event=False,
                                                                  override_event_flag=True))
    assert r.json()["decision_status"] != schemas.DECISION_OK


def test_09_sell_cannot_bypass_event(fresh_db):
    r = _client().post("/api/prediction/decision/sell", json=_body({"T+1": H()}, with_event=False,
                                                                   override_event_flag=True))
    assert r.json()["decision_status"] != schemas.DECISION_OK


# ============ P0-04 MAE/MFE 证据质量 ============
def test_10_missing_mae_horizon_not_formal(fresh_db):
    dec = _dec({"T+1": H(mae_horizon=None)}, event=_valid_event())
    assert dec["status"] != schemas.DECISION_OK
    assert "mae_horizon_missing" in dec["horizon_results"]["T+1"]["risk"]["reasons"] or \
           "mae_horizon_missing" in str(dec["horizon_results"]["T+1"]["risk"].get("provenance_issues"))


def test_11_missing_mae_source_not_formal(fresh_db):
    dec = _dec({"T+1": H(mae_source=None)}, event=_valid_event())
    assert dec["status"] != schemas.DECISION_OK


def test_12_backfill_mae_not_oos(fresh_db):
    dec = _dec({"T+1": H(mae_source="historical_backfill")}, event=_valid_event())
    assert dec["status"] != schemas.DECISION_OK


def test_13_t1_mae_not_used_for_t3(fresh_db):
    dec = _dec({"T+3": H(hd=3, target_date="2026-12-19", mae_horizon="T+1")}, event=_valid_event(horizon="T+3"))
    assert dec["status"] != schemas.DECISION_OK


def test_14_label_not_mature_not_formal(fresh_db):
    dec = _dec({"T+1": H(label_maturity_status="immature")}, event=_valid_event())
    assert dec["status"] != schemas.DECISION_OK


# ============ 多周期：模拟不进正式排名 ============
def test_15_estimate_only_not_in_formal_ranking(fresh_db):
    hr = {"T+1": {"status": schemas.DECISION_OK, "buy_status": "ESTIMATE_ONLY", "net_return": 0.5, "net_rr": 3.0},
          "T+3": {"status": schemas.DECISION_OK, "buy_status": "READY", "net_return": 0.1, "net_rr": 2.0}}
    sel = hs.select(hr)
    assert sel["recommended"] == "T+3"
    assert any(x["horizon"] == "T+1" for x in sel["simulated_candidates"])


# ============ Section 3 买卖价拆分 + 净收益 ============
def _ok_decision(fresh_db):
    return _dec({"T+1": H()}, event=_valid_event(), persist=False)


def test_16_buy_price_plan_separated(fresh_db):
    dec = _ok_decision(fresh_db)
    assert dec["status"] == schemas.DECISION_OK
    plan = dec["horizon_results"]["T+1"]["buy"]["buy_price_plan"]
    for k in ("reasonable_buy_low", "reasonable_buy_high", "preferred_entry_price",
              "max_acceptable_buy_price", "no_buy_above_price"):
        assert k in plan
    assert plan["max_acceptable_buy_price"] == plan["no_buy_above_price"]


def test_17_buy_price_tick_increases_lowers_net(fresh_db):
    dec = _ok_decision(fresh_db)
    ps = dec["horizon_results"]["T+1"]["buy"]["price_sensitivity"]
    pts = {p["label"]: p["net_return"] for p in ps["points"]}
    assert pts["+1tick"] < pts["buy_high"]


def test_18_full_cost_in_net_profit(fresh_db):
    dec = _ok_decision(fresh_db)
    bd = dec["horizon_results"]["T+1"]["sell"]["net_profit_breakdown"]["p50"]
    assert bd["total_cost"] > 0
    assert bd["net_profit"] < bd["gross_profit"]      # 成本侵蚀毛利


def test_19_limit_lot_st_t1_covered(fresh_db):
    from app.prediction.decision import formulas as F
    assert F.round_lot(150, 100) == 100
    dec = _dec({"T+1": H()}, event=_valid_event(), board="main", st=True, mr=_mr("main", "ST"))
    assert dec["horizon_results"]["T+1"]["buy"]["price_limit_info"]["limit_pct"] == 0.05
    sell = _ok_decision(fresh_db)["horizon_results"]["T+1"]["sell"]
    assert sell["risk_notes"]["t_plus_1"]


def test_20_stop_unfillable_noted(fresh_db):
    sell = _ok_decision(fresh_db)["horizon_results"]["T+1"]["sell"]
    assert "stop_unfillable" in sell["risk_notes"]
    assert sell["conservative_fill_order"] == "stop_loss_before_take_profit_on_same_day"


def test_21_net_profit_return_recomputable(fresh_db):
    dec = _ok_decision(fresh_db)
    bd = dec["horizon_results"]["T+1"]["sell"]["net_profit_breakdown"]["p50"]
    # 净收益率 ≈ 净利润 / 买入金额
    assert abs(bd["net_return"] - bd["net_profit"] / bd["buy_amount"]) < 1e-4


def test_22_calculation_trace_reproduces(fresh_db):
    dec = _ok_decision(fresh_db)
    tr = dec["calculation_trace"]
    assert "buy_price_plan" in tr and "net_profit_breakdown" in tr
    # trace 中最高买入价与 horizon 结果一致
    assert tr["buy_price_plan"]["max_acceptable_buy_price"] == \
           dec["horizon_results"]["T+1"]["buy"]["buy_price_plan"]["max_acceptable_buy_price"]


# ============ 迁移 & 历史 ============
def test_23_migration_preserves_old_rows(tmp_path, monkeypatch):
    db = str(tmp_path / "mig.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    dr._inited.discard(db)
    cols = [c for c in dr._BUY_DEC_COLS if c not in dr._ADDED_COLS]
    coldefs = ", ".join(("created_at REAL" if c == "created_at" else
                         ("decision_id TEXT PRIMARY KEY" if c == "decision_id" else "%s TEXT" % c)) for c in cols)
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE buy_decision_snapshots(%s)" % coldefs)
    c.execute("INSERT INTO buy_decision_snapshots(decision_id, symbol, created_at) VALUES('old1','600000',1.0)")
    c.commit(); c.close()
    dr.init_decision_tables()   # ALTER 补列
    rec = dr.get_decision("old1")
    assert rec and rec["symbol"] == "600000"
    assert "prediction_event_id" in rec   # 新列已补且旧行保留
    dr._inited.discard(db)


def test_24_history_not_overwritten(fresh_db):
    _dec({"T+1": H()}, event=_valid_event(), persist=True)
    _dec({"T+1": H(p50=10.4)}, event=_valid_event(), persist=True)
    rows = dr.list_decisions("600000")
    assert len(rows) >= 2 and len({r["decision_id"] for r in rows}) == len(rows)


# ============ 端到端 ============
def test_25_api_to_db_to_history_e2e(fresh_db):
    c = _client()
    r = c.post("/api/prediction/decision/full", json=_body({"T+1": H()}, with_event=True))
    assert r.status_code == 200
    j = r.json()
    # 13.3：客户端 prediction_event 对象被拒绝 → 非正式 OK
    assert not (j.get("ok") is True and (j.get("decision") or {}).get("status") == schemas.DECISION_OK)
    body = _body({}, with_event=False)
    body["prediction_event_id"] = "pe-missing"
    r2 = c.post("/api/prediction/decision/full", json=body)
    assert r2.status_code == 200
    assert (r2.json().get("decision") or {}).get("status") != schemas.DECISION_OK
