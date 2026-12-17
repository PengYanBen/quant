"""增量13 买卖决策引擎回归测试。

诚实原则：全部使用隔离临时 DB + 明确标注的 fixture/合成数据；不冒充真实行情/Vendor Vintage。
覆盖：多周期选择、分位校验、证据缺失 BLOCKED、MAE 真实纳入、P10 风控、成本影响、整手/资金、
涨跌停/ST、卖出净收益/保本、决策快照持久化与历史不覆盖、API→DB 端到端。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction.decision import (decision_service as ds, decision_repository as dr,
                                     horizon_selector as hs, risk_analyzer as ra,
                                     decision_builder as db_, schemas)
from app.prediction.decision.formulas import (TradingCostConfig, TradingCostEvidence, MarketRuleEvidence)


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    dr._inited.discard(db)
    dr.init_decision_tables()
    yield tmp_path
    dr._inited.discard(db)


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


def H(p10=9.7, p25=9.85, p50=10.3, p75=10.5, p90=10.7, mae=0.03, mfe=0.06, cal="split_conformal_oos_validated",
      pit="strict_pit_pass", model="v1", hd=1, **over):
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


def _dec(h, cfg=None, ce=None, mr=None, rp=None, capital=100000, price=10.0, prev=10.0, board="main", st=False, persist=True):
    cfg = cfg or _cfg()
    return ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", price, h,
                                    cost_cfg=cfg, cost_evidence=ce or _ce(cfg), market_rule_evidence=mr or _mr(board, "st" if st else ""),
                                    risk_params=rp or RP, capital=capital, board=board, is_st=st,
                                    prev_close=prev, persist=persist)


# ---- 1 多周期选择正确性（非单纯 P50 最高）----
def test_horizon_selector_not_plain_max_return(fresh_db):
    hr = {"T+1": {"buy_status": "READY", "net_return": 0.30, "net_rr": 0.5, "bearish_net": -0.20, "reliability": 100, "status": schemas.DECISION_OK},
          "T+3": {"buy_status": "READY", "net_return": 0.20, "net_rr": 2.0, "bearish_net": -0.03, "reliability": 100, "status": schemas.DECISION_OK}}
    sel = hs.select(hr)
    # T+1 收益最高但风险收益比低+悲观损失大 → 应选 T+3
    assert sel["recommended"] == "T+3"
    assert sel["ranking"][0]["horizon"] == "T+3"


# ---- 2/3 分位顺序错误拒绝 ----
def test_quantile_order_invalid_rejected(fresh_db):
    h = {"T+1": H(p10=10.9, p25=9.85, p50=10.3)}   # p10>p50 乱序
    dec = _dec(h)
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    assert any("quantile_order" in str(x) for x in dec["horizon_results"]["T+1"]["validation_reasons"])


# ---- 4 模型缺失 BLOCKED/INSUFFICIENT ----
def test_model_version_missing_insufficient(fresh_db):
    dec = _dec({"T+1": H(model=None)})
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    assert any("model_version" in x for x in dec["horizon_results"]["T+1"]["validation_reasons"])


# ---- 5 未校准不允许正式推荐 ----
def test_uncalibrated_not_ok(fresh_db):
    dec = _dec({"T+1": H(cal="not_calibrated")})
    assert dec["status"] != schemas.DECISION_OK
    assert any("calibration" in x for x in dec["horizon_results"]["T+1"]["validation_reasons"])


# ---- 6 MAE 缺失不使用 0 冒充 ----
def test_mae_missing_not_zero(fresh_db):
    dec = _dec({"T+1": H(mae=None)})
    assert dec["status"] == schemas.DECISION_INSUFFICIENT
    risk = dec["horizon_results"]["T+1"]["risk"]
    assert risk["mae"] is None and "mae_evidence_missing" in risk["reasons"]


# ---- 7 MAE 不同买入价/止损变化 ----
def test_mae_changes_buy_and_stop(fresh_db):
    # 显式小波动率，使真实持有期 MAE 成为止损主导因素（验证 MAE 真正纳入止损，而非被 0 忽略）
    rp = dict(RP); rp["volatility"] = 0.01; rp["min_stop_dist"] = 0.01
    d_lo = _dec({"T+1": H(mae=0.02)}, rp=rp, persist=False)["horizon_results"]["T+1"]["buy"]
    d_hi = _dec({"T+1": H(mae=0.08)}, rp=rp, persist=False)["horizon_results"]["T+1"]["buy"]
    stop_lo = d_lo.get("stop_ref"); stop_hi = d_hi.get("stop_ref")
    assert (stop_lo != stop_hi) or (d_hi.get("feasible") is False)
    if stop_lo is not None and stop_hi is not None:
        assert stop_hi <= stop_lo + 1e-6   # 更高 MAE → 止损更远（不更高）


# ---- 8 P50 达标但 P10 风险超限 → NA 拒绝推荐 ----
def test_p10_risk_exceeds_max_loss_na(fresh_db):
    # p10 远低于买入价 → 悲观情景亏损大；max_acceptable_loss_ratio 很小
    rp = dict(RP); rp["max_acceptable_loss_ratio"] = 0.03
    dec = _dec({"T+1": H(p10=8.0, p25=8.6, p50=10.3, p75=10.5, p90=10.7)}, rp=rp, persist=False)
    assert dec["horizon_results"]["T+1"]["buy"]["p10_risk_ok"] is False
    assert dec["status"] == schemas.DECISION_NA


# ---- 9 交易成本变化 → 买入上限变化 ----
def test_cost_change_affects_buy_high(fresh_db):
    cfg1 = _cfg(); ce1 = _ce(cfg1)
    cfg2 = TradingCostConfig(cost_status="broker_verified", commission_rate=0.003, commission_min=5.0,
                             stamp_tax_rate=0.001, transfer_fee_rate=0.00002,
                             buy_slippage_rate=0.002, sell_slippage_rate=0.002)
    ce2 = _ce(cfg2)
    b1 = _dec({"T+1": H()}, cfg=cfg1, ce=ce1, persist=False)["horizon_results"]["T+1"]["buy"]
    b2 = _dec({"T+1": H()}, cfg=cfg2, ce=ce2, persist=False)["horizon_results"]["T+1"]["buy"]
    assert b1.get("buy_high") is not None
    # 高成本 → 买入上限不高于低成本（或高成本无解）
    assert (b2.get("buy_high") is None) or (b2["buy_high"] <= b1["buy_high"] + 1e-6)


# ---- 10 资金不足整手 → 无解 ----
def test_capital_too_small_no_whole_lot(fresh_db):
    dec = _dec({"T+1": H()}, capital=500, persist=False)   # 500 元买不起 100 股(~900)
    assert dec["horizon_results"]["T+1"]["buy"]["feasible"] is False
    assert dec["status"] != schemas.DECISION_OK


# ---- 11 ST 涨跌停更严 → 买入带收窄 ----
def test_st_tighter_price_limit(fresh_db):
    dec = _dec({"T+1": H()}, board="main", st=True, mr=_mr("main", "ST"), persist=False)
    pl = dec["horizon_results"]["T+1"]["buy"].get("price_limit_info") or {}
    assert pl.get("limit_pct") == 0.05   # 主板 ST 5%


# ---- 14 卖出净利润计算正确 ----
def test_sell_net_profit(fresh_db):
    dec = _dec({"T+1": H(p50=10.3)}, persist=False)
    sell = dec["horizon_results"]["T+1"]["sell"]
    pnl = sell["scenario_pnl"]["p50"]
    # 卖出价 10.3 > 买入价 → 净利润 > 0
    assert pnl["net_pnl"] is not None and pnl["net_pnl"] > 0


# ---- 15 保本价计算（覆盖双边成本，> 买入价）----
def test_breakeven_price(fresh_db):
    dec = _dec({"T+1": H()}, persist=False)
    buy = dec["horizon_results"]["T+1"]["buy"]
    sell = dec["horizon_results"]["T+1"]["sell"]
    assert sell["breakeven_sell_price"] is not None
    assert sell["breakeven_sell_price"] >= buy["buy_high"] - 1e-6


# ---- 17 决策快照保存与读取 ----
def test_decision_snapshot_persist(fresh_db):
    dec = _dec({"T+1": H()})
    ids = dec["decision_ids"]
    assert ids
    rec = dr.get_decision(ids[0])
    assert rec["symbol"] == "600000" and rec["decision_status"] == schemas.DECISION_OK
    assert rec["buy_range_high"] is not None and rec["formula_version"] == schemas.FORMULA_VERSION


# ---- 18 历史决策不被覆盖 ----
def test_history_not_overwritten(fresh_db):
    _dec({"T+1": H()})
    _dec({"T+1": H(p50=10.4)})
    rows = dr.list_decisions("600000")
    assert len(rows) >= 2


# ---- 19 公式版本可追溯 ----
def test_formula_version_traceable(fresh_db):
    dec = _dec({"T+1": H()})
    rec = dr.get_decision(dec["decision_ids"][0])
    assert rec["formula_version"] == "decision_engine_v1"
    assert rec["calculation_trace_json"]   # 保留计算中间结果


# ---- 20 缺数据 → 返回 BLOCKED/INSUFFICIENT（不抛异常）----
def test_missing_input_blocked(fresh_db):
    dec = ds.compute_full_decision("600000", "2026-12-16T15:06:00+08:00", 10.0, {}, persist=False)
    assert dec["status"] in (schemas.DECISION_BLOCKED, schemas.DECISION_INSUFFICIENT)


# ---- 21 非 strict PIT → 无正式推荐 ----
def test_non_strict_pit_no_formal(fresh_db):
    dec = _dec({"T+1": H(pit="forward_observed")})
    assert dec["status"] != schemas.DECISION_OK


# ---- 23 不同周期隔离 ----
def test_horizon_isolation(fresh_db):
    h = {"T+1": H(p50=10.3), "T+3": H(p50=11.0, hd=3, target_date="2026-12-19")}
    dec = _dec(h, persist=False)
    assert set(dec["horizon_results"].keys()) == {"T+1", "T+3"}
    assert dec["horizon_results"]["T+1"]["quantiles"]["p50"] == 10.3
    assert dec["horizon_results"]["T+3"]["quantiles"]["p50"] == 11.0


# ---- 24 API → DB 端到端 ----
def test_api_full_end_to_end(fresh_db):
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
                                     "price_limit_rule_version": "v1", "effective_date": "2026-01-01", "data_source": "test"},
            "prediction_event": _api_event(), "risk_params": RP, "capital": 100000, "board": "main", "prev_close": 10.0, "persist": True}
    r = c.post("/api/prediction/decision/full", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["ok"] is True and j["decision"]["status"] == schemas.DECISION_OK
    did = j["decision"]["decision_ids"][0]
    # 再查快照
    r2 = c.get("/api/prediction/decision/%s" % did)
    assert r2.json()["decision"]["symbol"] == "600000"
    r3 = c.get("/api/prediction/decision/history?symbol=600000")
    assert r3.json()["count"] >= 1


def test_api_missing_body_blocked(fresh_db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction.decision import decision_api
    app = FastAPI(); app.include_router(decision_api.router)
    c = TestClient(app)
    r = c.post("/api/prediction/decision/full", json={"symbol": "600000"})
    assert r.status_code == 200
    assert r.json()["decision_status"] == schemas.DECISION_BLOCKED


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
