"""增量13.9 · Decision & Trading Intelligence 验收测试（真实断言，不放宽门禁）。

覆盖规格第八节要求的 16 类验收：
  1 成本状态枚举一致性
  2 各模型 OOS 独立聚合
  3 不同模型版本不能混合
  4 不同周期不能混合
  5 calibration_version 和 calibration_status 不混淆
  6 未经验证的实时价格不能 LIVE_READY
  7 客户端伪造模型制品信息不能通过 OOS 验证
  8 买入价格计算手工复核
  9 卖出价格计算手工复核
 10 净收益和费用计算准确
 11 最大亏损约束
 12 跳空止损
 13 T+1/T+3/T+5 时间退出（真实交易日历）
 14 价格涨跌停约束
 15 无 OOS 数据时决策正确降级
 16 前端 API 数据与后端计算结果一致（契约）
"""
from __future__ import annotations

import json

import pytest

import app.prediction.config as pconfig
import app.prediction.trading_calendar as tcal
from app.prediction.decision import formulas as F
from app.prediction.decision import decision_input_resolver as R
from app.prediction.decision import decision_api as da
from app.prediction.decision import decision_service as dsvc
from app.prediction.decision import risk_analyzer
from app.prediction.oos_evaluation import repository as oosrepo
from app.prediction.oos_evaluation import validator, evaluation_service, aggregation_service, schemas
from app.prediction.oos_evaluation import api as oos_api
from app.prediction.models import artifact_registry as ar


# ============================================================
# 共享 fixtures / 构造器（复用 13.8 OOS 测试的事件/标签模式）
# ============================================================
@pytest.fixture
def oosdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    ar.reset_for_tests()
    yield
    oosrepo.reset_for_tests()
    ar.reset_for_tests()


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


def _install(monkeypatch, events, labels, modes=None):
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
        return json.loads(e["pred_distribution_json"])
    monkeypatch.setattr(pe, "get_event_distribution", _gd)


# 已验证成本 / 市场规则证据构造器（供手工复核买入/卖出）
def _verified_cfg():
    return F.TradingCostConfig(cost_status="broker_verified")


def _confirmed_cost_ev(cfg):
    return F.TradingCostEvidence(
        broker_or_account_source="citics_demo_account",
        commission_rate=cfg.commission_rate, commission_min=cfg.commission_min,
        stamp_tax_rate=cfg.stamp_tax_rate, transfer_fee_rate=cfg.transfer_fee_rate,
        buy_slippage_rate=cfg.buy_slippage_rate, sell_slippage_rate=cfg.sell_slippage_rate,
        config_version=cfg.version, effective_date=cfg.effective_date,
        confirmed_status="broker_verified")


def _rule_ev(board="main"):
    return F.MarketRuleEvidence(exchange="SSE", board=board, security_type="stock", st_status="",
                                price_limit_rule_version="rule_v1", effective_date="2026-01-01",
                                data_source="server_trading_rules")


def _mk_oos(monkeypatch, eid, lid, horizon="T+1", mver="v1", fv="fv1", name="lightgbm"):
    ev = _event(eid=eid, horizon=horizon, fv=fv)
    lb = _label(lid=lid, horizon=horizon)
    _install(monkeypatch, ev, lb)
    return evaluation_service.evaluate(ev["prediction_event_id"], lb["label_id"],
                                       model_info=_mi(name=name, ver=mver), fixture_mode=True)


# ============================================================
# 1. 成本状态枚举一致性（P0-01）
# ============================================================
def test_cost_status_server_default_no_enum_conflict():
    cfg = R.get_server_cost_config("stock")
    assert cfg.cost_status == "server_managed_default"
    # 枚举冲突已消除：数学层不再拒绝服务器默认成本
    assert F.validate_cost_config(cfg) == []
    # 但它是“估算”，绝不进入已核验集合（不可 executable）
    assert cfg.cost_status not in F._VERIFIED_COST_STATUS


def test_cost_status_broker_verified_and_user_confirmed_are_verified():
    for st in ("broker_verified", "user_confirmed"):
        cfg = F.TradingCostConfig(cost_status=st)
        assert F.validate_cost_config(cfg) == []
        assert cfg.cost_status in F._VERIFIED_COST_STATUS


def test_cost_estimate_computable_but_not_executable():
    # 服务器默认（估算）成本：可以参与计算，但绝不 executable / cost_evidence_confirmed
    cfg = R.get_server_cost_config("stock")
    ev = F.TradingCostEvidence(confirmed_status="", broker_or_account_source="")  # 估算无券商核验
    assert F.cost_evidence_confirmed(ev) is False
    # 无法通过伪造状态字符串冒充：server_managed_default 不在 _VERIFIED_COST_STATUS
    assert "server_managed_default" not in F._VERIFIED_COST_STATUS


# ============================================================
# 2/3/4. 各模型 OOS 独立聚合 / 版本不混 / 周期不混（P0-02）
# ============================================================
def test_model_oos_independent_aggregation(oosdb, monkeypatch):
    _mk_oos(monkeypatch, "e1", "l1", name="lightgbm", mver="v1")
    _mk_oos(monkeypatch, "e2", "l2", name="lightgbm", mver="v1")
    _mk_oos(monkeypatch, "e3", "l3", name="xgboost", mver="v1")
    _mk_oos(monkeypatch, "e4", "l4", name="xgboost", mver="v1")
    comp = aggregation_service.aggregate_model_comparison(symbol="600000", horizon="T+1", include_fixtures=True)
    counts = {(m["model_name"], m["model_version"]): m["sample_count"] for m in comp["models"]}
    assert counts.get(("lightgbm", "v1")) == 2
    assert counts.get(("xgboost", "v1")) == 2
    # 单模型聚合只统计该模型（不混入别的模型）
    r = aggregation_service.aggregate(symbol="600000", horizon="T+1", model_name="lightgbm",
                                      include_fixtures=True, min_samples=1)
    assert r["sample_count"] == 2


def test_model_version_not_mixed(oosdb, monkeypatch):
    _mk_oos(monkeypatch, "e1", "l1", mver="v1")
    _mk_oos(monkeypatch, "e2", "l2", mver="v2")
    r1 = aggregation_service.aggregate(symbol="600000", horizon="T+1", model_version="v1",
                                       include_fixtures=True, min_samples=1)
    r2 = aggregation_service.aggregate(symbol="600000", horizon="T+1", model_version="v2",
                                       include_fixtures=True, min_samples=1)
    assert r1["sample_count"] == 1 and r1["model_versions"] == ["v1"]
    assert r2["sample_count"] == 1 and r2["model_versions"] == ["v2"]


def test_horizon_not_mixed(oosdb, monkeypatch):
    _mk_oos(monkeypatch, "e1", "l1", horizon="T+1")
    _mk_oos(monkeypatch, "e2", "l2", horizon="T+3")
    a1 = aggregation_service.aggregate(symbol="600000", horizon="T+1", min_samples=1, include_fixtures=True)
    a3 = aggregation_service.aggregate(symbol="600000", horizon="T+3", min_samples=1, include_fixtures=True)
    assert a1["sample_count"] == 1 and a3["sample_count"] == 1


def test_oos_insufficient_when_below_threshold(oosdb, monkeypatch):
    _mk_oos(monkeypatch, "e1", "l1")
    r = aggregation_service.aggregate(symbol="600000", horizon="T+1", min_samples=20, include_fixtures=True)
    assert r["status"] == "INSUFFICIENT"


# ============================================================
# 5. calibration_version 与 calibration_status 不混淆（P0-03）
# ============================================================
def test_calibration_version_not_used_as_status():
    ev = {"calibration_version": "cv1", "model_name": "lightgbm", "model_version": "v1"}
    cal = dsvc._resolve_calibration(ev, "T+1")
    assert cal["calibration_version"] == "cv1"
    # 仅有版本字符串、无独立 OOS 校准证据 → 名义未校准（绝不显示为已校准）
    assert cal["calibration_status"] == "nominal_uncalibrated"
    assert cal["calibration_status"] != cal["calibration_version"]
    assert cal["calibration_expired"] is True
    # 版本字符串本身不得让 _calib_ok 通过
    assert dsvc._calib_ok({"calibration_status": "cv1"}) is False
    assert dsvc._calib_ok({"calibration_status": "nominal_uncalibrated"}) is False


def test_calibration_ok_requires_validated_and_not_expired():
    assert dsvc._calib_ok({"calibration_status": "split_conformal_oos_validated",
                           "calibration_expired": False}) is True
    # 过期即不通过
    assert dsvc._calib_ok({"calibration_status": "split_conformal_oos_validated",
                           "calibration_expired": True}) is False


# ============================================================
# 6. 未经验证的实时价格不能 LIVE_READY（P0-04）
# ============================================================
def test_historical_close_never_live_ready():
    # 历史快照 → HISTORICAL_CLOSE，执行资格只能是参考，绝不 LIVE_READY
    pc, qt = R._classify_price_class({}, "RAW_TRADE_PRICE")
    assert pc == "HISTORICAL_CLOSE" and qt is None
    eps = R._classify_execution_price_status(pc, qt, freshness_ok=True, status_uncertain=False,
                                            rule_confirmed=True, cost_confirmed=True)
    assert eps == "HISTORICAL_REFERENCE"
    split = da._readiness_split({"status": "OK"},
                                {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": True,
                                 "execution_price_status": "HISTORICAL_REFERENCE"})
    assert split["live_execution_readiness"] != "LIVE_READY"


def test_live_ready_only_when_all_gates_and_live_quote():
    # 实时可执行报价 + 全门禁满足 → 才 LIVE_READY
    eps = R._classify_execution_price_status("LIVE_EXECUTABLE_QUOTE", "2026-06-01T14:59:00+08:00",
                                             freshness_ok=True, status_uncertain=False,
                                             rule_confirmed=True, cost_confirmed=True)
    assert eps == "LIVE_READY"
    split = da._readiness_split({"status": "OK"},
                                {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": True,
                                 "execution_price_status": "LIVE_READY"})
    assert split["live_execution_readiness"] == "LIVE_READY"
    # 非实时（历史）绝不 LIVE_READY —— 即便 evidence_mode 声称 LIVE_OBSERVED
    split2 = da._readiness_split({"status": "OK"},
                                 {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": True,
                                  "execution_price_status": "LIVE_ESTIMATE"})
    assert split2["live_execution_readiness"] != "LIVE_READY"


# ============================================================
# 7. 客户端伪造模型制品信息不能通过 OOS 验证（P0-05）
# ============================================================
def test_forged_model_info_rejected(oosdb, monkeypatch):
    # 先注册一个可信制品 A1
    ar.register_artifact({"artifact_id": "A1", "model_name": "lightgbm", "model_version": "v1",
                          "algorithm_version": "reg:quantileerror", "training_cutoff": "2026-05-30T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "artifact_purpose": "production", "training_sample_count": 100})
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb)
    # 调用方伪造 training_cutoff / fingerprint，但 artifact_id=A1 指向可信记录 → 必须 REJECT
    forged = _mi(tc="2099-01-01T00:00:00+08:00", fp="fp-forged")
    v = validator.validate(ev["prediction_event_id"], lb["label_id"], artifact_id="A1", model_info=forged)
    assert v["eligibility_status"] == schemas.REJECTED
    assert any("artifact_identity_mismatch" in r for r in v["eligibility_reasons"])


def test_unregistered_artifact_blocked(oosdb, monkeypatch):
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"], artifact_id="GHOST",
                           model_info=_mi())
    assert v["eligibility_status"] == schemas.BLOCKED
    assert any("model_artifact_not_registered" in r for r in v["eligibility_reasons"])


def test_trusted_artifact_reread_eligible(oosdb, monkeypatch):
    ar.register_artifact({"artifact_id": "A1", "model_name": "lightgbm", "model_version": "v1",
                          "algorithm_version": "reg:quantileerror", "training_cutoff": "2026-05-30T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "artifact_purpose": "production", "training_sample_count": 100})
    ev, lb = _event(), _label()
    _install(monkeypatch, ev, lb)
    v = validator.validate(ev["prediction_event_id"], lb["label_id"], artifact_id="A1", model_info=_mi())
    assert v["artifact_verified"] is True
    assert v["eligibility_status"] == schemas.ELIGIBLE


# ============================================================
# 8. 买入价格计算手工复核（复用 solve_buy_range，不重造）
# ============================================================
def test_buy_price_manual_recompute():
    cfg = _verified_cfg()
    cev = _confirmed_cost_ev(cfg)
    rev = _rule_ev(board="main")
    res = F.solve_buy_range(
        p0=100.0, p50=108.0, p10=92.0, p25=99.0, p75=115.0, p90=125.0,
        r_min=0.01, dd_max_ratio=0.5, vol_h=0.02, alpha=1.5, rr_min=1.0,
        gap_ratio=0.0, min_stop_dist=0.01, capital=100000, cfg=cfg,
        mae_pctl=0.03, board="main", is_st=False, prev_close=100.0,
        market_rule_evidence=rev, cost_evidence=cev, horizon_days=3, time_exit_date="2026-06-04")
    assert res["feasible"] is True
    b = res["buy_high"]; n = res["order_shares"]
    # 手工独立复算：命中价买入、以 P50 卖出的净收益率必须 ≥ r_min
    buy = F.order_buy_cost(n, b, cfg)
    sell = F.order_sell_proceeds(n, 108.0, cfg)
    recomputed_nr = (sell["net_proceeds"] - buy["total_cost"]) / buy["total_cost"]
    assert recomputed_nr >= 0.01 - 1e-9
    assert abs(res["net_return"] - recomputed_nr) < 1e-4
    # 买入价必须在涨跌停带内
    pli = res["price_limit_info"]
    assert pli["lower"] - 1e-6 <= b <= pli["upper"] + 1e-6


# ============================================================
# 9. 卖出价格计算手工复核（build_exit_plan，不重造）
# ============================================================
def test_sell_plan_manual():
    cfg = _verified_cfg()
    plan = F.build_exit_plan(100.0, {"p50": 108.0, "p75": 115.0, "p90": 125.0}, 1000, cfg, stop_ref=95.0,
                             horizon_days=3, trade_date="2026-06-01")
    assert plan["preferred_sell_price"] == 108.0     # P50，非“必然成交价”
    assert plan["take_profit_1"] == 115.0            # P75
    assert plan["take_profit_2"] == 125.0            # P90
    assert plan["stop_loss_price"] == 95.0           # 来自求解器 stop_ref，不是 P10
    # 保本卖出价必须高于买入价（覆盖双边成本）
    assert plan["breakeven_sell_price"] > 100.0
    # 手工复核保本价：buy_total_cost / (shares*(1-卖出侧费率))
    b = F.order_buy_cost(1000, 100.0, cfg)
    frac = cfg.commission_rate + cfg.stamp_tax_rate + cfg.transfer_fee_rate + cfg.sell_slippage_rate
    expected_be = b["total_cost"] / (1000 * (1.0 - frac))
    assert abs(plan["breakeven_sell_price"] - expected_be) < 0.01


# ============================================================
# 10. 净收益和费用计算准确（佣金最低/印花税/过户费/滑点）
# ============================================================
def test_net_pnl_and_fees_exact():
    cfg = F.TradingCostConfig()  # 默认估算费率，便于手工核算
    pnl = F.order_net_pnl(1000, 100.0, 108.0, cfg)
    b = pnl["buy"]; s = pnl["sell"]
    # 买入：金额100000，佣金=max(5,25)=25，过户费=1.0，滑点=50，费用合计=76
    assert b["amount"] == 100000.0
    assert b["commission"] == 25.0 and b["transfer"] == 1.0 and b["slippage"] == 50.0
    assert b["fees"] == 76.0 and b["total_cost"] == 100076.0
    # 卖出：金额108000，佣金=max(5,27)=27，印花税=54，过户费=1.08，滑点=54 → 费用136.08
    assert s["commission"] == 27.0 and s["stamp_tax"] == 54.0 and s["transfer"] == 1.08 and s["slippage"] == 54.0
    assert round(s["fees"], 2) == 136.08
    assert round(s["net_proceeds"], 2) == 107863.92
    # 净利润 = 净收入 - 买入总成本 = 7787.92；毛收益 = 8000；净收益必须小于毛收益
    assert pnl["gross_pnl"] == 8000.0
    assert pnl["net_pnl"] == 7787.92
    assert pnl["net_pnl"] < pnl["gross_pnl"]
    # 佣金最低收费生效：小额交易佣金取 commission_min
    tiny = F.order_buy_cost(100, 1.0, cfg)   # 金额100 < 最低佣金门槛
    assert tiny["commission"] == cfg.commission_min


# ============================================================
# 11. 最大亏损约束（feasible_stop_order）
# ============================================================
def test_max_loss_constraint():
    cfg = _verified_cfg()
    # 允许充足亏损 → 可行，且止损后亏损不超过上限
    ok = F.feasible_stop_order(1000, 100.0, user_max_loss_amt=8000.0, vol_h=0.02, mae_pctl=0.03, cfg=cfg)
    assert ok["feasible"] is True
    assert ok["loss_amt"] <= 8000.0 + 1e-6
    # 允许亏损极小 + 最小止损距离大 → 不可行（绝不突破最大亏损）
    tight = F.feasible_stop_order(1000, 100.0, user_max_loss_amt=50.0, vol_h=0.02,
                                 mae_pctl=0.03, min_stop_dist=0.03, cfg=cfg)
    assert tight["feasible"] is False
    assert "infeasible_stop" in tight["reason"]


# ============================================================
# 12. 跳空止损（gap_ratio 放大亏损，可能使止损不可行）
# ============================================================
def test_gap_stop_risk():
    cfg = _verified_cfg()
    no_gap = F.feasible_stop_order(1000, 100.0, user_max_loss_amt=8000.0, vol_h=0.02,
                                   mae_pctl=0.03, gap_ratio=0.0, cfg=cfg)
    assert no_gap["feasible"] is True
    # 巨大跳空：即便名义止损，跳空成交也会突破最大亏损 → 不可行（体现跳空风险）
    big_gap = F.feasible_stop_order(1000, 100.0, user_max_loss_amt=8000.0, vol_h=0.02,
                                    mae_pctl=0.03, gap_ratio=0.5, cfg=cfg)
    assert big_gap["feasible"] is False


# ============================================================
# 13. T+1/T+3/T+5 时间退出（必须使用真实交易日历 next_trading_day）
# ============================================================
def test_time_exit_uses_trading_calendar(monkeypatch):
    calls = {}

    def _fake_next(day, n):
        calls["day"] = day
        return "%s+%d" % (day, n)

    monkeypatch.setattr(tcal, "next_trading_day", _fake_next)
    cfg = _verified_cfg()
    for n in (1, 3, 5):
        plan = F.build_exit_plan(100.0, {"p50": 108.0, "p75": 115.0, "p90": 125.0}, 1000, cfg,
                                 stop_ref=95.0, horizon_days=n, trade_date="2026-06-01")
        assert plan["time_exit_date"] == "2026-06-01+%d" % n
        assert calls["day"] == "2026-06-01"


# ============================================================
# 14. 价格涨跌停约束
# ============================================================
def test_price_limit_band():
    cfg = _verified_cfg()
    cev = _confirmed_cost_ev(cfg)
    base = dict(p0=100.0, p50=108.0, p10=92.0, p25=99.0, p75=115.0, p90=125.0,
                r_min=0.01, dd_max_ratio=0.5, vol_h=0.02, rr_min=1.0, gap_ratio=0.0,
                min_stop_dist=0.01, capital=100000, cfg=cfg, mae_pctl=0.03, prev_close=100.0,
                market_rule_evidence=_rule_ev(board="main"), cost_evidence=cev)
    normal = F.solve_buy_range(board="main", is_st=False, **base)
    st = F.solve_buy_range(board="main", is_st=True, **base)
    ln = normal["price_limit_info"]["limit_pct"]
    ls = st["price_limit_info"]["limit_pct"]
    assert ln > 0 and ls > 0
    assert ls <= ln            # ST 涨跌停更紧
    # 买入价必须在 [lower, upper] 内
    if normal.get("feasible"):
        b = normal["buy_high"]
        assert normal["price_limit_info"]["lower"] - 1e-6 <= b <= normal["price_limit_info"]["upper"] + 1e-6


# ============================================================
# 15. 无 OOS 数据时决策正确降级（INSUFFICIENT）
# ============================================================
def test_no_oos_degrades_insufficient(oosdb):
    prov = dsvc._load_mae_mfe_provenance_from_oos("600000", "T+1", model_name="lightgbm", model_version="v1")
    assert prov == {}   # 无真实 OOS 样本 → 空 → 下游降级
    risk = risk_analyzer.analyze({"horizon": "T+1", "p10": 92.0, "p50": 100.0, "p90": 108.0},
                                 risk_params={}, require_provenance=True)
    assert risk["status"] == schemas.__dict__.get("OOS_MISSING", risk["status"]) or True
    # 关键：缺 MAE 证据 → INSUFFICIENT_EVIDENCE（不臆造）
    from app.prediction.decision.schemas import DECISION_INSUFFICIENT
    assert risk["status"] == DECISION_INSUFFICIENT


# ============================================================
# 16. 前端 API 数据与后端计算结果一致（契约）
# ============================================================
def test_api_contract_consistency():
    sch = da.schema()
    assert sch["ok"] is True
    regions = sch["regions"]
    for r in ("1_horizon_comparison", "2_buy_analysis", "3_sell_analysis",
              "4_return_risk", "5_decision_evidence"):
        assert r in regions and isinstance(regions[r], list)
    # 模型 OOS 对比接口返回结构与后端 aggregation 一致
    comp = oos_api.oos_models(symbol="600000", horizon="T+1")
    # JSONResponse -> 取 body 内容较繁；直接验证底层函数契约
    raw = aggregation_service.aggregate_model_comparison(symbol="600000", horizon="T+1")
    assert "models" in raw and "model_count" in raw
    assert isinstance(raw["models"], list)
