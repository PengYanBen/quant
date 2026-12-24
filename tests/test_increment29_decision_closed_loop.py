"""增量29 交易决策完整闭环整改 · 回归测试。

范围与诚实声明：
- 本文件只验证「代码功能 / 数学层」在**合成输入**下的正确性（对应交付分类 A/B）。
- 不冒充真实历史 OOS（C）、真实前向预测（D）、实时执行资格（E）——这些需要真实成熟 OOS 样本，
  当前环境不具备，系统如实返回 BLOCKED/ESTIMATE_ONLY，绝不因本测试通过而放宽门禁。

重点回归：P0-06 校准字段语义（calibration_version 绝不能被 calibration_status 冒充）。
"""
import math

import pytest

from app.prediction.decision import decision_builder as db_
from app.prediction.decision import schemas
from app.prediction.decision.formulas import (
    TradingCostConfig, TradingCostEvidence, MarketRuleEvidence,
    order_buy_cost, order_sell_proceeds, order_net_pnl, build_exit_plan, solve_buy_range,
)


def _cfg():
    return TradingCostConfig(cost_status="broker_verified")


def _ce(cfg):
    return TradingCostEvidence(
        broker_or_account_source="test-broker",
        commission_rate=cfg.commission_rate, commission_min=cfg.commission_min,
        stamp_tax_rate=cfg.stamp_tax_rate, transfer_fee_rate=cfg.transfer_fee_rate,
        buy_slippage_rate=cfg.buy_slippage_rate, sell_slippage_rate=cfg.sell_slippage_rate,
        config_version=cfg.version, effective_date=cfg.effective_date, confirmed_status="broker_verified")


def _mr():
    return MarketRuleEvidence(exchange="SSE", board="main", security_type="stock", st_status="",
                              price_limit_rule_version="v1", effective_date="2026-01-01", data_source="test")


RP = dict(r_min=0.02, dd_max_ratio=0.08, rr_min=1.5, max_acceptable_loss_ratio=0.10, min_stop_dist=0.02)


def _hpred(**over):
    d = dict(p10=9.7, p25=9.85, p50=10.3, p75=10.5, p90=10.7, horizon="T+1", horizon_days=1,
             target_date="2026-12-17", model_name="statistical_mc", model_version="v1",
             calibration_status="split_conformal_oos_validated", pit_status="strict_pit_pass",
             base_time="2026-12-16T15:06:00+08:00")
    d.update(over)
    return d


def _risk():
    return {"status": schemas.DECISION_OK, "mae": 0.03, "mfe": 0.06, "volatility": 0.03, "reasons": []}


def _buy(hp):
    cfg = _cfg()
    return db_.build_buy(10.0, hp, _risk(), dict(RP), cfg, _ce(cfg), _mr(),
                         capital=100000, board="main", is_st=False, prev_close=10.0,
                         base_time="2026-12-16T15:06:00+08:00")


# ---------------- P0-06：校准版本 vs 校准状态 语义分离 ----------------
def test_p0_06_calibration_version_comes_from_version_field():
    hp = _hpred(calibration_version="cal-vX", calibration_status="split_conformal_oos_validated")
    r = _buy(hp)
    assert r.get("feasible"), "fixture 应可求解出可行买入价: %s" % r.get("reason")
    pm = (r.get("scenarios") or {}).get("prediction_meta") or {}
    assert pm.get("calibration_version") == "cal-vX"
    assert pm.get("calibration_version") != "split_conformal_oos_validated"
    # _scenarios 只保留归因必需键（不含 calibration_status）；核心回归是 version 字段 != status 字符串


def test_p0_06_status_never_leaks_into_version():
    # 只有 status、没有 calibration_version：version 绝不能被 status 字符串冒充
    hp = _hpred(calibration_status="split_conformal_oos_validated")
    r = _buy(hp)
    assert r.get("feasible"), "fixture 应可求解: %s" % r.get("reason")
    pm = (r.get("scenarios") or {}).get("prediction_meta") or {}
    assert pm.get("calibration_version") != "split_conformal_oos_validated"
    # 无版本时 scenario 应退回 assumption（不得显示为 model_prediction 的已校准分布）
    assert (r.get("scenarios") or {}).get("scenario_type") == "assumption" or pm.get("calibration_version") is None


# ---------------- P0-05：成本可独立复算 ----------------
def test_p0_05_net_profit_recomputable_from_cost_primitives():
    cfg = TradingCostConfig()
    b = order_buy_cost(1000, 10.0, cfg)
    s = order_sell_proceeds(1000, 12.0, cfg)
    p = order_net_pnl(1000, 10.0, 12.0, cfg)
    assert b["valid"] and s["valid"] and p["valid"]
    # 净利润 = 卖出净得 - 买入总成本（可由 calculation_trace 独立复算）
    assert abs((s["net_proceeds"] - b["total_cost"]) - p["net_pnl"]) < 1e-6
    # 卖出端含印花税（买入无）
    assert b["stamp_tax"] == 0.0 and s["stamp_tax"] > 0.0


# ---------------- P0-03：整手 + 资金上限 ----------------
def test_p0_03_integer_lot_and_capital_cap():
    cfg = TradingCostConfig(cost_status="broker_verified")
    r = solve_buy_range(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
                        dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03,
                        capital=200000, cfg=cfg)
    if r.get("feasible"):
        n = int(r.get("order_shares") or 0)
        assert n % 100 == 0, "买入股数必须为整手倍数"
        bc = order_buy_cost(n, float(r["buy_high"]), cfg)
        assert bc["total_cost"] <= 200000 + 1e-6, "买入总成本不得超过可用资金"
    else:
        assert r.get("reason"), "不可行时必须给出原因，不得静默"


# ---------------- P0-04：退出计划目标价 + 保本价 ----------------
def test_p0_04_exit_plan_targets_and_breakeven():
    cfg = TradingCostConfig()
    plan = build_exit_plan(10.0, {"p50": 10.3, "p75": 10.5, "p90": 10.7}, 1000, cfg,
                           stop_ref=9.6, horizon_days=1, trade_date="2026-12-16")
    assert plan["preferred_sell_price"] == 10.3
    assert plan["take_profit_1"] == 10.5 and plan["take_profit_2"] == 10.7
    assert plan["stop_loss_price"] == 9.6
    assert plan["breakeven_sell_price"] is not None and plan["breakeven_sell_price"] > 10.0
    assert plan["status"] == "ready"


# ---------------- P0-02：无入场价值模型 → 不得伪造合理下限/首选价 ----------------
def test_p0_02_no_entry_model_returns_null_not_fabricated():
    hp = _hpred(calibration_version="cal-vX")
    r = _buy(hp)
    plan = r.get("buy_price_plan") or {}
    # 缺经验证入场模型时，合理买入下限/首选价必须为 null（不得用涨跌停下沿/区间中点冒充）
    assert plan.get("reasonable_buy_low") is None
    assert plan.get("preferred_entry_price") is None
    assert plan.get("max_acceptable_buy_price") is not None
