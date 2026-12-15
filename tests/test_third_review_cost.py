"""第三轮 P1-02（订单级成本统一/校验）与 P2-01（buy_high 求解）回归测试。"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.decision import formulas as F
from app.prediction.decision import legacy_costs as LC

FEAS = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
            dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


# ---------------- P1-02：订单输入 / 成本配置校验 ----------------

def test_reject_fractional_shares():
    assert "non_integer_shares" in F.validate_order(100.5, 10.0)
    assert F.order_buy_cost(100.5, 10.0)["valid"] is False          # 不静默 int 截断


def test_reject_negative_zero_nan_inf():
    assert "non_positive_shares" in F.validate_order(-100, 10.0)
    assert "non_positive_shares" in F.validate_order(0, 10.0)
    assert "invalid_price" in F.validate_order(100, float("nan"))
    assert "invalid_price" in F.validate_order(100, float("inf"))
    assert "invalid_shares" in F.validate_order(float("nan"), 10.0)
    assert "non_positive_shares" in F.validate_order(0, 0) or "invalid_price" in F.validate_order(0, 0)


def test_reject_bad_cost_config():
    assert any("fixed_order_fee" in e for e in F.validate_cost_config(F.TradingCostConfig(fixed_order_fee=-1)))
    assert any("security_type" in e for e in F.validate_cost_config(F.TradingCostConfig(security_type="crypto")))
    assert any("commission_rate" in e for e in F.validate_cost_config(F.TradingCostConfig(commission_rate=-0.1)))
    assert any("buy_slippage" in e for e in F.validate_cost_config(F.TradingCostConfig(buy_slippage_rate=-0.1)))


def test_cost_config_version_present():
    cfg = F.TradingCostConfig()
    assert F.order_buy_cost(100, 10.0, cfg)["cost_config_version"] == cfg.version
    assert F.order_sell_proceeds(100, 10.0, cfg)["cost_config_version"] == cfg.version
    assert F.order_net_pnl(100, 10.0, 11.0, cfg)["cost_config_version"] == cfg.version
    assert F.solve_buy_range(**FEAS)["cost_config_version"] == cfg.version


def test_legacy_isolated_from_formulas():
    # formulas 不再导出 legacy 比例函数；legacy 在独立模块
    assert not hasattr(F, "net_return") and not hasattr(F, "feasible_stop") and not hasattr(F, "gross_return")
    assert hasattr(LC, "net_return") and hasattr(LC, "feasible_stop") and hasattr(LC, "max_buy_for_min_net_return")


def test_estimate_only_vs_executable():
    # estimate 模式：不可执行
    r = F.solve_buy_range(**FEAS)
    assert r["calculation_mode"] == "estimate_only" and r["executable"] is False
    # 提供资金 + 默认成本(estimated_default) → 仍不可执行（成本真实性未确认，P0-03）
    r2 = F.solve_buy_range(capital=100000, **FEAS)
    assert r2["calculation_mode"] == "executable" and r2["executable"] is False
    assert r2["cost_status"] == "estimated_default"
    # 只有「真实成本已确认 + 涨跌停规则已确认(有前收) + 资金模式」才 executable
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    # P0-03（增量5）：executable 需真实 MarketRuleEvidence + TradingCostEvidence + 已建立买入下界
    _mre = F.MarketRuleEvidence(exchange="SSE", board="main", security_type="stock",
                                price_limit_rule_version="v1", effective_date="2026-01-01", data_source="manual")
    _ce = F.TradingCostEvidence(broker_or_account_source="test", commission_rate=0.00025, commission_min=5.0,
                                stamp_tax_rate=0.0005, transfer_fee_rate=0.00001, config_version="v1",
                                effective_date="2026-01-01", confirmed_status="broker_verified")
    r3 = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                           market_rule_evidence=_mre, cost_evidence=_ce,
                           entry_rule={"entry_lower_bound": 85}, **FEAS)
    assert r3["executable"] is True and r3["cost_status"] == "broker_verified"


def test_capital_not_overused_with_remaining_cash():
    r = F.solve_buy_range(capital=50000, **FEAS)
    assert r["feasible"]
    bc = F.order_buy_cost(r["order_shares"], r["buy_high"])
    assert bc["total_cost"] <= 50000 + 1e-6                 # 不超支
    assert r["remaining_cash"] >= -1e-6
    assert r["order_shares"] % F.TradingCostConfig().lot_size == 0


def test_insufficient_capital_for_one_lot():
    r = F.solve_buy_range(p0=1000, p50=1100, p10=900, r_min=0.03, dd_max_ratio=0.5,
                          vol_h=0.03, capital=50)
    assert r["feasible"] is False                            # 资金不足一手 → 无可行价


# ---------------- P2-01：buy_high / 涨跌停 / 求解复算 ----------------

def test_min_commission_critical_point():
    cfg = F.TradingCostConfig(commission_rate=0.00025, commission_min=5.0)
    assert abs(F.order_buy_cost(150, 100.0, cfg)["commission"] - 5.0) < 1e-9     # 15000*0.00025=3.75<5
    assert abs(F.order_buy_cost(400, 100.0, cfg)["commission"] - 10.0) < 1e-6    # 40000*0.00025=10>5


def test_price_limit_from_prev_close_chinext():
    r = F.solve_buy_range(p0=100, p50=115, p10=90, r_min=0.01, dd_max_ratio=0.10, vol_h=0.03,
                          prev_close=100.0, board="chinext", rr_min=1.0, min_stop_dist=0.02)
    pl = r["price_limit_info"]
    assert abs(pl["limit_pct"] - 0.20) < 1e-9
    assert abs(pl["upper"] - 120) < 1e-6 and abs(pl["lower"] - 80) < 1e-6
    assert pl["reference_source"] == "prev_close"


def test_price_limit_st_main_5pct():
    r = F.solve_buy_range(p0=100, p50=104, p10=95, r_min=0.01, dd_max_ratio=0.10, vol_h=0.02,
                          prev_close=100.0, board="main", is_st=True, rr_min=1.0, min_stop_dist=0.01)
    assert abs(r["price_limit_info"]["limit_pct"] - 0.05) < 1e-9


def test_tick_boundary_alignment():
    r = F.solve_buy_range(**FEAS)
    assert r["feasible"]
    assert abs(round(r["buy_high"] / 0.01) * 0.01 - r["buy_high"]) < 1e-6


def test_solver_independent_recheck_verified():
    r = F.solve_buy_range(**FEAS)
    assert r["feasible"] and r["solve_trace"]["verified"] is True


def test_end_to_end_cost_consistency():
    cfg = F.TradingCostConfig()
    pnl = F.order_net_pnl(1000, 95.0, 110.0, cfg)
    assert pnl["valid"]
    b = F.order_buy_cost(1000, 95.0, cfg)
    s = F.order_sell_proceeds(1000, 110.0, cfg)
    assert abs(pnl["net_pnl"] - (s["net_proceeds"] - b["total_cost"])) < 1e-6
