"""Gate B（P1-01 / P1-02 / P1-03 / P2-01）· 买入决策数学层测试。

覆盖：订单级最低佣金触发/不触发、买卖费用差异、印花税方向、滑点、整手、tick、涨跌停、
      资金/股数计算模式、负数/NaN/Inf/零股校验、分位数顺序校验、缺失分位数不伪造、
      buy_low 无依据返回 None、entry_rule 提供下界、calculation_mode、求解轨迹。
"""
import os
import sys
import math

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.decision import formulas as F

FEAS = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
            dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


# ---------------- 订单级成本 ----------------
def test_min_commission_triggers_small_order():
    b = F.order_buy_cost(100, 10.0)                 # 1000 元，比例佣金仅 0.25
    assert b["valid"] and abs(b["commission"] - 5.0) < 1e-9


def test_min_commission_not_triggered_large_order():
    b = F.order_buy_cost(100000, 10.0)              # 1e6 元，比例佣金 250
    assert b["valid"] and abs(b["commission"] - 250.0) < 1e-6


def test_buy_sell_fee_difference_and_stamp_direction():
    buy = F.order_buy_cost(1000, 10.0)
    sell = F.order_sell_proceeds(1000, 10.0)
    assert buy["stamp_tax"] == 0.0                  # 买入无印花税
    assert sell["stamp_tax"] > 0.0                  # 卖出有印花税
    assert sell["fees"] > buy["fees"]               # 卖出费用更高


def test_slippage_influences_cost():
    cfg_low = F.TradingCostConfig(buy_slippage_rate=0.0, commission_min=0.0)
    cfg_high = F.TradingCostConfig(buy_slippage_rate=0.002, commission_min=0.0)
    low = F.order_buy_cost(1000, 10.0, cfg_low)
    high = F.order_buy_cost(1000, 10.0, cfg_high)
    assert high["slippage"] > low["slippage"]
    assert high["fees"] > low["fees"]


def test_round_lot():
    assert F.round_lot(150, 100) == 100
    assert F.round_lot(99, 100) == 0
    assert F.round_lot(1000, 100) == 1000
    assert F.round_lot(250, 100) == 200


def test_align_tick():
    assert abs(F.align_tick(10.129, 0.01) - 10.12) < 1e-9
    assert abs(F.align_tick(9.99, 0.05) - 9.95) < 1e-9


# ---------------- 输入校验（P1-02 边界） ----------------
def test_invalid_price_and_shares():
    assert F.order_buy_cost(-100, 10.0)["valid"] is False
    assert F.order_buy_cost(100, -1.0)["valid"] is False
    assert F.order_buy_cost(100, float("nan"))["valid"] is False
    assert F.order_buy_cost(100, float("inf"))["valid"] is False
    assert F.order_buy_cost(0, 10.0)["valid"] is False       # 零股
    assert F.order_buy_cost(100, 10.0)["valid"] is True


def test_solve_rejects_bad_prices():
    r = F.solve_buy_range(p0=float("inf"), p50=110, p10=90, r_min=0.03, dd_max_ratio=0.08, vol_h=0.03)
    assert r["feasible"] is False and r["buy_high"] is None
    r2 = F.solve_buy_range(p0=100, p50=float("nan"), p10=90, r_min=0.03, dd_max_ratio=0.08, vol_h=0.03)
    assert r2["feasible"] is False


# ---------------- 资金/股数/整手/计算模式 ----------------
def test_solve_executable_by_capital():
    r = F.solve_buy_range(capital=50000, **FEAS)
    assert r["feasible"] and r["calculation_mode"] == "executable"
    # 指定资金不得超额使用：整手数量经可负担性收敛，买入总额<=资金，剩余现金>=0
    assert r["order_shares"] > 0 and r["order_shares"] % 100 == 0
    bc = F.order_buy_cost(r["order_shares"], r["buy_high"])
    assert bc["total_cost"] <= 50000 + 1e-6
    assert r["remaining_cash"] >= -1e-6


def test_solve_shares_must_be_whole_lot():
    # P0-03：非整手股数默认拒绝（不得静默取整改变订单数量）
    r = F.solve_buy_range(shares=250, **FEAS)
    assert r["feasible"] is False and r["order_size_status"] == "invalid_size"
    # 明确请求取整模式时才允许取整到 200
    r2 = F.solve_buy_range(shares=250, allow_lot_rounding=True, **FEAS)
    assert r2["feasible"] and r2["order_size_status"] == "provided_shares" and r2["order_shares"] == 200


def test_solve_estimate_mode_when_no_capital_shares():
    r = F.solve_buy_range(**FEAS)
    assert r["feasible"] and r["calculation_mode"] == "estimate_only"


def test_solve_differs_by_shares():
    # 不同股数 → 不同最低佣金相对占比 → 结果可不同；至少都应可复算
    r_small = F.solve_buy_range(shares=100, **FEAS)
    r_big = F.solve_buy_range(shares=100000, **FEAS)
    assert r_small["feasible"] and r_big["feasible"]
    assert r_small["order_shares"] == 100 and r_big["order_shares"] == 100000


# ---------------- tick / 涨跌停 ----------------
def test_buy_high_tick_aligned_and_price_band():
    r = F.solve_buy_range(**FEAS)                   # default tick 0.01, price_limit 0.10
    assert r["feasible"]
    bh = r["buy_high"]
    assert abs(round(bh / 0.01) * 0.01 - bh) < 1e-6  # tick 对齐
    assert bh <= 100 + 1e-9                          # 不高于现价
    assert bh >= 100 * (1 - 0.10) - 1e-6             # 不低于跌停


def test_price_limit_narrows_band():
    cfg = F.TradingCostConfig(price_limit_pct=0.05)
    r = F.solve_buy_range(**FEAS, cfg=cfg)
    assert r["feasible"]
    assert r["buy_high"] >= 100 * (1 - 0.05) - 1e-6


# ---------------- 分位数校验 / 不伪造（P1-03） ----------------
def test_quantile_order_validation():
    assert F.validate_quantiles(90, 95, 100, 105, 110)["ordered"] is True
    v = F.validate_quantiles(110, 100, 90, 80, 70)
    assert v["ordered"] is False and len(v["violations"]) >= 1


def test_missing_quantile_not_fabricated():
    # p10 缺失：bearish 终点必须为 None + missing_quantile，绝不能伪造为 p50*0.9
    r = F.solve_buy_range(p0=100, p50=110, p10=None, p25=None, p75=120, p90=130,
                          r_min=0.03, dd_max_ratio=0.08, vol_h=0.03, alpha=1.5,
                          rr_min=1.2, min_stop_dist=0.03)
    assert r["feasible"]
    bear = r["scenarios"]["bearish"]
    assert bear["terminal_price"] is None
    assert bear["missing_quantile"] == "P10"
    assert bear["terminal_price"] != 110 * 0.9       # 确认未伪造
    # 正常情景仍可用
    assert r["scenarios"]["base"]["terminal_price"] == 110


def test_scenarios_flag_quantile_order_violation():
    r = F.solve_buy_range(p0=100, p50=110, p10=120, p25=115, p75=120, p90=130,
                          r_min=0.03, dd_max_ratio=0.08, vol_h=0.03, alpha=1.5,
                          rr_min=1.2, min_stop_dist=0.03)
    if r["feasible"]:
        assert r["scenarios"]["quantile_check"]["ordered"] is False


def test_scenario_type_assumption_vs_model():
    # 无来源元数据 → assumption
    r = F.solve_buy_range(**FEAS)
    assert r["scenarios"]["scenario_type"] == "assumption"
    # 提供完整来源元数据 → model_prediction
    meta = {"source_model": "monte_carlo", "model_version": "v1", "horizon": "T+5",
            "calibration_version": "c1", "prediction_timestamp": "2026-12-15T15:00:00",
            "prediction_status": "ok"}
    r2 = F.solve_buy_range(**FEAS, prediction_meta=meta)
    assert r2["scenarios"]["scenario_type"] == "model_prediction"


# ---------------- buy_low / entry_rule（P1-01） ----------------
def test_buy_low_null_without_entry_rule():
    r = F.solve_buy_range(**FEAS)
    assert r["buy_low"] is None
    assert r["entry_range_status"] == "insufficient_evidence"


def test_entry_rule_provides_buy_low():
    r = F.solve_buy_range(**FEAS, entry_rule={"entry_lower_bound": 85, "evidence": "validated_struct"})
    assert r["feasible"]
    assert r["buy_low"] is not None and abs(r["buy_low"] - min(r["buy_high"], 85)) < 1e-6
    assert r["entry_range_status"] == "ok"


def test_solve_trace_present():
    r = F.solve_buy_range(**FEAS)
    t = r["solve_trace"]
    assert t and t["evaluated"] > 0 and "cap" in t and "lower" in t and t["found"] is True
