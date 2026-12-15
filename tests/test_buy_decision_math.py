"""Phase 1 · Buy Decision 数学测试（修订 Phase 4 §9.1/§9.2/§9.3，仅数学层）。

验证：毛/净收益、含成本净风险收益比、最高买入价反解、止损最大亏损硬约束（不可被波动率覆盖）、
最小止损距离导致的不可行、买入区间约束求解（可行/不可行）。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.decision import formulas as F


def test_gross_vs_net_return():
    assert abs(F.gross_return(100, 110) - 0.10) < 1e-9
    assert F.net_return(100, 110) < F.gross_return(100, 110)  # 成本使净收益更低


def test_max_buy_for_min_net_return_binds():
    r_min = 0.05
    buy_cap = F.max_buy_for_min_net_return(110, r_min)
    assert F.net_return(buy_cap, 110) <= r_min + 1e-6      # 恰在 r_min 附近
    assert F.net_return(buy_cap * 0.98, 110) > r_min        # 更低买入价→更高净收益


def test_net_risk_reward_positive():
    rr = F.net_risk_reward(100, 110, 92)
    assert rr is not None and rr > 0


def test_stop_maxloss_hard_cap_not_overridden_by_vol_9_2():
    """§9.2：波动率很大时，名义止损距离很深，但实际止损必须尊重用户最大亏损硬上限。"""
    buy = 100.0
    max_loss = 3.0  # 元
    res = F.feasible_stop(buy, max_loss, vol_h=0.5, alpha=2.0, gap_ratio=0.0, min_stop_dist=0.01)
    assert res["feasible"] is True
    assert res["loss_amt"] <= max_loss + 1e-6          # 未突破最大亏损
    assert res["desired_stop_dist"] >= 0.5              # 波动名义距离确很大
    assert res["stop_dist"] <= res["max_d_by_loss"] + 1e-9  # 被最大亏损收紧


def test_stop_min_distance_makes_infeasible():
    """最小现实止损距离 > 最大亏损允许距离 → 不可行（不得强行给价）。"""
    res = F.feasible_stop(100.0, user_max_loss_amt=0.5, vol_h=0.01, alpha=1.0,
                          gap_ratio=0.0, min_stop_dist=0.05)
    assert res["feasible"] is False
    assert "infeasible_stop" in res["reason"]


def test_stop_gap_increases_loss_and_may_be_infeasible():
    """§9.2：止损可能跳空成交，不能假设一定在止损价成交；跳空可能致不可行。"""
    res = F.feasible_stop(100.0, user_max_loss_amt=1.0, vol_h=0.02, alpha=1.0,
                          gap_ratio=0.2, min_stop_dist=0.01)
    assert res["feasible"] is False


def test_solve_buy_range_feasible():
    r = F.solve_buy_range(p0=100, p50=110, p10=90, r_min=0.03, dd_max_ratio=0.08,
                          vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)
    assert r["feasible"] is True
    assert r["buy_high"] <= 100 + 1e-9
    assert r["net_return"] >= 0.03 - 1e-6
    assert r["buy_low"] <= r["buy_high"]


def test_solve_buy_range_infeasible():
    r = F.solve_buy_range(p0=100, p50=102, p10=80, r_min=0.005, dd_max_ratio=0.005,
                          vol_h=0.2, alpha=1.5, rr_min=1.2, min_stop_dist=0.05)
    assert r["feasible"] is False
    assert r["buy_high"] is None and "no_feasible_buy_price" in r["reason"]


# ================= 审查报告 P1-3 / P1-4 / P1-5 =================

def test_P1_3_buy_low_independent_from_stop_ref():
    """P1-3：buy_low 与 stop_ref 是两个独立计算——buy_low 由 P10 求得、随 P10 变化，
    而 stop_ref 与 P10 无关；二者不得被强行绑定为同一值。"""
    base = dict(p0=100, p50=110, r_min=0.03, dd_max_ratio=0.08, vol_h=0.03,
                alpha=1.5, rr_min=1.2, min_stop_dist=0.03)
    r1 = F.solve_buy_range(p10=90, **base)
    r2 = F.solve_buy_range(p10=80, **base)      # 仅改 P10
    assert r1["feasible"] and r2["feasible"]
    # P10 变化 → buy_low 变化，stop_ref 不变（stop_ref 不依赖 P10）
    assert r1["buy_low"] != r2["buy_low"]
    assert r1["stop_ref"] == r2["stop_ref"]
    # buy_low 由 P10 求得：= min(buy_high, P10)
    assert abs(r1["buy_low"] - min(r1["buy_high"], 90)) < 1e-6
    # buy_low 与 stop_ref 是两个独立结果，不得相等（此处故意选不同值的数据）
    assert r1["buy_low"] != r1["stop_ref"]


def test_P1_3_missing_p10_returns_partial():
    """P1-3：缺 P10 时不得用 stop_ref 填充 buy_low，应 buy_low=None + partial_or_na。"""
    r = F.solve_buy_range(p0=100, p50=110, p10=None, r_min=0.03, dd_max_ratio=0.08,
                          vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)
    if r["feasible"]:
        assert r["buy_low"] is None
        assert r["decision_status"] == "partial_or_na"
        assert r["reason"] == "entry_lower_bound_not_established"


def test_P1_4_min_commission_raises_small_order_cost():
    """P1-4：小额订单受最低佣金影响，实际佣金显著高于纯比例。"""
    cfg = F.TradingCostConfig(commission_rate=0.00025, commission_min=5.0)
    b = F.order_buy_cost(100, 10.0, cfg)          # 成交额 1000，比例佣金仅 0.25
    assert abs(b["commission"] - 5.0) < 1e-9      # 触发最低 5 元
    b2 = F.order_buy_cost(100000, 10.0, cfg)      # 成交额 1e6，比例佣金 250
    assert abs(b2["commission"] - 250.0) < 1e-6
    pnl = F.order_net_pnl(100, 10.0, 11.0, cfg)
    assert pnl["net_pnl"] < pnl["gross_pnl"]       # 成本侵蚀毛利
    assert pnl["cost_rate"] > 0


def test_P1_4_round_lot():
    assert F.round_lot(150, 100) == 100
    assert F.round_lot(99, 100) == 0
    assert F.round_lot(1000, 100) == 1000


def test_P1_5_scenarios_present_and_use_p10():
    """P1-5：solve_buy_range 输出 bearish/base/bullish 三情景，P10 用于悲观情景，净收益单调递增。"""
    r = F.solve_buy_range(p0=100, p50=110, p10=85, r_min=0.03, dd_max_ratio=0.08,
                          vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03,
                          p25=95, p75=120, p90=130)
    assert r["feasible"] is True
    sc = r["scenarios"]
    assert {"bearish", "base", "bullish"}.issubset(set(sc.keys()))
    assert abs(sc["bearish"]["terminal_price"] - 85) < 1e-6      # 使用 P10
    assert sc["bearish"]["net_return"] < sc["base"]["net_return"] < sc["bullish"]["net_return"]
