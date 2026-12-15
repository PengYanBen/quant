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
