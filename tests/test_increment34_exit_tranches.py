"""增量34 回归测试：分批卖出数学 + 证据门槛（P1，合成；真实 OOS 回放 BLOCKED）。

验证：一次性/两档卖出每档股数与剩余、成本侵蚀净利、T+1 阻断、涨跌停不可成交、
证据不足不伪造推荐比例。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

import pytest

from app.prediction.decision import formulas as F


def test_single_shot_exit():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg)
    assert r["status"] == "ok"
    assert r["filled_shares"] == 1000 and r["remaining_shares"] == 0
    assert r["tranches"][0]["shares"] == 1000
    assert r["total_net_profit"] is not None and r["total_net_return"] is not None


def test_two_tier_quantities_and_remaining():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000,
                              [{"price": 11.0, "ratio": 0.5}, {"price": 12.0, "ratio": 0.5}], cfg)
    ts = r["tranches"]
    assert ts[0]["shares"] == 500 and ts[1]["shares"] == 500
    assert ts[0]["remaining_after"] == 500 and ts[1]["remaining_after"] == 0
    assert r["remaining_shares"] == 0
    assert r["total_net_profit"] == pytest.approx(
        sum(t["net_profit"] for t in ts if t.get("filled")), abs=1e-3)


def test_costs_erode_net_below_gross():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg)
    t = r["tranches"][0]
    assert t["net_profit"] < t["gross_profit"]        # 佣金/印花/过户/滑点侵蚀
    assert t["sell_fees"]["commission"] > 0 and t["sell_fees"]["stamp_tax"] > 0


def test_t1_blocked_same_day():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg,
                              buy_date="2026-12-20", sell_dates=["2026-12-20"])
    assert r["tranches"][0]["filled"] is False
    assert r["tranches"][0]["blocked_reason"] == "t1_blocked"
    assert r["filled_shares"] == 0


def test_limit_up_unfillable():
    cfg = F.TradingCostConfig()
    # prev_close=10, 主板 10% → upper=11.0；卖价 12 越界 → 不可成交
    r = F.build_exit_tranches(10.0, 1000, [{"price": 12.0, "ratio": 1.0}], cfg,
                              prev_close=10.0, board="main", is_st=False)
    assert r["tranches"][0]["filled"] is False
    assert r["tranches"][0]["blocked_reason"] == "price_outside_limit_band"


def test_research_gate_blocked_without_oos():
    g = F.research_exit_split_status(has_real_oos_evidence=False, oos_sample_count=0)
    assert g["status"] == "BLOCKED" and g["recommended_ratio"] is None
