"""增量38 回归测试：分批卖出函数收益口径与输入校验（P1 · 任务书 §五）。

- realized_net_profit 仅「已成交档位」；remaining>0 时单独展示剩余持仓/未实现状态，不混成最终收益。
- total_net_return 明确为「已实现部分 / 初始投入成本」；remaining>0 时非整笔持仓最终收益率。
- ratio 非法/负数/>1/空 tranche/非末档之和>1 → invalid_input，不生成易误解数量。
- 不伪造成交概率/推荐比例（fill_probability None；比例需真实 OOS，否则 BLOCKED）。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction.decision import formulas as F


def test_full_close_realized_equals_final():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg)
    assert r["status"] == "ok" and r["final_position_status"] == "fully_closed"
    assert r["remaining"]["unrealized_status"] == "no_remaining"
    assert r["realized_net_profit"] == r["total_net_profit"]
    assert r["realized_net_return_on_invested_cost"] is not None
    assert r["fill_probability"] is None


def test_partial_fill_separates_remaining():
    cfg = F.TradingCostConfig()
    # 第二档价格 20 越涨停(prev_close=10→upper≈11)不可成交 → 剩 500 股
    r = F.build_exit_tranches(10.0, 1000,
                              [{"price": 11.0, "ratio": 0.5}, {"price": 20.0, "ratio": 0.5}], cfg,
                              prev_close=10.0, board="main")
    assert r["status"] == "partial_filled"
    assert r["filled_shares"] == 500 and r["remaining_shares"] == 500
    assert r["final_position_status"] == "partially_closed"
    assert r["remaining"]["remaining_shares"] == 500
    assert r["remaining"]["unrealized_status"] == "not_evaluated_needs_current_price"
    assert r["remaining"]["unrealized_pnl"] is None
    assert r["total_net_return"] == r["realized_net_return_on_invested_cost"]
    assert "不是整笔持仓最终收益率" in r["total_net_return_semantics"]


def test_empty_tranches_invalid():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [], cfg)
    assert r["status"] == "invalid_input" and "empty_tranches" in r["reasons"]


def test_negative_ratio_invalid():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000,
                              [{"price": 11.0, "ratio": -0.5}, {"price": 12.0, "ratio": 0.5}], cfg)
    assert r["status"] == "invalid_input" and any("invalid_ratio" in x for x in r["reasons"])


def test_ratio_over_one_invalid():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000,
                              [{"price": 11.0, "ratio": 1.5}, {"price": 12.0, "ratio": 0.5}], cfg)
    assert r["status"] == "invalid_input" and any("invalid_ratio" in x for x in r["reasons"])


def test_nonlast_ratio_sum_over_one_invalid():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000,
                              [{"price": 11.0, "ratio": 0.7}, {"price": 12.0, "ratio": 0.7},
                               {"price": 13.0, "ratio": 0.1}], cfg)
    assert r["status"] == "invalid_input" and any("exceeds_1" in x for x in r["reasons"])


def test_t1_blocked_not_filled_still_reports():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg,
                              buy_date="2026-12-20", sell_dates=["2026-12-20"])
    assert r["tranches"][0]["filled"] is False and r["tranches"][0]["blocked_reason"] == "t1_blocked"
    assert r["filled_shares"] == 0 and r["status"] == "blocked_unfilled"


def test_fill_assumption_not_real_fill():
    cfg = F.TradingCostConfig()
    r = F.build_exit_tranches(10.0, 1000, [{"price": 11.0, "ratio": 1.0}], cfg)
    assert "非真实成交" in r["fill_assumption"]


def test_research_split_ratio_blocked():
    g = F.research_exit_split_status(has_real_oos_evidence=False, oos_sample_count=0)
    assert g["status"] == "BLOCKED" and g["recommended_ratio"] is None
