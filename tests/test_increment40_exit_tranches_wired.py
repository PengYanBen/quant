"""§四（本轮）：分批卖出数学 build_exit_tranches 接入正式 decision_builder.build_sell 的接线测试。"""
from __future__ import annotations

from app.prediction.decision import decision_builder as db
from app.prediction.decision import formulas as F


def _cfg():
    return F.TradingCostConfig()


def test_build_sell_wires_exit_tranches_when_plan_given():
    hpred = {"p50": 11.0, "p75": 11.5, "p90": 12.0, "horizon_days": 5,
             "target_date": "2026-12-30",
             "exit_tranches_plan": [{"price": 11.0, "ratio": 0.5},
                                    {"price": 12.0, "ratio": 0.5}]}
    plan = db.build_sell(10.0, hpred, 1000, _cfg(), None, trade_date="2026-12-25")
    et = plan.get("exit_tranches")
    assert et is not None and et.get("status") == "ok"
    assert isinstance(et.get("tranches"), list) and len(et["tranches"]) == 2
    # 已实现/剩余持仓/最终状态 口径字段必须在
    assert "realized_net_profit" in et
    assert "realized_net_return_on_invested_cost" in et
    assert "final_position_status" in et
    assert "remaining" in et and "remaining_shares" in et["remaining"]
    # 拟合假设必须明确非真实成交
    assert "非真实成交" in (et.get("fill_assumption") or "")


def test_build_sell_exit_tranches_blocked_without_oos_plan():
    hpred = {"p50": 11.0, "p75": 11.5, "p90": 12.0, "horizon_days": 5,
             "target_date": "2026-12-30"}
    plan = db.build_sell(10.0, hpred, 1000, _cfg(), None, trade_date="2026-12-25")
    et = plan.get("exit_tranches")
    assert et is not None and et.get("status") == "BLOCKED"
    assert et.get("recommended_ratio") is None
    assert et.get("fill_probability") is None
