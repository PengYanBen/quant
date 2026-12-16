"""第六轮整改回归：代码审查报告 P0-03（证据绑定）/ P0-04（卖出/退出决策）新增能力。

覆盖：
- P0-04：solve_buy_range 现在输出完整 exit_plan（止盈1/2、优先卖出、止损、时间退出、保本价），
  缺 P75/P90 时 status=insufficient_evidence 而不伪造。
- P0-03：交易成本证据与 MarketRuleEvidence 必须与实际参与计算的 cfg/board/is_st 一致；
  不一致（费率、板块）时 executable=False 并给出 *_mismatch 原因。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.decision import formulas as F

FEAS = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
            dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


def _mre(board="main", st=""):
    return F.MarketRuleEvidence(exchange="SSE", board=board, security_type="stock", st_status=st,
                                price_limit_rule_version="v1", effective_date="2026-01-01",
                                data_source="manual")


def _ce(**kw):
    base = dict(broker_or_account_source="t", commission_rate=0.00025, commission_min=5.0,
                stamp_tax_rate=0.0005, transfer_fee_rate=0.00001, config_version="v1",
                effective_date="2026-01-01", confirmed_status="broker_verified")
    base.update(kw)
    return F.TradingCostEvidence(**base)


# ---------------- P0-04：卖出/退出决策 ----------------
def test_p0_04_exit_plan_ready():
    r = F.solve_buy_range(horizon_days=3, **FEAS)
    ep = r["exit_plan"]
    assert ep["status"] == "ready"
    assert ep["take_profit_1"] == 120.0            # P75
    assert ep["take_profit_2"] == 130.0            # P90
    assert ep["preferred_sell_price"] == 110.0     # P50
    assert ep["stop_loss_price"] is not None
    assert ep["breakeven_sell_price"] is not None and ep["breakeven_sell_price"] > 0
    assert r["decision_status"] in ("READY", "ESTIMATE_ONLY")


def test_p0_04_exit_plan_insufficient_without_p75_p90():
    r = F.solve_buy_range(p0=100, p50=110, p10=90, r_min=0.03, dd_max_ratio=0.08,
                          vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)
    ep = r["exit_plan"]
    assert ep["status"] == "insufficient_evidence"
    assert any("take_profit_1" in x for x in ep["reasons"])


def test_p0_04_build_exit_plan_direct():
    ep = F.build_exit_plan(100.0, {"p50": 110, "p75": 120, "p90": 130}, 1000,
                           F.TradingCostConfig(), 95.0, horizon_days=3)
    assert ep["status"] == "ready" and ep["take_profit_1"] == 120 and ep["take_profit_2"] == 130
    partial = F.build_exit_plan(100.0, {"p50": 110}, 1000, F.TradingCostConfig(), 95.0)
    assert partial["status"] == "insufficient_evidence"


# ---------------- P0-03：证据与计算配置绑定 ----------------
def test_p0_03_evidence_binding_functions():
    cfg = F.TradingCostConfig()
    ok, iss = F.cost_evidence_binding(_ce(), cfg)
    assert ok and not iss
    ok2, iss2 = F.cost_evidence_binding(_ce(commission_rate=0.001), cfg)
    assert not ok2 and any("commission_rate" in x for x in iss2)
    ok3, _ = F.market_rule_matches(_mre("main"), "main", False, "stock")
    assert ok3
    ok4, iss4 = F.market_rule_matches(_mre("main"), "chinext", False, "stock")
    assert not ok4 and any("board_mismatch" in x for x in iss4)


def test_p0_03_mismatched_cost_evidence_not_executable():
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_mre("main"), cost_evidence=_ce(commission_rate=0.001),
                          entry_rule={"entry_lower_bound": 85}, **FEAS)
    assert r["executable"] is False
    assert any("trading_cost_evidence_mismatch" in x for x in r["executable_reasons"])


def test_p0_03_board_mismatch_not_executable():
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="chinext", cfg=cfg,
                          market_rule_evidence=_mre("main"), cost_evidence=_ce(),
                          entry_rule={"entry_lower_bound": 85}, **FEAS)
    assert r["executable"] is False
    assert any("market_rule_evidence_mismatch" in x for x in r["executable_reasons"])


def test_p0_03_matching_evidence_executable():
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_mre("main"), cost_evidence=_ce(),
                          entry_rule={"entry_lower_bound": 85}, **FEAS)
    assert r["executable"] is True and r["decision_status"] == "READY"
