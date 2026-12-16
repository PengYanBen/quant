"""增量13 买卖决策构建（decision_builder）：复用 formulas 数学层，禁止重造成本/价格公式。

- build_buy：solve_buy_range（含真实 MAE）+ P10 悲观净收益风控复核（P50 达标但 P10 超限 → NA 拒绝推荐）。
- build_sell：build_exit_plan + 各情景（P10/P50/P90 终点）净利润。
- build_explanation：逐项可追溯依据（周期比较、买入区间来源、风险）。
"""
from __future__ import annotations

from . import formulas as F
from .schemas import (DECISION_OK, DECISION_NA, DECISION_BLOCKED, DECISION_INSUFFICIENT, FORMULA_VERSION)


def build_buy(current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
              market_rule_evidence, capital=None, shares=None, board=None, is_st=False,
              prev_close=None, base_time=None):
    rp = risk_params or {}
    if risk.get("status") == DECISION_INSUFFICIENT:
        return {"feasible": False, "decision_status": DECISION_INSUFFICIENT,
                "reasons": risk.get("reasons"),
                "buy_reason": "风险证据不足（持有期 MAE 缺失），不假装无不利波动"}
    # 买入区间下限 = 涨跌停带下沿（基于 prev_close 与板块涨跌停规则，非固定折扣）；供 solve_buy_range 建立 buy_low
    _ref = prev_close if (prev_close is not None and not F._bad_number(prev_close) and float(prev_close) > 0) else current_price
    _limit = F._limit_pct(board, is_st, cost_cfg, cost_cfg.security_type)
    _floor = F.align_tick(max(float(_ref) * (1 - _limit), cost_cfg.tick_size), cost_cfg.tick_size)
    _entry_rule = {"entry_lower_bound": _floor, "evidence": "limit_band_floor"}
    r = F.solve_buy_range(
        p0=current_price, p50=hpred.get("p50"), p10=hpred.get("p10"),
        p25=hpred.get("p25"), p75=hpred.get("p75"), p90=hpred.get("p90"),
        r_min=rp.get("r_min", 0.02), dd_max_ratio=rp.get("dd_max_ratio", 0.08),
        vol_h=(risk.get("volatility") if risk.get("volatility") is not None else 0.03),
        alpha=rp.get("alpha", 1.5), rr_min=rp.get("rr_min", 1.5),
        gap_ratio=rp.get("gap_ratio", 0.0), min_stop_dist=rp.get("min_stop_dist", 0.03),
        capital=capital, shares=shares, cfg=cost_cfg, mae_pctl=risk.get("mae"),
        board=board, is_st=is_st, prev_close=prev_close,
        market_rule_evidence=market_rule_evidence, cost_evidence=cost_evidence,
        horizon_days=hpred.get("horizon_days"), time_exit_date=hpred.get("target_date"),
        entry_rule=_entry_rule,
        prediction_meta={
            "source_model": hpred.get("model_name") or "multi_horizon",
            "model_version": hpred.get("model_version"),
            "horizon": hpred.get("horizon"),
            "calibration_version": hpred.get("calibration_status"),
            "prediction_timestamp": hpred.get("base_time") or base_time,
            "prediction_status": hpred.get("pit_status"),
        })
    # P10 悲观情景风控复核：P50 达标但 P10 超最大可接受亏损 → 拒绝推荐（NA）
    bear = ((r.get("scenarios") or {}).get("bearish") or {}).get("net_return")
    maxloss = rp.get("max_acceptable_loss_ratio")
    p10_ok = not (bear is not None and maxloss is not None and bear < -abs(float(maxloss)))
    r["p10_risk_ok"] = p10_ok
    if r.get("feasible") and not p10_ok:
        r["decision_status"] = DECISION_NA
        r["reason"] = "p10_bearish_net(%s) 超过最大可接受亏损(%s)，拒绝推荐" % (bear, -abs(float(maxloss)))
    return r


def build_sell(buy_price, hpred, shares, cost_cfg, stop_ref, trade_date=None):
    plan = F.build_exit_plan(
        buy_price,
        {"p50": hpred.get("p50"), "p75": hpred.get("p75"), "p90": hpred.get("p90")},
        shares, cost_cfg, stop_ref,
        horizon_days=hpred.get("horizon_days"), time_exit_date=hpred.get("target_date"),
        trade_date=trade_date)
    pnl = {}
    for key in ("p10", "p50", "p90"):
        pr = hpred.get(key)
        if pr is not None and not F._bad_number(pr) and shares:
            _p = F.order_net_pnl(int(shares), buy_price, float(pr), cost_cfg)
            pnl[key] = ({"terminal_price": round(float(pr), 4),
                         "net_return": _p.get("net_return"), "net_pnl": _p.get("net_pnl")}
                        if _p.get("valid") else None)
        else:
            pnl[key] = None
    plan["scenario_pnl"] = pnl
    return plan


def build_explanation(symbol, current_price, horizon_results, selection, risk_params, cost_cfg):
    return {
        "symbol": symbol, "current_price": current_price,
        "formula_version": FORMULA_VERSION,
        "cost_config_version": getattr(cost_cfg, "version", None),
        "horizon_comparison": {
            h: {"net_return": r.get("net_return"), "net_rr": r.get("net_rr"),
                "bearish_net": r.get("bearish_net"), "buy_status": r.get("buy_status"),
                "status": r.get("status"), "reason": r.get("reason")}
            for h, r in (horizon_results or {}).items()},
        "selected_horizon": (selection or {}).get("recommended"),
        "why_selected": (selection or {}).get("reason"),
        "risk_params": risk_params,
        "buy_range_basis": "反向求解：在 [涨跌停/报价单位] 内逐 tick 求解满足 净收益率≥r_min、最大亏损≤dd_max、"
                           "净风险收益比≥rr_min、止损可执行(含真实MAE)、整手/资金 的最高买入价(P50中位约束)；"
                           "P10 悲观情景超最大可接受亏损则拒绝推荐。",
    }
