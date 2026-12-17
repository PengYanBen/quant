"""增量13.1 买卖决策构建（decision_builder）：复用 formulas 数学层，禁止重造成本/价格公式。

- build_buy：solve_buy_range（含真实 MAE）+ P0-02 P10 最大亏损**硬约束**复核：
    * 缺失 ``max_acceptable_loss_ratio`` → INSUFFICIENT_EVIDENCE（绝不缺省自动通过）；
    * P10 悲观情景缺失 → INSUFFICIENT_EVIDENCE（不得视为通过）；
    * P10 净收益 < -|最大亏损上限| → NA（拒绝推荐）；并保存实际 P10/上限/差值/校验结果；
  + P1-03 买入价 tick / +1% / +2% 敏感度（净收益随买入价变化）。
- build_sell：build_exit_plan + 各情景（P10/P50/P90 终点）净利润 + P1-04 风险提示
  （跳空、涨跌停不可成交、T+1、同日止盈止损保守顺序；P10≠持有期最低价）。
- build_explanation：逐项可追溯依据（周期比较、买入区间来源、风险）。

注意：P10 是「持有期终点」悲观情景价（用于净收益情景），与「持有路径 MAE」（用于止损距离）
是不同概念，禁止混用（P0-02）。
"""
from __future__ import annotations

from . import formulas as F
from .schemas import (DECISION_OK, DECISION_NA, DECISION_BLOCKED, DECISION_INSUFFICIENT, FORMULA_VERSION)


def _price_sensitivity(r, hpred, cost_cfg):
    """P1-03：买入价每提高一个 tick / 1% / 2% 对净收益的影响（同一 P50 目标、同一成本配置）。"""
    if not (r.get("feasible") and r.get("buy_high") and r.get("order_shares")):
        return None
    try:
        bh = float(r["buy_high"]); n = int(r["order_shares"]); tick = float(cost_cfg.tick_size)
        p50 = hpred.get("p50")
        points = [("buy_high", bh), ("+1tick", F.align_tick(bh + tick, tick)),
                  ("+1%", round(bh * 1.01, 4)), ("+2%", round(bh * 1.02, 4))]
        out = []
        base_nr = None
        for label, bp in points:
            nr = F._order_net_return(n, bp, p50, cost_cfg) if p50 is not None else None
            if label == "buy_high":
                base_nr = nr
            out.append({"label": label, "buy_price": round(bp, 4),
                        "net_return": (round(nr, 6) if nr is not None else None)})
        return {"points": out,
                "base_net_return": (round(base_nr, 6) if base_nr is not None else None),
                "note": "同一 P50 目标与成本下，买入价越高净收益越低；越接近约束边界越易转为不可行。"}
    except Exception:
        return None


def build_buy(current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
              market_rule_evidence, capital=None, shares=None, board=None, is_st=False,
              prev_close=None, base_time=None):
    rp = risk_params or {}
    if risk.get("status") == DECISION_INSUFFICIENT:
        return {"feasible": False, "decision_status": DECISION_INSUFFICIENT,
                "reasons": risk.get("reasons"),
                "p10_risk": {"result": "INSUFFICIENT_EVIDENCE", "check": "risk_evidence_missing"},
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

    # ===== P0-02：P10 最大亏损硬约束（缺失不得自动通过；P10 缺失不得视为通过）=====
    bear = ((r.get("scenarios") or {}).get("bearish") or {}).get("net_return")
    maxloss_raw = rp.get("max_acceptable_loss_ratio")
    p10_present = (bear is not None and not F._bad_number(bear))
    maxloss_valid = (maxloss_raw is not None and not F._bad_number(maxloss_raw)
                     and abs(float(maxloss_raw)) > 0)
    _detail = {
        "p10_net_return": (float(bear) if p10_present else None),
        "max_acceptable_loss_ratio": (float(maxloss_raw) if maxloss_valid else None),
        "loss_ceiling": (-abs(float(maxloss_raw)) if maxloss_valid else None),
        "p10_present": p10_present, "maxloss_valid": maxloss_valid,
        "check": None, "diff": None, "result": None,
        "note": "P10=持有期终点悲观情景；MAE=持有路径最大不利变动（止损用），两者不混用",
    }
    if r.get("feasible"):
        r["price_sensitivity"] = _price_sensitivity(r, hpred, cost_cfg)
    if not maxloss_valid:
        r["p10_risk_ok"] = False
        r["p10_risk"] = {**_detail, "check": "maxloss_missing", "result": "INSUFFICIENT_EVIDENCE"}
        if r.get("feasible"):
            r["decision_status"] = DECISION_INSUFFICIENT
            r["reason"] = ("max_acceptable_loss_ratio_missing: 正式决策必须显式提供最大可接受亏损比例，"
                           "禁止缺省自动通过风险检查")
        return r
    if not p10_present:
        r["p10_risk_ok"] = False
        r["p10_risk"] = {**_detail, "check": "p10_missing", "result": "INSUFFICIENT_EVIDENCE"}
        if r.get("feasible"):
            r["decision_status"] = DECISION_INSUFFICIENT
            r["reason"] = "p10_missing: P10 悲观情景净收益缺失，不能视为通过最大亏损检查"
        return r
    _ceiling = -abs(float(maxloss_raw))
    _diff = float(bear) - _ceiling
    p10_ok = float(bear) >= _ceiling - 1e-12
    r["p10_risk_ok"] = p10_ok
    r["p10_risk"] = {**_detail, "check": "p10_net_return_vs_maxloss",
                     "diff": round(_diff, 6), "result": ("PASS" if p10_ok else "FAIL")}
    if r.get("feasible") and not p10_ok:
        r["decision_status"] = DECISION_NA
        r["reason"] = "p10_bearish_net(%s) 超过最大可接受亏损(%s)，拒绝推荐" % (bear, _ceiling)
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
    # P1-04：持有期/退出风险提示（诚实声明，不伪造可成交性/最低价）
    plan["risk_notes"] = {
        "gap_risk": "止损可能跳空成交，实际亏损可能大于止损价名义亏损",
        "limit_move_unfillable": "跌停/涨停时可能无法成交，止盈/止损不保证执行",
        "t_plus_1": "A股 T+1：当日买入的股份次一交易日方可卖出",
        "same_day_tp_sl": "止盈与止损同日触发时采用保守顺序（先按止损成交处理）",
        "p10_not_lowest": "P10 为持有期终点悲观情景价，不代表持有期间最低价",
    }
    plan["conservative_fill_order"] = "stop_loss_before_take_profit_on_same_day"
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
        "selection_rejected": (selection or {}).get("rejected"),
        "simulated_candidates": (selection or {}).get("simulated_candidates"),
        "risk_params": risk_params,
        "buy_range_basis": "反向求解：在 [涨跌停/报价单位] 内逐 tick 求解满足 净收益率≥r_min、最大亏损≤dd_max、"
                           "净风险收益比≥rr_min、止损可执行(含真实MAE)、整手/资金 的最高买入价(P50中位约束)；"
                           "P10 悲观情景超最大可接受亏损则拒绝推荐。",
        "evidence_insufficient_note": "凡 status 非 OK 的周期，均因 PIT/校准/MAE/成本/规则/风险等证据不足或约束不可满足，"
                                      "不得作为正式买卖建议。",
    }
