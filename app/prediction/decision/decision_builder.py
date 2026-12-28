"""增量13.2 买卖决策构建（decision_builder）：复用 formulas 数学层，禁止重造成本/价格公式。

Section 3 买卖价格拆分（本增量重点）：
- build_buy：在 solve_buy_range 之上拆出
    reasonable_buy_low / reasonable_buy_high / preferred_entry_price /
    max_acceptable_buy_price / no_buy_above_price（不再把 buy_high 同时当推荐价）。
  P0-02/P0-04 语义保留：max_acceptable_loss_ratio / P10 缺失 → INSUFFICIENT（不得缺省通过）。
- build_sell：build_exit_plan（保本/优先/止盈1/止盈2/止损/时间退出）+ 每情景(P10/P50/P90)
  毛利/双边成本明细/净利润/净收益率 + time_exit_price + 风险提示。
- 净收益全部经 formulas.order_buy_cost/order_sell_proceeds 计算，可由 calculation_trace 重算。
"""
from __future__ import annotations

from . import formulas as F
from . import field_diagnostics as FD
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


def _buy_price_plan(r):
    """Section 3 / 增量13.3 P1：拆出 legal 涨跌停边界 / reasonable 合理区间 / preferred / max / no_buy。

    - legal_price_limit_low/high：交易合法边界（涨跌停），**不是买入价值判断**。
    - reasonable_buy_high：= 求解出的最高可行买入价；reasonable_buy_low：缺价值/入场模型依据时返回 null
      （不得用涨跌停下沿或其他价格冒充合理买入下限）。
    - preferred_entry_price：缺经验证的入场价值/成交概率模型 → null（**不得直接等于最高可接受价**）。
    - max_acceptable_buy_price = no_buy_above_price = 求解最高可行价。
    """
    pli = r.get("price_limit_info") or {}
    legal_low = pli.get("lower"); legal_high = pli.get("upper")
    if not r.get("feasible"):
        return {"legal_price_limit_low": legal_low, "legal_price_limit_high": legal_high,
                "reasonable_buy_low": None, "reasonable_buy_high": None,
                "preferred_entry_price": None, "max_acceptable_buy_price": None,
                "no_buy_above_price": None, "status": "infeasible",
                "preferred_entry_price_reason": "no_feasible_price",
                "reasonable_buy_low_reason": "no_feasible_price", "basis": r.get("reason")}
    bh = r.get("buy_high")
    _entry_ok = bool(r.get("entry_range_status") == "ok" and r.get("buy_low") is not None)
    return {
        "legal_price_limit_low": legal_low, "legal_price_limit_high": legal_high,
        "reasonable_buy_low": (r.get("buy_low") if _entry_ok else None),
        "reasonable_buy_low_reason": (None if _entry_ok else
                                      "no_entry_value_model: 缺经验证的价格路径/成交概率/入场价值模型，"
                                      "不以涨跌停下沿或其它价格冒充合理买入下限"),
        "reasonable_buy_high": bh,
        "preferred_entry_price": (r.get("buy_low") if _entry_ok else None),
        "preferred_entry_price_reason": (None if _entry_ok else
                                         "no_validated_entry_model: 缺经验证的入场价值/成交概率模型，"
                                         "首选挂单价返回 null，不以最高可接受价或区间中点冒充"),
        "max_acceptable_buy_price": bh,
        "no_buy_above_price": bh,
        "status": ("entry_range_ready" if _entry_ok else "max_acceptable_only"),
        "basis": "反向求解满足 净收益率≥r_min、最大亏损≤dd_max、净RR≥rr_min、止损可执行(含真实MAE)、"
                 "整手/资金 的最高买入价 = 最高可接受买入价 = 超过此价不再买入；合理区间下限/首选挂单价需价值/入场模型依据，缺失则 null。",
        "note": "涨跌停是交易合法边界(legal_price_limit_low/high)，不是买入价值判断。",
    }


def _net_profit_breakdown(buy_price, sell_price, shares, cost_cfg):
    """单情景完整净收益明细（毛利/双边成本逐项/净利润/净收益率），可由 inputs 重算。"""
    b = F.order_buy_cost(int(shares), buy_price, cost_cfg)
    s = F.order_sell_proceeds(int(shares), sell_price, cost_cfg)
    if not b.get("valid") or not s.get("valid"):
        return None
    gross = (float(sell_price) - float(buy_price)) * int(shares)
    net = s["net_proceeds"] - b["total_cost"]
    return {
        "expected_sell_price": round(float(sell_price), 4),
        "gross_profit": round(gross, 4),
        "commission_buy": b.get("commission"), "commission_sell": s.get("commission"),
        "stamp_tax": s.get("stamp_tax"),
        "transfer_fee_buy": b.get("transfer"), "transfer_fee_sell": s.get("transfer"),
        "buy_slippage": b.get("slippage"), "sell_slippage": s.get("slippage"),
        "fixed_fee": b.get("fixed"),
        "total_cost": round(b.get("fees", 0.0) + s.get("fees", 0.0), 4),
        "net_profit": round(net, 4),
        "net_return": (round(net / b["total_cost"], 6) if b["total_cost"] else None),
        "buy_amount": b.get("total_cost"), "sell_amount": s.get("amount"),
        "shares": int(shares), "buy_price": round(float(buy_price), 4),
    }


def _build_buy(current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
              market_rule_evidence, capital=None, shares=None, board=None, is_st=False,
              prev_close=None, base_time=None):
    rp = risk_params or {}
    if risk.get("status") == DECISION_INSUFFICIENT:
        return {"feasible": False, "decision_status": DECISION_INSUFFICIENT,
                "reasons": risk.get("reasons"),
                "p10_risk": {"result": "INSUFFICIENT_EVIDENCE", "check": "risk_evidence_missing"},
                "buy_price_plan": _buy_price_plan({"feasible": False, "reason": "risk_evidence_missing"}),
                "buy_reason": "风险证据不足（持有期 MAE 缺失），不假装无不利波动"}
    # P0-02（本轮）：涨跌停合法下沿(legal_price_limit_low)只是交易合法边界，**不是**合理入场价值依据。
    # 禁止把它当作 entry_lower_bound（否则"仅有合法下沿"就会满足 executable/READY，与 reasonable_buy_low=null 矛盾）。
    # 仅当存在"经验证的入场模型给出 validated_entry_low"时才建立 entry_rule；否则 buy_low=None，不进入可执行/READY。
    _validated_entry_low = hpred.get("validated_entry_low")
    if (_validated_entry_low is not None and not F._bad_number(_validated_entry_low)
            and float(_validated_entry_low) > 0):
        _entry_rule = {"entry_lower_bound": float(_validated_entry_low),
                       "evidence": "validated_entry_model"}
    else:
        _entry_rule = None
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
            "calibration_version": hpred.get("calibration_version"),
            "calibration_status": hpred.get("calibration_status"),
            "prediction_timestamp": hpred.get("base_time") or base_time,
            "prediction_status": hpred.get("pit_status"),
        })

    # P0（本轮）：把所选 MAE 风险分位来源与计算轨迹透传到买入结果（供报告追溯 P75/P90 如何影响止损/买入）
    r["mae_risk_provenance"] = {
        "mae_is_risk_quantile": risk.get("mae_is_risk_quantile"),
        "mae_quantile_used": risk.get("mae_quantile_used"),
        "mae_quantile_value": risk.get("mae_quantile_value"),
        "mae_sample_count": risk.get("mae_sample_count"),
        "mae_sample_period": risk.get("mae_sample_period"),
        "mae_calculation_version": risk.get("mae_calculation_version"),
        "mae_oos_status": (risk.get("provenance") or {}).get("oos_status"),
        "mae_pit_qualification": (risk.get("provenance") or {}).get("pit_qualification"),
        "mae_pctl_used": r.get("mae_pctl_used"),
    }
    # Section 3：价格拆分 + 敏感度（可加，供前端/契约使用）
    r["buy_price_plan"] = _buy_price_plan(r)
    if r.get("feasible"):
        r["price_sensitivity"] = _price_sensitivity(r, hpred, cost_cfg)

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
    # 增量13.4 P1：P10/P50/P90 独立情景；期望收益不得用 P50 冒充。
    _sc = r.get("scenarios") or {}
    _bear = _sc.get("bearish") or {}; _base = _sc.get("base") or {}; _bull = _sc.get("bullish") or {}
    r["p10_net_return"] = _bear.get("net_return"); r["p50_net_return"] = _base.get("net_return"); r["p90_net_return"] = _bull.get("net_return")
    r["p10_net_profit"] = _bear.get("net_pnl"); r["p50_net_profit"] = _base.get("net_pnl"); r["p90_net_profit"] = _bull.get("net_pnl")
    # net_return 是 P50 情景净收益（明确非期望）；期望收益仅在完整概率分布/有依据 OOS 权重下才计算
    _has_full_dist = bool(r.get("distribution_method") and r.get("distribution_weights"))
    r["expected_net_return"] = (r.get("expected_net_return") if _has_full_dist else None)
    r["expected_net_profit"] = (r.get("expected_net_profit") if _has_full_dist else None)
    r["expected_basis"] = ("full_distribution" if _has_full_dist
                           else "insufficient_distribution_evidence_null")
    return r


def build_buy(current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
              market_rule_evidence, capital=None, shares=None, board=None, is_st=False,
              prev_close=None, base_time=None):
    """Run the unchanged solver and attach per-field evidence diagnostics."""
    result = _build_buy(
        current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
        market_rule_evidence, capital=capital, shares=shares, board=board, is_st=is_st,
        prev_close=prev_close, base_time=base_time)
    plan = result.get("buy_price_plan") or {}
    # Aliases are read only by diagnostics/API projection; solver values stay intact.
    diagnostic_buy = {
        **result,
        "reasonable_buy_low": result.get("buy_low"),
        "reasonable_buy_high": plan.get("reasonable_buy_high"),
        "preferred_entry_price": plan.get("preferred_entry_price"),
        "max_acceptable_buy_price": result.get("buy_high"),
    }
    contract = hpred.get("date_contract") or {
        "entry_date": hpred.get("entry_date_planned"),
        "earliest_exit_date": hpred.get("earliest_exit_date"),
        "prediction_target_date": hpred.get("target_date"),
        "planned_exit_date": hpred.get("planned_exit_date"),
        "holding_horizon": hpred.get("holding_horizon"),
        "tradable": hpred.get("tradable"),
        "date_match": hpred.get("date_match"),
    }
    diag = FD.diagnose_fields(
        risk=risk, buy=diagnostic_buy, sell={}, horizon=hpred.get("horizon"),
        date_contract=contract, oos=hpred.get("oos_provenance") or {},
        calibration={"status": hpred.get("calibration_status")},
        entry_validation=hpred.get("entry_validation") or {},
        expected_distribution=bool(result.get("distribution_method")
                                   and result.get("distribution_weights")))
    result["field_status"] = diag["field_status"]
    result["blocked_fields"] = {
        k: v for k, v in diag["blocked_fields"].items() if k.startswith("buy.")
    }
    result["date_contract"] = contract
    return result


def build_sell(buy_price, hpred, shares, cost_cfg, stop_ref, trade_date=None,
               risk=None, buy=None, date_contract=None, oos=None, calibration=None):
    plan = F.build_exit_plan(
        buy_price,
        {"p50": hpred.get("p50"), "p75": hpred.get("p75"), "p90": hpred.get("p90")},
        shares, cost_cfg, stop_ref,
        horizon_days=hpred.get("horizon_days"), time_exit_date=hpred.get("target_date"),
        trade_date=trade_date)
    pnl = {}
    breakdown = {}
    for key in ("p10", "p50", "p90"):
        pr = hpred.get(key)
        if pr is not None and not F._bad_number(pr) and shares:
            _p = F.order_net_pnl(int(shares), buy_price, float(pr), cost_cfg)
            pnl[key] = ({"terminal_price": round(float(pr), 4),
                         "net_return": _p.get("net_return"), "net_pnl": _p.get("net_pnl")}
                        if _p.get("valid") else None)
            breakdown[key] = _net_profit_breakdown(buy_price, float(pr), int(shares), cost_cfg)
        else:
            pnl[key] = None
            breakdown[key] = None
    plan["scenario_pnl"] = pnl
    plan["net_profit_breakdown"] = breakdown
    # Section 3：时间退出情景价（取 P50 终点作为持有到期名义退出价，不代表一定成交）
    plan["time_exit_price"] = plan.get("preferred_sell_price")
    # P1-04：持有期/退出风险提示（诚实声明，不伪造可成交性/最低价）
    plan["risk_notes"] = {
        "gap_risk": "止损可能跳空成交，实际亏损可能大于止损价名义亏损",
        "limit_move_unfillable": "跌停/涨停时可能无法成交，止盈/止损不保证执行",
        "t_plus_1": "A股 T+1：当日买入的股份次一交易日方可卖出",
        "same_day_tp_sl": "止盈与止损同日触发时采用保守顺序（先按止损成交处理）",
        "p10_not_lowest": "P10 为持有期终点悲观情景价，不代表持有期间最低价",
        "stop_unfillable": "止损价不保证成交（跳空/跌停可能无法卖出，实际亏损可能更大）",
        "touch_probability_unverified": "止盈价触及概率未经验证，P50/P75/P90 仅为情景价，非承诺成交价",
    }
    plan["conservative_fill_order"] = "stop_loss_before_take_profit_on_same_day"
    # §四（本轮）：把现有分批卖出数学 build_exit_tranches 接入正式 sell 结果，不新增平行数学/引擎。
    # 无真实 OOS 路径回放时 recommended_ratio 必须为 null；不硬编码 50/50、不编造成交概率。
    _et_plan = hpred.get("exit_tranches_plan")
    try:
        if _et_plan:
            plan["exit_tranches"] = F.build_exit_tranches(
                buy_price, int(shares), _et_plan, cost_cfg, buy_date=trade_date)
        else:
            plan["exit_tranches"] = {
                "status": "BLOCKED",
                "recommended_ratio": None,
                "reason": ("no_oos_path_replay：无真实 OOS 路径回放，不给出推荐分批比例；"
                           "如需情景计算请显式提供 exit_tranches_plan=[{price,ratio},...]"),
                "wired_via": "formulas.build_exit_tranches",
                "fill_probability": None,
                "fill_assumption": "触价即成交仅为估算情景，非真实成交；未建模成交概率",
            }
    except Exception as _e:
        plan["exit_tranches"] = {"status": "error",
                                  "reason": "%s:%s" % (type(_e).__name__, str(_e)[:160])}
    plan["take_profit_2_verified"] = bool(
        hpred.get("take_profit_2_validation_status") == "VERIFIED")
    plan["tp2_validation_status"] = (
        hpred.get("take_profit_2_validation_status") or "BLOCKED")
    contract = date_contract or hpred.get("date_contract") or {}
    buy_plan = (buy or {}).get("buy_price_plan") or {}
    diagnostic_buy = {
        **(buy or {}),
        "reasonable_buy_low": (buy or {}).get("buy_low", buy_plan.get("reasonable_buy_low")),
        "preferred_entry_price": buy_plan.get("preferred_entry_price"),
        "max_acceptable_buy_price": (buy or {}).get("buy_high", buy_plan.get("max_acceptable_buy_price")),
    }
    entry_block = None
    if (buy or {}).get("p10_risk_ok") is False or (buy or {}).get("decision_status") in (
            "NA", "BLOCKED", "INSUFFICIENT_EVIDENCE"):
        entry_block = FD.buy_failure_code(buy)
    diag = FD.diagnose_fields(
        risk=risk or {}, buy=diagnostic_buy, sell=plan, horizon=hpred.get("horizon"),
        date_contract=contract, oos=oos or hpred.get("oos_provenance") or {},
        calibration=calibration or {"status": hpred.get("calibration_status")},
        entry_validation=hpred.get("entry_validation") or {},
        expected_distribution=bool((buy or {}).get("distribution_method")
                                   and (buy or {}).get("distribution_weights")),
        entry_block_code=entry_block)
    plan["field_status"] = diag["field_status"]
    plan["blocked_fields"] = diag["blocked_fields"]
    plan["date_contract"] = contract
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
