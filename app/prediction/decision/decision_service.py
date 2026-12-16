"""增量13 决策服务（decision_service）：校验 → 风险 → 买卖 → 多周期选择 → 解释 → 持久化。

证据充分 → OK；证据不足（MAE/PIT/校准缺失）→ INSUFFICIENT_EVIDENCE；
约束不可满足/成本规则未确认 → BLOCKED；可行但 P10 风险超限 → NA。
"""
from __future__ import annotations

import json
import uuid

from . import formulas as F
from . import risk_analyzer, horizon_selector, decision_builder, decision_repository
from .schemas import (DECISION_OK, DECISION_NA, DECISION_BLOCKED, DECISION_INSUFFICIENT,
                      FORMULA_VERSION, HORIZON_ORDER)

_REQUIRED_Q = ("p10", "p25", "p50", "p75", "p90")


def _calib_ok(hpred):
    cs = hpred.get("calibration_status")
    return bool(hpred.get("calibration_ok")) or cs in ("split_conformal_oos_validated",)


def _pit_ok(hpred):
    return hpred.get("pit_status") == "strict_pit_pass"


def validate_prediction(hpred):
    """校验单周期预测：分位缺失/顺序错误/模型版本/校准/PIT。返回 reasons 列表。"""
    reasons = []
    q = {k: hpred.get(k) for k in _REQUIRED_Q}
    if any(F._bad_number(v) for v in q.values()):
        reasons.append("quantiles_missing")
    else:
        qc = F.validate_quantiles(q["p10"], q["p25"], q["p50"], q["p75"], q["p90"])
        if not qc["ordered"]:
            reasons.append("quantile_order_invalid:%s" % qc["violations"])
    if not hpred.get("model_version"):
        reasons.append("model_version_missing")
    if not _calib_ok(hpred):
        reasons.append("calibration_not_validated")
    if not _pit_ok(hpred):
        reasons.append("pit_not_strict_pass(%s)" % hpred.get("pit_status"))
    return reasons


def _to_snapshot(symbol, base_time, current_price, horizon, ph, cost_cfg, risk_params, pred_snap_id):
    buy = ph.get("buy") or {}
    sell = ph.get("sell") or {}
    risk = ph.get("risk") or {}
    scen = buy.get("scenarios") or {}
    def _nr(k): return ((scen.get(k) or {}).get("net_return"))
    def _pnl(k): return ((scen.get(k) or {}).get("net_pnl"))
    block = buy.get("executable_reasons") or buy.get("reasons") or []
    return {
        "decision_id": "dec-" + uuid.uuid4().hex[:16],
        "symbol": symbol, "base_time": base_time, "current_price": current_price,
        "prediction_snapshot_id": pred_snap_id, "model_version": ph.get("model_version"),
        "feature_version": ph.get("feature_version"), "horizon": horizon,
        "cost_version": getattr(cost_cfg, "version", None),
        "trading_rule_version": risk_params.get("trading_rule_version"),
        "risk_params_json": json.dumps(risk_params, ensure_ascii=False, default=str),
        "formula_version": FORMULA_VERSION,
        "calculation_trace_json": json.dumps(buy.get("solve_trace") or {}, ensure_ascii=False, default=str),
        "buy_range_low": buy.get("buy_low"), "buy_range_high": buy.get("buy_high"),
        "max_buy_price": buy.get("buy_high"), "recommended_buy_price": buy.get("buy_high"),
        "primary_sell_price": sell.get("preferred_sell_price"), "stop_price": buy.get("stop_ref"),
        "take_profit_price": sell.get("take_profit_1"), "breakeven_price": sell.get("breakeven_sell_price"),
        "expected_net_return_p10": _nr("bearish"), "expected_net_return_p50": _nr("base"),
        "expected_net_return_p90": _nr("bullish"),
        "expected_net_profit_p10": _pnl("bearish"), "expected_net_profit_p50": _pnl("base"),
        "expected_net_profit_p90": _pnl("bullish"),
        "mae": risk.get("mae"), "mfe": risk.get("mfe"),
        "risk_reward_ratio": buy.get("net_rr") or risk.get("risk_reward_ratio"),
        "decision_status": ph.get("status"),
        "block_reasons": json.dumps(block, ensure_ascii=False, default=str),
    }


def compute_full_decision(symbol, base_time, current_price, horizon_predictions,
                          cost_cfg=None, cost_evidence=None, market_rule_evidence=None,
                          risk_params=None, capital=None, shares=None, board=None, is_st=False,
                          prev_close=None, trade_date=None, persist=True, prediction_snapshot_id=None):
    cost_cfg = cost_cfg or F.TradingCostConfig()
    risk_params = dict(risk_params or {})
    if trade_date is None:
        trade_date = str(base_time).split("T")[0] if base_time else None

    horizon_results = {}
    per_horizon = {}
    for h, hpred0 in (horizon_predictions or {}).items():
        hpred = dict(hpred0); hpred.setdefault("horizon", h)
        reasons = validate_prediction(hpred)

        # 风险分析（MAE 缺失 → INSUFFICIENT）
        risk = risk_analyzer.analyze(hpred, risk_params)

        # 买入（证据不足/可执行性）
        if reasons:
            buy = {"feasible": False, "decision_status": DECISION_INSUFFICIENT, "reasons": reasons}
        else:
            buy = decision_builder.build_buy(
                current_price, hpred, risk, risk_params, cost_cfg, cost_evidence,
                market_rule_evidence, capital=capital, shares=shares, board=board,
                is_st=is_st, prev_close=prev_close, base_time=base_time)

        shares_used = buy.get("order_shares") or (int(shares) if shares else None)
        sell = None
        if buy.get("buy_high") and shares_used:
            sell = decision_builder.build_sell(buy["buy_high"], hpred, shares_used, cost_cfg,
                                               buy.get("stop_ref"), trade_date=trade_date)

        # 综合状态：正式 OK 需 PIT 合格 + 已校准 + 求解器 READY + 成本/规则证据确认
        evidence_ok = (F.cost_evidence_confirmed(cost_evidence)
                       and F.market_rule_confirmed(market_rule_evidence))
        if reasons:
            status = DECISION_INSUFFICIENT
        elif buy.get("decision_status") == DECISION_NA:
            status = DECISION_NA
        elif buy.get("decision_status") == "READY" and _calib_ok(hpred) and _pit_ok(hpred) and evidence_ok:
            status = DECISION_OK
        elif buy.get("feasible"):
            status = DECISION_INSUFFICIENT
        else:
            status = DECISION_BLOCKED

        bear = ((buy.get("scenarios") or {}).get("bearish") or {}).get("net_return")
        horizon_results[h] = {
            "horizon": h, "buy_status": buy.get("decision_status"),
            "net_return": buy.get("net_return"), "net_rr": buy.get("net_rr"),
            "bearish_net": bear, "reliability": hpred.get("sample_count"),
            "status": status, "reason": buy.get("reason"),
        }
        per_horizon[h] = {
            "status": status, "validation_reasons": reasons, "risk": risk, "buy": buy, "sell": sell,
            "quantiles": {k: hpred.get(k) for k in _REQUIRED_Q},
            "model_version": hpred.get("model_version"), "feature_version": hpred.get("feature_version"),
            "calibration_status": hpred.get("calibration_status"), "pit_status": hpred.get("pit_status"),
        }

    selection = horizon_selector.select(horizon_results)
    if any(r["status"] == DECISION_OK for r in horizon_results.values()):
        overall = DECISION_OK
    elif not horizon_results:
        overall = DECISION_BLOCKED
    elif any(r["status"] == DECISION_NA for r in horizon_results.values()):
        overall = DECISION_NA
    else:
        overall = DECISION_INSUFFICIENT

    explanation = decision_builder.build_explanation(symbol, current_price, horizon_results, selection,
                                                     risk_params, cost_cfg)
    decision = {
        "status": overall, "symbol": symbol, "base_time": base_time, "current_price": current_price,
        "horizon_results": per_horizon, "selection": selection, "explanation": explanation,
        "cost_config_version": cost_cfg.version, "formula_version": FORMULA_VERSION,
        "risk_params": risk_params,
    }
    if persist:
        ids = []
        for h, ph in per_horizon.items():
            rec = _to_snapshot(symbol, base_time, current_price, h, ph, cost_cfg, risk_params,
                               prediction_snapshot_id)
            try:
                ids.append(decision_repository.save_decision(rec))
            except Exception:
                pass
        decision["decision_ids"] = ids
    return decision
