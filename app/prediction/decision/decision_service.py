"""增量13.2 决策服务（decision_service）：校验 → 风险 → 买卖 → 多周期选择 → 解释 → 持久化。

状态：OK / NA / BLOCKED / INSUFFICIENT_EVIDENCE。

增量13.2 整改：
- P0-02：正式决策可强制绑定预测事件（require_prediction_event）；事件须与 symbol/horizon/model_version/
  feature_version/输入快照/特征快照一致（validate_event_for_formal(expected=...) 重新计算 PIT，绝不信字符串）。
  服务默认 require_prediction_event=False（供内部估算/模拟，结果标 ESTIMATE），正式 API 硬编码强制开启、不可绕过。
- P0-04：require_mae_provenance=True 时，MAE/MFE 必须带完整来源/周期/OOS/成熟度/资格/版本，否则降级 INSUFFICIENT。
- 持久化：PERSISTED / COMPUTED_NOT_PERSISTED / PERSISTENCE_FAILED / PERSISTENCE_PARTIAL（不吞异常、不冒充全部成功）。
- Section 4：horizon_results 携带结构化周期评价字段（缺失为 None，绝不默认 0）。
"""
from __future__ import annotations

import json
import logging
import uuid

from . import formulas as F
from . import risk_analyzer, horizon_selector, decision_builder, decision_repository
from .. import prediction_events as pev
from .schemas import (DECISION_OK, DECISION_NA, DECISION_BLOCKED, DECISION_INSUFFICIENT,
                      FORMULA_VERSION, HORIZON_ORDER)

_log = logging.getLogger(__name__)

_REQUIRED_Q = ("p10", "p25", "p50", "p75", "p90")


def _calib_ok(hpred):
    cs = hpred.get("calibration_status")
    return bool(hpred.get("calibration_ok")) or cs in ("split_conformal_oos_validated",)


def _pit_ok(hpred):
    return hpred.get("pit_status") == "strict_pit_pass"


def validate_prediction(hpred):
    """校验单周期预测：分位/顺序/模型版本/校准/PIT + （若提供）MAE 周期/来源软校验。返回 reasons。"""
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
    mae = hpred.get("expected_mae")
    mae_horizon = hpred.get("mae_horizon")
    if mae is not None and not F._bad_number(mae) and mae_horizon is not None:
        if str(mae_horizon) != str(hpred.get("horizon")):
            reasons.append("mae_horizon_mismatch(%s!=%s)" % (mae_horizon, hpred.get("horizon")))
    mae_source = hpred.get("mae_source")
    if mae_source in ("historical_backfill", "backfill", "in_sample", "historical_non_pit", "synthetic"):
        reasons.append("mae_source_not_oos(%s)" % mae_source)
    return reasons


def _to_snapshot(symbol, base_time, current_price, horizon, ph, cost_cfg, risk_params, pred_snap_id):
    buy = ph.get("buy") or {}
    sell = ph.get("sell") or {}
    risk = ph.get("risk") or {}
    scen = buy.get("scenarios") or {}
    plan = buy.get("buy_price_plan") or {}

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
        "buy_range_low": plan.get("reasonable_buy_low"), "buy_range_high": plan.get("reasonable_buy_high"),
        "max_buy_price": plan.get("max_acceptable_buy_price"), "recommended_buy_price": plan.get("preferred_entry_price"),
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


def _selected_trace(rec_h, per_horizon, selection, event):
    ph = per_horizon.get(rec_h) or {}
    buy = ph.get("buy") or {}
    sell = ph.get("sell") or {}
    plan = buy.get("buy_price_plan") or {}
    return {
        "selected_horizon": rec_h,
        "why_horizon": (selection or {}).get("reason"),
        "rejected_horizons": (selection or {}).get("rejected"),
        "buy_price_plan": plan,
        "why_max_buy_price": "反向求解满足 净收益率≥r_min、最大亏损≤dd_max、净RR≥rr_min、止损可执行(含真实MAE)、"
                             "整手/资金 的最高买入价；超过 max_acceptable_buy_price(=no_buy_above) 不再买入",
        "price_sensitivity": buy.get("price_sensitivity"),
        "stop_price": buy.get("stop_ref"),
        "why_stop": "止损 = 买入价×(1-止损距离)；止损距离受最大亏损上限与真实持有期 MAE 共同约束，非用 P10 冒充",
        "sell_plan": {"breakeven_sell_price": sell.get("breakeven_sell_price"),
                      "preferred_sell_price": sell.get("preferred_sell_price"),
                      "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
                      "stop_loss_price": sell.get("stop_loss_price"),
                      "time_exit_price": sell.get("time_exit_price"), "time_exit_date": sell.get("time_exit_date")},
        "p10_loss": buy.get("p10_risk"),
        "net_profit_breakdown": sell.get("net_profit_breakdown"),
        "scenario_pnl": sell.get("scenario_pnl"),
        "evidence": {
            "model_version": ph.get("model_version"), "feature_version": ph.get("feature_version"),
            "calibration_status": ph.get("calibration_status"), "pit_status": ph.get("pit_status"),
            "prediction_event_id": ph.get("prediction_event_id") or (event or {}).get("prediction_event_id"),
            "mae_provenance": (ph.get("risk") or {}).get("provenance"),
        },
        "reproducible": "净收益=order_buy_cost/order_sell_proceeds 复算；分位/成本/整手均在 trace 与入参中",
    }


def compute_full_decision(symbol, base_time, current_price, horizon_predictions,
                          cost_cfg=None, cost_evidence=None, market_rule_evidence=None,
                          risk_params=None, capital=None, shares=None, board=None, is_st=False,
                          prev_close=None, trade_date=None, persist=True, prediction_snapshot_id=None,
                          prediction_event=None, prediction_event_id=None, require_prediction_event=False,
                          prediction_events=None, require_mae_provenance=False):
    cost_cfg = cost_cfg or F.TradingCostConfig()
    risk_params = dict(risk_params or {})
    if trade_date is None:
        trade_date = str(base_time).split("T")[0] if base_time else None

    # 解析单事件 + 逐周期事件
    single_event = prediction_event
    if single_event is None and prediction_event_id:
        single_event = pev.get_prediction_event(prediction_event_id)
    events_by_h = {}
    for hh, ev in (prediction_events or {}).items():
        if isinstance(ev, str):
            ev = pev.get_prediction_event(ev)
        events_by_h[hh] = ev

    horizon_results = {}
    per_horizon = {}
    for h, hpred0 in (horizon_predictions or {}).items():
        hpred = dict(hpred0); hpred.setdefault("horizon", h)
        reasons = validate_prediction(hpred)
        risk = risk_analyzer.analyze(hpred, risk_params, require_provenance=require_mae_provenance)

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
            # Section 4 结构化周期评价字段（缺失为 None，绝不默认 0）
            "quantiles": {k: hpred.get(k) for k in _REQUIRED_Q},
            "quantile_coverage": hpred.get("quantile_coverage", hpred.get("coverage")),
            "p10_realized_coverage": hpred.get("p10_realized_coverage"),
            "p90_realized_coverage": hpred.get("p90_realized_coverage"),
            "p50_prediction_error": hpred.get("p50_error", hpred.get("p50_prediction_error")),
            "mae": risk.get("mae"), "mfe": risk.get("mfe"),
            "max_drawdown": hpred.get("max_drawdown"),
            "loss_probability": hpred.get("loss_probability"),
            "model_disagreement": hpred.get("model_disagreement"),
            "calibration_status": hpred.get("calibration_status"),
            "mature_sample_count": hpred.get("mature_sample_count"),
            "oos_sample_count": hpred.get("oos_sample_count"),
            "market_regime": hpred.get("market_state", hpred.get("market_regime")),
            "confidence_interval": hpred.get("confidence_interval"),
        }
        per_horizon[h] = {
            "status": status, "validation_reasons": reasons, "risk": risk, "buy": buy, "sell": sell,
            "quantiles": {k: hpred.get(k) for k in _REQUIRED_Q},
            "model_version": hpred.get("model_version"), "feature_version": hpred.get("feature_version"),
            "calibration_status": hpred.get("calibration_status"), "pit_status": hpred.get("pit_status"),
            "prediction_event_id": None,
        }

    # P0-02：逐周期预测事件绑定校验（重新计算 PIT + 绑定一致性）
    event_gate = None
    if require_prediction_event:
        gate_report = {}
        for h in list(per_horizon.keys()):
            ev = events_by_h.get(h) or single_event
            if per_horizon[h]["status"] != DECISION_OK:
                gate_report[h] = {"event_ok": None, "note": "horizon_not_ok"}
                continue
            expected = {"symbol": symbol, "horizon": h,
                        "model_version": per_horizon[h].get("model_version"),
                        "feature_version": per_horizon[h].get("feature_version")}
            ok_ev, issues = pev.validate_event_for_formal(ev, expected=expected)
            gate_report[h] = {"event_ok": ok_ev, "issues": issues,
                              "prediction_event_id": (ev or {}).get("prediction_event_id")}
            if not ok_ev:
                per_horizon[h]["status"] = DECISION_INSUFFICIENT
                per_horizon[h].setdefault("validation_reasons", []).append(
                    "prediction_event_invalid:%s" % ",".join(issues or []))
                horizon_results[h]["status"] = DECISION_INSUFFICIENT
            else:
                per_horizon[h]["prediction_event_id"] = ev.get("prediction_event_id")
        event_gate = {"required": True, "per_horizon": gate_report}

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
        "horizon_results": per_horizon, "per_horizon": per_horizon,
        "selection": selection, "explanation": explanation,
        "cost_config_version": cost_cfg.version, "formula_version": FORMULA_VERSION,
        "risk_params": risk_params,
        "prediction_event_id": (single_event or {}).get("prediction_event_id"),
        "prediction_event_gate": event_gate,
        "result_kind": ("FORMAL_OK" if overall == DECISION_OK else
                        ("ESTIMATE" if not require_prediction_event else "NON_FORMAL")),
    }
    rec_h = selection.get("recommended")
    if rec_h and rec_h in per_horizon:
        decision["calculation_trace"] = _selected_trace(rec_h, per_horizon, selection,
                                                        events_by_h.get(rec_h) or single_event)

    if persist:
        saved, failed = [], []
        for h, ph in per_horizon.items():
            rec = _to_snapshot(symbol, base_time, current_price, h, ph, cost_cfg, risk_params,
                               prediction_snapshot_id)
            ev = events_by_h.get(h) or single_event
            rec["prediction_event_id"] = (ev or {}).get("prediction_event_id")
            rec["input_data_snapshot_id"] = (ev or {}).get("input_data_snapshot_id") if ev else prediction_snapshot_id
            rec["feature_snapshot_id"] = (ev or {}).get("feature_snapshot_id") if ev else None
            try:
                did = decision_repository.save_decision(rec)
                saved.append({"horizon": h, "decision_id": did})
            except Exception as e:  # noqa
                failed.append({"horizon": h, "error": "%s: %s" % (type(e).__name__, str(e)[:300])})
                _log.error("decision snapshot save failed symbol=%s horizon=%s: %s", symbol, h, e)
        decision["decision_ids"] = [s["decision_id"] for s in saved]
        decision["persistence"] = {"saved": saved, "failed": failed, "total": len(per_horizon)}
        if not failed and saved:
            pstatus = "PERSISTED"
        elif not saved and failed:
            pstatus = "PERSISTENCE_FAILED"
        elif saved and failed:
            pstatus = "PERSISTENCE_PARTIAL"
        else:
            pstatus = "COMPUTED_NOT_PERSISTED"
        decision["persistence_status"] = pstatus
        if overall == DECISION_OK and pstatus in ("PERSISTENCE_FAILED", "PERSISTENCE_PARTIAL"):
            decision["persistence_warning"] = "正式 OK 决策存在快照持久化失败，不能视为完整成功"
    else:
        decision["persistence_status"] = "COMPUTED_NOT_PERSISTED"
        decision["persistence"] = {"saved": [], "failed": [], "total": len(per_horizon), "note": "persist=False"}
    return decision


def _get_event(ev_id):
    return pev.get_prediction_event(ev_id)
