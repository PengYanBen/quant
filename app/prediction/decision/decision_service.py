"""增量13.1 决策服务（decision_service）：校验 → 风险 → 买卖 → 多周期选择 → 解释 → 持久化。

状态：证据充分 → OK；证据不足（MAE/PIT/校准/P10/最大亏损缺失）→ INSUFFICIENT_EVIDENCE；
约束不可满足/成本规则未确认 → BLOCKED；可行但 P10 悲观风险超过最大可接受亏损 → NA。

增量13.1 整改：
- P0-02：max_acceptable_loss_ratio / P10 缺失由 decision_builder 判为 INSUFFICIENT（不再缺省通过）。
- P0-03：可选绑定「预测事件」（prediction_events）；require_prediction_event 时无有效事件 → 降级 INSUFFICIENT。
- P0-04：持久化返回 PERSISTED / COMPUTED_NOT_PERSISTED / PERSISTENCE_FAILED / PERSISTENCE_PARTIAL，
  不吞异常、不把「部分保存」当成「全部已保存」，正式 OK 决策持久化失败会显式告警。
- P1-02：MAE/MFE 证据质量校验（周期不匹配/历史回填冒充样本外 → 拒绝正式）。
- P1-05：为选中周期输出机器可读 calculation_trace（为什么选周期/买入区间/最高买入价/止损/目标价/P10 亏损等）。
"""
from __future__ import annotations

import json
import logging
import uuid

from . import formulas as F
from . import risk_analyzer, horizon_selector, decision_builder, decision_repository
from .. import prediction_events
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
    """校验单周期预测：分位缺失/顺序错误/模型版本/校准/PIT + P1-02 MAE 证据质量。返回 reasons 列表。"""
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

    # P1-02：MAE/MFE 证据质量——周期不匹配不得复用；历史回填不得冒充样本外
    mae = hpred.get("expected_mae")
    mae_horizon = hpred.get("mae_horizon")
    if mae is not None and not F._bad_number(mae) and mae_horizon is not None:
        if str(mae_horizon) != str(hpred.get("horizon")):
            reasons.append("mae_horizon_mismatch(%s!=%s)" % (mae_horizon, hpred.get("horizon")))
    mae_source = hpred.get("mae_source")
    if mae_source in ("historical_backfill", "backfill", "in_sample", "historical_non_pit"):
        reasons.append("mae_source_not_oos(%s)" % mae_source)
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


def _selected_trace(rec_h, per_horizon, selection, event):
    """P1-05：为选中周期输出机器可读计算 trace（回答为什么选/买入区间/最高买入价/止损/目标/P10 亏损）。"""
    ph = per_horizon.get(rec_h) or {}
    buy = ph.get("buy") or {}
    sell = ph.get("sell") or {}
    return {
        "selected_horizon": rec_h,
        "why_horizon": (selection or {}).get("reason"),
        "rejected_horizons": (selection or {}).get("rejected"),
        "buy_range": {"buy_low": buy.get("buy_low"), "buy_high": buy.get("buy_high"),
                      "max_buy_price": buy.get("buy_high"),
                      "basis": buy.get("entry_range_reason") or buy.get("reason")},
        "why_max_buy_price": "反向求解：在涨跌停/报价单位内逐 tick 求满足 净收益率≥r_min、最大亏损≤dd_max、"
                             "净风险收益比≥rr_min、止损可执行(含真实MAE)、整手/资金 的最高买入价",
        "price_sensitivity": buy.get("price_sensitivity"),
        "stop_price": buy.get("stop_ref"),
        "why_stop": "止损 = 买入价×(1-止损距离)；止损距离受最大亏损上限与真实持有期 MAE 共同约束，非用 P10 冒充",
        "preferred_sell_price": sell.get("preferred_sell_price"),
        "target_sell_prices": {"take_profit_1": sell.get("take_profit_1"),
                               "take_profit_2": sell.get("take_profit_2"),
                               "breakeven_sell_price": sell.get("breakeven_sell_price")},
        "p10_loss": buy.get("p10_risk"),
        "scenario_pnl": sell.get("scenario_pnl"),
        "evidence": {
            "model_version": ph.get("model_version"), "feature_version": ph.get("feature_version"),
            "calibration_status": ph.get("calibration_status"), "pit_status": ph.get("pit_status"),
            "prediction_event_id": (event or {}).get("prediction_event_id"),
        },
    }


def compute_full_decision(symbol, base_time, current_price, horizon_predictions,
                          cost_cfg=None, cost_evidence=None, market_rule_evidence=None,
                          risk_params=None, capital=None, shares=None, board=None, is_st=False,
                          prev_close=None, trade_date=None, persist=True, prediction_snapshot_id=None,
                          prediction_event=None, prediction_event_id=None, require_prediction_event=False):
    cost_cfg = cost_cfg or F.TradingCostConfig()
    risk_params = dict(risk_params or {})
    if trade_date is None:
        trade_date = str(base_time).split("T")[0] if base_time else None

    # P0-03：解析预测事件（可选）
    event = prediction_event
    if event is None and prediction_event_id:
        event = prediction_events.get_prediction_event(prediction_event_id)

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
            # P1-01 结构化评价字段（供 horizon_selector 使用；缺失为 None，绝不伪造）
            "quantiles": {k: hpred.get(k) for k in _REQUIRED_Q},
            "coverage": hpred.get("coverage"),
            "oos_mae": risk.get("mae"), "oos_mfe": risk.get("mfe"),
            "p50_error": hpred.get("p50_error"),
            "p10_downside": bear,
            "max_drawdown": hpred.get("max_drawdown"),
            "market_state": hpred.get("market_state"),
            "model_disagreement": hpred.get("model_disagreement"),
            "calibration_status": hpred.get("calibration_status"),
        }
        per_horizon[h] = {
            "status": status, "validation_reasons": reasons, "risk": risk, "buy": buy, "sell": sell,
            "quantiles": {k: hpred.get(k) for k in _REQUIRED_Q},
            "model_version": hpred.get("model_version"), "feature_version": hpred.get("feature_version"),
            "calibration_status": hpred.get("calibration_status"), "pit_status": hpred.get("pit_status"),
        }

    # P0-03：若调用方要求严格绑定预测事件，无有效事件则把 OK 周期降级为 INSUFFICIENT
    event_gate_issues = None
    if require_prediction_event:
        ok_event, event_gate_issues = prediction_events.validate_event_for_formal(event)
        if not ok_event:
            for h in list(per_horizon.keys()):
                if per_horizon[h]["status"] == DECISION_OK:
                    per_horizon[h]["status"] = DECISION_INSUFFICIENT
                    per_horizon[h].setdefault("validation_reasons", []).append(
                        "prediction_event_invalid:%s" % ",".join(event_gate_issues or []))
                    horizon_results[h]["status"] = DECISION_INSUFFICIENT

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
        "prediction_event_id": (event or {}).get("prediction_event_id"),
        "prediction_event_gate": ({"required": require_prediction_event,
                                   "issues": event_gate_issues} if require_prediction_event else None),
    }
    # P1-05：选中周期的计算 trace
    rec_h = selection.get("recommended")
    if rec_h and rec_h in per_horizon:
        decision["calculation_trace"] = _selected_trace(rec_h, per_horizon, selection, event)

    # P0-04：持久化（不吞异常；多周期一致性；正式 OK 不得在失败时显示完整成功）
    if persist:
        saved, failed = [], []
        event_id = (event or {}).get("prediction_event_id")
        in_snap = (event or {}).get("input_data_snapshot_id") if event else prediction_snapshot_id
        feat_snap = (event or {}).get("feature_snapshot_id") if event else None
        for h, ph in per_horizon.items():
            rec = _to_snapshot(symbol, base_time, current_price, h, ph, cost_cfg, risk_params,
                               prediction_snapshot_id)
            rec["prediction_event_id"] = event_id
            rec["input_data_snapshot_id"] = in_snap
            rec["feature_snapshot_id"] = feat_snap
            try:
                did = decision_repository.save_decision(rec)
                saved.append({"horizon": h, "decision_id": did})
            except Exception as e:  # noqa：记录为失败，绝不静默 pass
                failed.append({"horizon": h, "error": "%s: %s" % (type(e).__name__, str(e)[:300])})
                _log.error("decision snapshot save failed symbol=%s horizon=%s: %s", symbol, h, e)
        decision["decision_ids"] = [s["decision_id"] for s in saved]
        decision["persistence"] = {"saved": saved, "failed": failed, "total": len(per_horizon)}
        if not failed and saved:
            pstatus = "PERSISTED"
        elif not saved and failed:
            pstatus = "PERSISTENCE_FAILED"
        elif saved and failed:
            pstatus = "PERSISTENCE_PARTIAL"   # 部分成功 ≠ 全部已保存
        else:
            pstatus = "COMPUTED_NOT_PERSISTED"
        decision["persistence_status"] = pstatus
        if overall == DECISION_OK and pstatus in ("PERSISTENCE_FAILED", "PERSISTENCE_PARTIAL"):
            decision["persistence_warning"] = ("正式 OK 决策存在快照持久化失败，不能视为完整成功；"
                                               "详情见 persistence.failed")
    else:
        decision["persistence_status"] = "COMPUTED_NOT_PERSISTED"
        decision["persistence"] = {"saved": [], "failed": [], "total": len(per_horizon), "note": "persist=False"}
    return decision
