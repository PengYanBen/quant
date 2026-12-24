"""增量13.3 决策服务（decision_service）：服务器端证据绑定 + 风险 + 买卖 + 多周期 + 持久化。

状态：OK / NA / BLOCKED / INSUFFICIENT_EVIDENCE。

增量13.3 整改（P0-02 / P0-04）：
- ``server_bound=True``（正式 API 使用）：**不从客户端 horizons 取分布**，而是按 ``prediction_event_ids``
  （{horizon: prediction_event_id}）或单个 ``prediction_event_id`` 从 DB 读取不可变事件，用事件携带的
  ``pred_distribution_json`` 作为该周期预测分布；MAE/MFE 只能来自 DB 成熟 OOS 标签记录（无则留空 → BLOCKED）。
  逐周期用 ``validate_event_for_formal(require_vendor_evidence=True, require_distribution=True)`` 重算 PIT +
  校验输入/特征快照存在与绑定 + 供应商证据记录 + 分布存在 + symbol/horizon/模型/特征/快照一致性。
- 缺少有效事件 / 供应商证据 / 分布 / 成熟 OOS MAE → 该周期 BLOCKED/INSUFFICIENT；不臆造。
- 保留 lenient 路径（server_bound=False）供内部估算与既有单测；结果标 ESTIMATE。
- 持久化：PERSISTED / COMPUTED_NOT_PERSISTED / PERSISTENCE_FAILED / PERSISTENCE_PARTIAL。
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
    # P0-03（增量13.9）：只有“已验证且未过期”的真实校准才算通过；calibration_version 字符串绝不能冒充 status。
    if hpred.get("calibration_expired") is True:
        return False
    if hpred.get("calibration_ok") is True and not hpred.get("calibration_expired"):
        return True
    return hpred.get("calibration_status") in (
        "split_conformal_oos_validated", "conformal_validated", "validated")


def _pit_ok(hpred):
    return hpred.get("pit_status") == "strict_pit_pass"


def _blocked_decision(symbol, reason):
    return {"status": DECISION_BLOCKED, "symbol": symbol, "base_time": None, "current_price": None,
            "reason": reason, "horizon_results": {}, "per_horizon": {},
            "selection": {"recommended": None, "ranking": [], "rejected": [], "reason": reason},
            "explanation": {"reason": reason}, "decision_grade": "BLOCKED", "server_bound": True,
            "persistence_status": "COMPUTED_NOT_PERSISTED", "decision_ids": [], "result_kind": "BLOCKED"}


def _validate_server_bound_spec(pei, pid):
    """P0-01：严格校验 event id 规格（防嵌套对象/数组/None/空串/非法周期）。返回错误或 None。"""
    _VALID = ("T+1", "T+3", "T+5")
    if pei is not None:
        if not isinstance(pei, dict):
            return "prediction_event_ids_must_be_dict"
        if not pei:
            return "prediction_event_ids_empty"
        for k, v in pei.items():
            if k not in _VALID:
                return "invalid_horizon_key(%s)" % (k,)
            if not isinstance(v, str) or not str(v).strip():
                return "event_id_must_be_nonempty_string(horizon=%s)" % k
    if pid is not None:
        if not isinstance(pid, str) or not str(pid).strip():
            return "prediction_event_id_must_be_nonempty_string"
    if pei is None and pid is None:
        return "prediction_event_id_required"
    return None


def _load_mae_mfe_provenance_from_oos(symbol, horizon, model_name=None, model_version=None,
                                      feature_version=None, calibration_version=None):
    """P0-02（增量13.9）：正式 MAE/MFE 只来自 OOS Evaluation 聚合，且严格按
    symbol+horizon+model_name+model_version+feature_version+calibration_version 独立聚合，
    绝不跨模型/跨版本混算平均（LightGBM/XGBoost/ARIMA/GARCH/HMM/MonteCarlo/Ensemble 互不冒充）。
    无足够的、单一模型版本的真实 OOS 样本 → {}（→ INSUFFICIENT），不放宽门禁。
    """
    try:
        from ..oos_evaluation import aggregation_service as _agg
        res = _agg.aggregate(symbol=str(symbol), horizon=str(horizon),
                             model_name=model_name, model_version=model_version,
                             feature_version=feature_version, calibration_version=calibration_version,
                             include_fixtures=False,
                             min_samples=getattr(_agg, "DEFAULT_MIN_SAMPLES", 20))
    except Exception:
        return {}
    if not res or res.get("status") != "OK":
        return {}
    agg = res.get("metrics") or {}
    n = int(res.get("sample_count") or 0)
    if n <= 0 or agg.get("path_mae") is None:
        return {}
    # P0-02：聚合结果必须对应单一模型版本（防止上游误传空维度导致跨版本混合）
    mvs = res.get("model_versions") or []
    if model_version is not None and mvs and set(mvs) != {str(model_version)}:
        return {}
    # P0（本轮）：版本只取 path_mae_risk.calculation_version，禁止用外层/默认字符串冒充真实版本
    _rv = agg.get("path_mae_risk") or {}
    _rv_calc_version = (_rv.get("calculation_version") if isinstance(_rv, dict) else None)
    return {
        "expected_mae": abs(float(agg.get("path_mae"))),
        "expected_mfe": float(agg.get("path_mfe") or 0.0),
        "mae_horizon": str(horizon), "mfe_horizon": str(horizon),
        "mae_source": "out_of_sample", "mfe_source": "out_of_sample",
        "mae_evidence_detail": "oos_evaluation_aggregate",
        "mae_model_name": model_name, "mae_model_version": model_version,
        "mae_feature_version": feature_version, "mae_calibration_version": calibration_version,
        "mae_sample_count": n, "sample_count": n,
        "mae_sample_period": res.get("sample_period"),
        "mae_oos_status": "valid", "oos_status": "valid",
        "label_maturity_status": "mature",
        "mae_pit_qualification": "strict_pit", "pit_qualification": "strict_pit",
        "mae_calculation_version": _rv_calc_version,
        "calculation_version": _rv_calc_version,
        "mae_risk_stats": agg.get("path_mae_risk"),
        "oos_evaluation_ids": res.get("evaluation_ids", []),
        "model_versions": mvs,
        "feature_versions": res.get("feature_versions", []),
    }


def _resolve_calibration(ev, horizon):
    """P0-03（增量13.9）：校准语义拆分（版本/状态/样本/覆盖/过期/证据 各自独立）。

    仅当存在“经独立 OOS 验证且未过期”的共形校准证据时，calibration_status 才是
    split_conformal_oos_validated；仅有版本字符串而无证据 → nominal_uncalibrated，
    未经验证的概率绝不显示为已校准（fail-closed）。
    """
    cal_version = ev.get("calibration_version") if ev else None
    out = {"calibration_version": cal_version,
           "calibration_status": "nominal_uncalibrated",
           "calibration_sample_count": None, "calibration_period": None,
           "calibration_coverage": None, "calibration_expired": None,
           "calibration_evidence_id": None}
    if not cal_version:
        out["calibration_status"] = "uncalibrated"
        out["calibration_expired"] = True
        return out
    # 可信校准存储尚未实现（calibration/conformal.py 为纯数学工具、无持久化校准库）；
    # 若无独立 OOS 校准证据，一律视为名义未校准（fail-closed）。
    lookup = None
    try:
        from .. import calibration as _calpkg
        lookup = getattr(_calpkg, "get_calibration_evidence", None)
    except Exception:
        lookup = None
    rec = None
    if callable(lookup):
        try:
            _aid = None; _astatus = "NOT_FOUND"
            try:
                from ..models import artifact_registry as _ar
                _res = _ar.resolve_artifact_identity(model_name=ev.get("model_name"),
                                                     model_version=ev.get("model_version"),
                                                     purpose="production",
                                                     feature_version=ev.get("feature_version"))
                _astatus = _res.get("status"); _aid = _res.get("artifact_id")
            except Exception:
                _aid = None
            # P0-02：制品无法唯一确认 → 不消费校准（fail-closed）
            if _astatus == "OK" and _aid:
                # P0-01：完整身份 + method/method_version 严格匹配
                rec = lookup(symbol=ev.get("symbol"), horizon=horizon,
                             model_name=ev.get("model_name"), model_version=ev.get("model_version"),
                             artifact_id=_aid, feature_version=ev.get("feature_version"),
                             calibration_version=cal_version,
                             method="split_conformal_time_split", method_version="v2")
            else:
                out["calibration_blocked_reason"] = "artifact_%s" % _astatus
        except Exception:
            rec = None
    if isinstance(rec, dict) and rec.get("validated") and not rec.get("expired"):
        out.update({
            "calibration_status": "split_conformal_oos_validated",
            "calibration_sample_count": rec.get("sample_count"),
            "calibration_period": rec.get("period"),
            "calibration_coverage": rec.get("coverage"),
            "calibration_expired": False,
            "calibration_evidence_id": rec.get("evidence_id"),
        })
    else:
        out["calibration_expired"] = True
    return out


def _load_mae_mfe_provenance(symbol, horizon):
    """P0-04：从 DB 真实成熟标签读取 MAE/MFE（path_min_return_from_entry / path_max_return_from_entry）。
    只读取真实字段并核验成熟度；OOS/PIT 资格只能由真实证据判定，缺失则标记 unverified（→ 风险降级）。
    绝不硬编码 strict_pit_pass，绝不从 label_status=mature 直接推导 OOS 通过。
    """
    try:
        from .. import phase1_store as ps
        recs = ps.list_multitarget_labels(symbol=str(symbol), horizon=str(horizon), status="mature", limit=5000)
    except Exception:
        recs = []
    if not recs:
        return {}
    maes, mfes, dates, label_ids, ev_ids, calc_rules = [], [], [], [], [], []
    for r in recs:
        try:
            if str(r.get("label_status")) != "mature":
                continue
            lo = r.get("path_min_return_from_entry")
            hi = r.get("path_max_return_from_entry")
            if lo is None or hi is None:
                continue
            maes.append(float(lo)); mfes.append(float(hi))
            if r.get("anchor_date"):
                dates.append(str(r.get("anchor_date")))
            if r.get("label_id"):
                label_ids.append(r.get("label_id"))
            ev = r.get("vendor_evidence_id") or r.get("local_capture_evidence_id")
            if ev:
                ev_ids.append(ev)
            if r.get("calculation_rule_version"):
                calc_rules.append(r.get("calculation_rule_version"))
        except Exception:
            continue
    n = len(maes)
    if n <= 0:
        return {}
    mae = sum(min(0.0, x) for x in maes) / n
    mfe = sum(max(0.0, x) for x in mfes) / n
    dates.sort()
    prov_complete = (len(ev_ids) == n and len(calc_rules) == n)
    # 标签本身无 OOS 评估标记 → 一律 unverified（需真实 OOS 评估另证，不自动 PASS）
    oos_status = "unverified"
    pit_status = ("evidence_linked" if prov_complete else "unverified")
    return {
        "expected_mae": abs(round(mae, 6)), "expected_mfe": round(mfe, 6),
        "mae_horizon": str(horizon), "mfe_horizon": str(horizon),
        "mae_source": "matured_label_path", "mfe_source": "matured_label_path",
        "mae_sample_count": n, "sample_count": n,
        "mae_sample_period": ("%s~%s" % (dates[0], dates[-1]) if dates else None),
        "mae_oos_status": oos_status, "oos_status": oos_status,
        "label_maturity_status": "mature",
        "mae_pit_qualification": pit_status, "pit_qualification": pit_status,
        "mae_calculation_version": (calc_rules[0] if calc_rules else "unknown"),
        "calculation_version": (calc_rules[0] if calc_rules else "unknown"),
        "mae_label_record_ids": label_ids[:50], "mae_evidence_ids": ev_ids[:50],
    }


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
        "selected_horizon": rec_h, "why_horizon": (selection or {}).get("reason"),
        "rejected_horizons": (selection or {}).get("rejected"), "buy_price_plan": plan,
        "price_sensitivity": buy.get("price_sensitivity"), "stop_price": buy.get("stop_ref"),
        "sell_plan": {"breakeven_sell_price": sell.get("breakeven_sell_price"),
                      "preferred_sell_price": sell.get("preferred_sell_price"),
                      "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
                      "stop_loss_price": sell.get("stop_loss_price"),
                      "time_exit_price": sell.get("time_exit_price"), "time_exit_date": sell.get("time_exit_date")},
        "p10_loss": buy.get("p10_risk"), "net_profit_breakdown": sell.get("net_profit_breakdown"),
        "scenario_pnl": sell.get("scenario_pnl"),
        "evidence": {
            "model_version": ph.get("model_version"), "feature_version": ph.get("feature_version"),
            "calibration_status": ph.get("calibration_status"), "pit_status": ph.get("pit_status"),
            "prediction_event_id": ph.get("prediction_event_id") or (event or {}).get("prediction_event_id"),
            "mae_provenance": (ph.get("risk") or {}).get("provenance"),
        },
        "reproducible": "净收益=order_buy_cost/order_sell_proceeds 复算",
    }


_HORIZON_DAYS = {"T+1": 1, "T+3": 3, "T+5": 5}


def build_server_bound_horizons(symbol, prediction_event_ids, prediction_event_id=None):
    """P0-01(round2): 从 DB 逐周期读取真实分布并做「周期/绑定/一致性」校验。

    返回 dict: ok / blocked_reason / horizons{h:hpred} / events{h:event} /
    per_horizon_status{h:{status,...}} / trace。status ∈
    ok / event_missing / horizon_event_mismatch / distribution_missing。
    致命（event_missing / horizon_event_mismatch / 跨周期 symbol·snapshot·feature_snapshot·date·version 不一致）→ ok=False。
    """
    ids = {}
    if isinstance(prediction_event_ids, dict) and prediction_event_ids:
        ids = {k: v for k, v in prediction_event_ids.items() if isinstance(v, str) and v.strip()}
    elif isinstance(prediction_event_id, str) and prediction_event_id.strip():
        _ev0 = pev.get_prediction_event(prediction_event_id)
        if _ev0 is None:
            return {"ok": False, "blocked_reason": "prediction_event_not_found(%s)" % prediction_event_id,
                    "horizons": {}, "events": {}, "per_horizon_status": {}, "trace": {"requested": [prediction_event_id]}}
        ids = {_ev0.get("horizon"): prediction_event_id}
    if not ids:
        return {"ok": False, "blocked_reason": "prediction_event_id_required", "horizons": {},
                "events": {}, "per_horizon_status": {}, "trace": {}}

    events, phs, ok_h = {}, {}, {}
    for h, eid in ids.items():
        ev = pev.get_prediction_event(eid)
        events[h] = ev
        if ev is None:
            phs[h] = {"status": "event_missing", "prediction_event_id": eid}; continue
        if str(ev.get("horizon")) != str(h):
            phs[h] = {"status": "horizon_event_mismatch", "prediction_event_id": eid,
                      "event_horizon": ev.get("horizon"), "requested_horizon": h}; continue
        cq = (pev.get_event_distribution(ev) or {}).get("close") or {}
        if not cq:
            phs[h] = {"status": "distribution_missing", "prediction_event_id": eid}; continue
        phs[h] = {"status": "ok", "prediction_event_id": eid}
        ok_h[h] = (ev, cq)

    def _blk(reason):
        return {"ok": False, "blocked_reason": reason, "horizons": {}, "events": events,
                "per_horizon_status": phs, "trace": {"requested": list(ids)}}
    for h, st in phs.items():
        if st["status"] == "event_missing":
            return _blk("prediction_event_missing(horizon=%s)" % h)
        if st["status"] == "horizon_event_mismatch":
            return _blk("horizon_event_mismatch(horizon=%s,event_horizon=%s)" % (h, st["event_horizon"]))
    exist = [ev for ev in events.values() if ev is not None]
    if exist:
        def _d(f):
            return {str(ev.get(f) or "") for ev in exist}
        if _d("symbol") != {str(symbol or "")}:
            return _blk("event_symbol_mismatch")
        if len(_d("input_data_snapshot_id")) > 1:
            return _blk("multi_horizon_snapshot_mismatch: 多周期事件必须共享同一可信行情快照")
        if len(_d("feature_snapshot_id")) > 1:
            return _blk("multi_horizon_feature_snapshot_mismatch: 多周期事件特征快照不一致")
        if len(_d("data_as_of")) > 1:
            return _blk("multi_horizon_date_mismatch: 多周期事件预测日期不一致")
        if len(_d("feature_version")) > 1:
            return _blk("multi_horizon_version_mismatch: 多周期事件特征版本不一致")

    horizons = {}
    for h, (ev, cq) in ok_h.items():
        _hd = _HORIZON_DAYS.get(h)
        _tday = ev.get("data_as_of")
        _td = None
        try:
            from .. import trading_calendar as _tc
            if _hd and _tday:
                _td = _tc.next_trading_day(str(_tday), _hd)
        except Exception:
            _td = None
        _hp = {k: cq.get(k) for k in _REQUIRED_Q}
        _cal = _resolve_calibration(ev, h)  # P0-03：拆分校准版本/状态/样本/覆盖/过期/证据
        _hp.update({"model_version": ev.get("model_version"), "feature_version": ev.get("feature_version"),
                    "model_name": ev.get("model_name"),
                    "calibration_version": _cal["calibration_version"],
                    "calibration_status": _cal["calibration_status"],
                    "calibration_sample_count": _cal["calibration_sample_count"],
                    "calibration_period": _cal["calibration_period"],
                    "calibration_coverage": _cal["calibration_coverage"],
                    "calibration_expired": _cal["calibration_expired"],
                    "calibration_evidence_id": _cal["calibration_evidence_id"],
                    "pit_status": ev.get("pit_status"), "horizon": h, "horizon_days": _hd, "target_date": _td})
        _hp.update(_load_mae_mfe_provenance_from_oos(
            symbol, h, model_name=ev.get("model_name"), model_version=ev.get("model_version"),
            feature_version=ev.get("feature_version"), calibration_version=ev.get("calibration_version")))
        horizons[h] = _hp
    if not horizons:
        return {"ok": False, "blocked_reason": "no_computable_horizon: 所有周期均缺分布",
                "horizons": {}, "events": events, "per_horizon_status": phs,
                "trace": {"requested": list(ids), "computed": []}}
    return {"ok": True, "blocked_reason": None, "horizons": horizons,
            "events": {h: events[h] for h in horizons}, "per_horizon_status": phs,
            "trace": {"requested": list(ids), "computed": list(horizons),
                      "distribution_source": "db_prediction_event.pred_distribution_json"}}


def compute_full_decision(symbol, base_time, current_price, horizon_predictions,
                          cost_cfg=None, cost_evidence=None, market_rule_evidence=None,
                          risk_params=None, capital=None, shares=None, board=None, is_st=False,
                          prev_close=None, trade_date=None, persist=True, prediction_snapshot_id=None,
                          prediction_event=None, prediction_event_id=None, require_prediction_event=False,
                          prediction_events=None, require_mae_provenance=False,
                          server_bound=False, prediction_event_ids=None, require_vendor_evidence=False):
    cost_cfg = cost_cfg or F.TradingCostConfig()
    risk_params = dict(risk_params or {})
    if trade_date is None:
        trade_date = str(base_time).split("T")[0] if base_time else None

    # ===== 增量13.4 P0-01/P0-02：严格服务器端绑定（拒绝嵌套对象；DB 读取真实分布；交易日历退出）=====
    if server_bound:
        require_prediction_event = True
        require_vendor_evidence = True
        require_mae_provenance = True
        _spec_err = _validate_server_bound_spec(prediction_event_ids, prediction_event_id)
        if _spec_err:
            return _blocked_decision(symbol, "invalid_prediction_event_spec: " + _spec_err)
        if not horizon_predictions:
            # 直接调用方（未预构建）：用 DB 事件逐周期构建并校验
            _hb = build_server_bound_horizons(symbol, prediction_event_ids, prediction_event_id)
            if not _hb.get("ok"):
                return _blocked_decision(symbol, _hb.get("blocked_reason") or "server_bound_horizon_build_failed")
            horizon_predictions = _hb["horizons"]
            prediction_events = _hb["events"]
        # 否则：调用方已按 DB 事件构建并校验逐周期分布（P0-01 round2），直接使用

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
        sell_ok = bool(sell and sell.get("time_exit_date") and sell.get("preferred_sell_price")
                       and sell.get("stop_loss_price"))
        if reasons:
            status = DECISION_INSUFFICIENT
        elif buy.get("decision_status") == DECISION_NA:
            status = DECISION_NA
        elif (buy.get("decision_status") == "READY" and _calib_ok(hpred) and _pit_ok(hpred)
              and evidence_ok and sell_ok):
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

    # P0-02：逐周期预测事件绑定校验（重算 PIT + 绑定一致 + [正式]供应商证据/分布）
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
            ok_ev, issues = pev.validate_event_for_formal(
                ev, expected=expected, require_vendor_evidence=require_vendor_evidence,
                require_distribution=server_bound, require_db_strict_pit=bool(server_bound))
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
        "server_bound": bool(server_bound),
        "result_kind": ("FORMAL_OK" if overall == DECISION_OK else
                        ("ESTIMATE" if not require_prediction_event else "NON_FORMAL")),
    }
    if overall == DECISION_OK:
        _recp = per_horizon.get(selection.get("recommended")) or {}
        _pl = (_recp.get("buy") or {}).get("buy_price_plan") or {}
        decision["decision_grade"] = ("ENTRY_RANGE_READY"
            if (_pl.get("reasonable_buy_low") is not None and _pl.get("preferred_entry_price") is not None)
            else "MAX_ACCEPTABLE_ONLY")
    elif overall == DECISION_BLOCKED:
        decision["decision_grade"] = "BLOCKED"
    else:
        decision["decision_grade"] = "INSUFFICIENT_EVIDENCE"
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
