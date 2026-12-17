"""增量13.4 买卖决策 API（P0-01/P0-02 严格服务器端绑定 + Section 5 契约）。

正式接口 /full /buy /sell：
- **只接受** ``prediction_event_ids``（严格 dict：key∈{T+1,T+3,T+5}，value 为非空字符串 event id）或单个
  ``prediction_event_id``（非空字符串）；**拒绝**任何嵌套对象/数组/None/空串/非法周期 key、
  ``prediction_event`` 对象、``horizons`` 分布。后端从 DB 读取不可变事件与真实分布，客户端无法绕过。
GET /schema 五区域契约；GET /horizons /history /{id} 不变。
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields

from fastapi import APIRouter, Request

from . import decision_service, decision_repository, schemas, decision_input_resolver
from .formulas import TradingCostConfig, TradingCostEvidence, MarketRuleEvidence

router = APIRouter(prefix="/api/prediction/decision", tags=["decision"])

_VALID_HORIZONS = ("T+1", "T+3", "T+5")


def _mk_cfg(d):
    if not isinstance(d, dict):
        return TradingCostConfig()
    names = {f.name for f in _dc_fields(TradingCostConfig)}
    return TradingCostConfig(**{k: v for k, v in d.items() if k in names})


def _mk_cost_ev(d):
    if not isinstance(d, dict):
        return None
    names = {f.name for f in _dc_fields(TradingCostEvidence)}
    return TradingCostEvidence(**{k: v for k, v in d.items() if k in names})


def _mk_rule_ev(d):
    if not isinstance(d, dict):
        return None
    names = {f.name for f in _dc_fields(MarketRuleEvidence)}
    return MarketRuleEvidence(**{k: v for k, v in d.items() if k in names})


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


def _blocked(reason):
    return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
            "decision": {"status": schemas.DECISION_BLOCKED, "reason": reason}, "reason": reason}


def _validate_event_spec(b):
    """P0-01：严格校验 prediction_event_ids / prediction_event_id 类型。返回错误原因或 None。"""
    pei = b.get("prediction_event_ids")
    if pei is not None:
        if not isinstance(pei, dict):
            return "prediction_event_ids_must_be_dict"
        if not pei:
            return "prediction_event_ids_empty"
        for k, v in pei.items():
            if k not in _VALID_HORIZONS:
                return "invalid_horizon_key(%s)" % (k,)
            if not isinstance(v, str) or not str(v).strip():
                return "event_id_must_be_nonempty_string(horizon=%s)" % k
    pid = b.get("prediction_event_id")
    if pid is not None:
        if not isinstance(pid, str) or not str(pid).strip():
            return "prediction_event_id_must_be_nonempty_string"
    return None


def _formal_reject(b):
    """正式接口：拒绝客户端预测载荷；只允许严格类型的服务器端 event id。"""
    if isinstance(b.get("prediction_event"), dict):
        return _blocked("client_prediction_payload_forbidden_for_formal: 正式决策只接受 prediction_event_id / "
                        "prediction_event_ids，拒绝客户端提交的 prediction_event 对象")
    if isinstance(b.get("horizons"), dict) and b.get("horizons"):
        return _blocked("client_distribution_forbidden_for_formal: 正式决策不接受客户端传入的 horizons 预测分布")
    if not b.get("prediction_event_ids") and not b.get("prediction_event_id"):
        return _blocked("prediction_event_id_required: 正式决策必须提供服务器端 prediction_event_id 或 prediction_event_ids")
    err = _validate_event_spec(b)
    if err:
        return _blocked("invalid_prediction_event_spec: " + err)
    if not b.get("symbol"):
        return _blocked("missing symbol: 正式决策必须提供 symbol（行情由服务器端解析，不再信任客户端 current_price）")
    return None


def _readiness(dec, rv):
    """增量13.6：计算能力 vs 推荐资格分级。"""
    st = (dec or {}).get("status")
    mode = (rv or {}).get("evidence_mode")
    if st == schemas.DECISION_BLOCKED:
        return "BLOCKED"
    if st == schemas.DECISION_OK:
        return "HISTORICAL_STRICT" if mode == "STRICT_PIT" else "LIVE_READY"
    if mode == "LIVE_OBSERVED":
        return "LIVE_ESTIMATE"
    return "INSUFFICIENT_EVIDENCE"


def _compute_server_bound(b):
    # P0-05：服务器端可信输入解析——不再信任客户端行情/规则/成本
    from .. import prediction_events as _pe
    symbol = b.get("symbol")
    eid = None
    pei = b.get("prediction_event_ids")
    if isinstance(pei, dict) and pei:
        eid = next(iter(pei.values()))
    elif isinstance(b.get("prediction_event_id"), str):
        eid = b.get("prediction_event_id")
    ev = _pe.get_prediction_event(eid) if eid else None
    rv = decision_input_resolver.resolve_trusted_inputs(symbol, ev, b.get("risk_params"))
    if not rv.get("ok"):
        return {"status": schemas.DECISION_BLOCKED, "decision_status": schemas.DECISION_BLOCKED,
                "symbol": symbol, "reason": "trusted_input_resolution_failed",
                "blocked_reasons": rv.get("blocked_reasons"), "server_bound": True,
                "decision_grade": "BLOCKED", "readiness": "BLOCKED",
                "trusted_input_resolution": {"blocked_reasons": rv.get("blocked_reasons")}}
    dec = decision_service.compute_full_decision(
        symbol=symbol, base_time=b.get("base_time"), current_price=rv["current_price"],
        horizon_predictions={}, cost_cfg=rv["cost_cfg"], cost_evidence=rv["cost_evidence"],
        market_rule_evidence=rv["market_rule_evidence"], risk_params=rv["risk_params"],
        capital=b.get("capital"), shares=b.get("shares"), board=rv["board"], is_st=rv["is_st"],
        prev_close=rv["prev_close"], trade_date=rv["trade_date"], persist=bool(b.get("persist", True)),
        server_bound=True, prediction_event_ids=b.get("prediction_event_ids"),
        prediction_event_id=b.get("prediction_event_id"))
    if isinstance(dec, dict):
        dec["trusted_input_resolution"] = rv.get("calculation_trace")
        dec["readiness"] = _readiness(dec, rv)
    return dec


@router.get("/horizons")
def horizons():
    return {"ok": True, "horizons": schemas.HORIZON_ORDER, "formula_version": schemas.FORMULA_VERSION,
            "statuses": list(schemas.ALL_STATUSES)}


@router.get("/schema")
def schema():
    return {
        "ok": True, "formula_version": schemas.FORMULA_VERSION,
        "formal_request": {"prediction_event_ids": "{T+1|T+3|T+5: prediction_event_id(str)}",
                           "prediction_event_id": "单个事件 id(str)",
                           "forbidden": "prediction_event 对象 / horizons 分布 / 嵌套对象 / 数组 / null / 空串 / 非法周期 key"},
        "decision_grades": ["EXECUTABLE", "ENTRY_RANGE_READY", "MAX_ACCEPTABLE_ONLY",
                            "BLOCKED", "INSUFFICIENT_EVIDENCE"],
        "regions": {
            "1_horizon_comparison": ["horizon", "status", "quantiles", "p10_net_return", "p50_net_return",
                                     "p90_net_return", "expected_net_return", "net_rr", "mae", "mfe",
                                     "loss_probability", "quantile_coverage", "p50_prediction_error",
                                     "max_drawdown", "reason"],
            "2_buy_analysis": ["legal_price_limit_low", "legal_price_limit_high", "reasonable_buy_low",
                               "reasonable_buy_high", "preferred_entry_price", "max_acceptable_buy_price",
                               "no_buy_above_price", "order_shares", "order_amount", "remaining_cash",
                               "buy_range_basis", "price_sensitivity", "entry_range_status"],
            "3_sell_analysis": ["breakeven_sell_price", "preferred_sell_price", "take_profit_1", "take_profit_2",
                                "stop_loss_price", "time_exit_price", "time_exit_date", "risk_notes"],
            "4_return_risk": ["net_profit_breakdown", "scenario_pnl", "p10_net_profit", "p50_net_profit",
                              "p90_net_profit", "expected_net_profit", "expected_net_return", "mae", "mfe",
                              "max_drawdown", "risk_reward_ratio"],
            "5_decision_evidence": ["prediction_event_id", "prediction_snapshot_id", "input_data_snapshot_id",
                                    "feature_snapshot_id", "model_name", "model_version", "feature_version",
                                    "calibration_version", "pit_status", "mae_provenance", "sample_count",
                                    "trading_rule_version", "cost_config_version", "formula_version",
                                    "calculation_trace"],
        },
        "statuses": list(schemas.ALL_STATUSES),
        "note": "前端只展示后端结果，不得自算买卖价/收益/成本。",
    }


@router.post("/full")
async def full(request: Request):
    b = await _body(request)
    rej = _formal_reject(b)
    if rej:
        return rej
    return {"ok": True, "decision": _compute_server_bound(b)}


@router.post("/buy")
async def buy(request: Request):
    b = await _body(request)
    rej = _formal_reject(b)
    if rej:
        return rej
    dec = _compute_server_bound(b)
    return {"ok": True, "decision_status": dec.get("status"), "decision_grade": dec.get("decision_grade"),
            "recommended_horizon": dec.get("selection", {}).get("recommended"),
            "horizon_results": dec.get("horizon_results", {}), "selection": dec.get("selection"),
            "buy_plans": {h: ((ph.get("buy") or {}).get("buy_price_plan") or {})
                          for h, ph in dec.get("per_horizon", {}).items()},
            "explanation": dec.get("explanation"), "decision": dec}


@router.post("/sell")
async def sell(request: Request):
    b = await _body(request)
    rej = _formal_reject(b)
    if rej:
        return rej
    dec = _compute_server_bound(b)
    sells = {h: (ph.get("sell") or {}) for h, ph in dec.get("per_horizon", {}).items()}
    return {"ok": True, "decision_status": dec.get("status"), "decision_grade": dec.get("decision_grade"),
            "recommended_horizon": dec.get("selection", {}).get("recommended"),
            "sell_plans": sells, "decision": dec}


@router.get("/history")
def history(symbol: str | None = None, limit: int = 100):
    rows = decision_repository.list_decisions(symbol=symbol, limit=min(max(int(limit), 1), 500))
    return {"ok": True, "count": len(rows), "decisions": rows}


@router.get("/{decision_id}")
def get_one(decision_id: str):
    rec = decision_repository.get_decision(decision_id)
    if not rec:
        return {"ok": False, "reason": "decision_not_found", "decision_id": decision_id}
    return {"ok": True, "decision": rec}
