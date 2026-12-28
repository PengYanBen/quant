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
    """增量13.6 PR Review P0-01：计算能力 vs 推荐资格分级。

    - NONE / 未知 evidence_mode 绝不 LIVE_READY；
    - LIVE_OBSERVED 不代表 OOS 已验证，仅当实时决策全部门禁满足(decision_input_ready)才 LIVE_READY，否则 LIVE_ESTIMATE；
    - STRICT_PIT → HISTORICAL_STRICT（严格历史回测）。
    """
    st = (dec or {}).get("status")
    mode = (rv or {}).get("evidence_mode")
    ready = bool((rv or {}).get("decision_input_ready"))
    if st == schemas.DECISION_BLOCKED:
        return "BLOCKED"
    if st == schemas.DECISION_OK:
        if mode == "STRICT_PIT":
            return "HISTORICAL_STRICT"
        if mode == "LIVE_OBSERVED":
            return "LIVE_READY" if ready else "LIVE_ESTIMATE"
        return "INSUFFICIENT_EVIDENCE"
    if mode == "LIVE_OBSERVED":
        return "LIVE_ESTIMATE"
    return "INSUFFICIENT_EVIDENCE"


def _blocked_dec(reason, extra=None):
    d = {"status": schemas.DECISION_BLOCKED, "decision_status": schemas.DECISION_BLOCKED,
         "reason": reason, "blocked_reasons": [reason], "server_bound": True,
         "decision_grade": "BLOCKED", "readiness": "BLOCKED"}
    if extra:
        d.update(extra)
    return d


def _readiness_split(dec, rv):
    """P1-01(round2)：区分「历史证据资格」与「实时执行资格」，互不污染。"""
    st = (dec or {}).get("status")
    mode = (rv or {}).get("evidence_mode")
    # 历史证据资格：只依据 PIT/vendor/快照/时间等历史证据；与能否实时下单无关
    if mode == "STRICT_PIT":
        hist = "HISTORICAL_STRICT"
    elif mode == "LIVE_OBSERVED":
        hist = "HISTORICAL_UNVERIFIED"
    elif st == schemas.DECISION_BLOCKED:
        hist = "BLOCKED"
    else:
        hist = "INSUFFICIENT_EVIDENCE"
    # 实时执行资格（P0-04）：必须以 execution_price_status==LIVE_READY 为前提；
    # 历史收盘价/复权参考价只能作参考，绝不 LIVE_READY。
    if st == schemas.DECISION_BLOCKED:
        live = "BLOCKED"
    else:
        ep = (rv or {}).get("execution_price_status")
        if ep is None:
            # 兼容未提供该字段的旧调用：绝不因 RAW 价直接判 LIVE_READY（退化为参考，不能实时执行）
            ep = "HISTORICAL_REFERENCE"
        ready = bool((rv or {}).get("decision_input_ready"))
        if ep == "LIVE_READY" and ready and st == schemas.DECISION_OK:
            live = "LIVE_READY"
        elif mode == "LIVE_OBSERVED":
            live = "LIVE_ESTIMATE"
        else:
            live = "INSUFFICIENT_EVIDENCE"
    return {"historical_evidence_readiness": hist, "live_execution_readiness": live}


def _compute_server_bound(b):
    # P0-01(round2)/P0-05：服务器端可信输入解析 + 真实多周期参与（不静默只取第一个）
    symbol = b.get("symbol")
    pei = b.get("prediction_event_ids")
    pid = b.get("prediction_event_id")
    hb = decision_service.build_server_bound_horizons(symbol, pei, pid)
    _tr = hb.get("trace") or {}
    mh = {"requested": _tr.get("requested", []), "computed": _tr.get("computed", []),
          "per_horizon_status": hb.get("per_horizon_status") or {},
          "distribution_source": _tr.get("distribution_source")}
    if not hb.get("ok"):
        return _blocked_dec(hb.get("blocked_reason") or "server_bound_horizon_build_failed",
                            {"symbol": symbol, "multi_horizon": mh})
    horizons = hb["horizons"]; events = hb["events"]
    rep_ev = next(iter(events.values()))
    rv = decision_input_resolver.resolve_trusted_inputs(symbol, rep_ev, b.get("risk_params"))
    if not rv.get("ok"):
        _reasons = rv.get("blocked_reasons") or ["trusted_input_resolution_failed"]
        return _blocked_dec("trusted_input_resolution_failed",
                            {"symbol": symbol, "blocked_reasons": _reasons, "multi_horizon": mh,
                             "trusted_input_resolution": {"blocked_reasons": rv.get("blocked_reasons"),
                                                          "date_conflict": rv.get("date_conflict")}})
    dec = decision_service.compute_full_decision(
        symbol=symbol, base_time=b.get("base_time"), current_price=rv["current_price"],
        horizon_predictions=horizons, cost_cfg=rv["cost_cfg"], cost_evidence=rv["cost_evidence"],
        market_rule_evidence=rv["market_rule_evidence"], risk_params=rv["risk_params"],
        capital=b.get("capital"), shares=b.get("shares"), board=rv["board"], is_st=rv["is_st"],
        prev_close=rv["prev_close"], trade_date=rv["trade_date"], persist=bool(b.get("persist", True)),
        server_bound=True, prediction_event_ids=pei, prediction_event_id=pid,
        prediction_events=events)
    if isinstance(dec, dict):
        dec["trusted_input_resolution"] = rv.get("calculation_trace")
        dec["multi_horizon"] = mh
        split = _readiness_split(dec, rv)
        dec["historical_evidence_readiness"] = split["historical_evidence_readiness"]
        dec["live_execution_readiness"] = split["live_execution_readiness"]
        dec["readiness"] = split["live_execution_readiness"]
        dec["input_readiness"] = {
            "market_input_status": rv.get("market_input_status"),
            "trading_rule_status": rv.get("trading_rule_status"),
            "cost_config_status": rv.get("cost_config_status"),
            "trading_price_status": rv.get("trading_price_status"),
            "price_class": rv.get("price_class"),
            "execution_price_status": rv.get("execution_price_status"),
            "status_uncertain": rv.get("status_uncertain"),
            "decision_input_ready": rv.get("decision_input_ready"),
        }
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


def _build_card_payload(symbol, capital, mae_quantile=None, base_date=None, horizons=None):
    """Increment 26：在既有 /center payload 之上追加归一化验证等级 + 模型×周期对比（向后兼容超集）。
    §三（本轮）：mae_quantile ∈ {None(均值),p75,p90,p95} 作为显式风险偏好输入传给后端。"""
    from . import estimate_service, decision_card as _dc
    try:
        payload = estimate_service.build_center_payload(symbol=symbol, capital=capital, mae_quantile=mae_quantile,
                                                        base_date=base_date, horizon_ids=horizons)
        if not isinstance(payload, dict) or not payload.get("ok"):
            return payload if isinstance(payload, dict) else {"ok": False, "error": "center_payload_failed"}
        try:
            return _dc.build_decision_card(payload)
        except Exception as e:  # 富化失败不破坏原 payload
            _p = dict(payload)
            _p.setdefault("verification_grade", "CANNOT_VERIFY")
            _p["decision_card_error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
            return _p
    except Exception as e:  # noqa
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:200])}


@router.get("/center")
def decision_center(symbol: str = "600000", capital: float = 30000, mae_quantile: str = None,
                    base_date: str = None, horizons: str = None):
    """决策中心 payload；默认周期/最新行情保持兼容，可选 base_date 与 T+1,T+2,T+3 研究视图。"""
    return _build_card_payload(symbol, capital, mae_quantile, base_date=base_date, horizons=horizons)


@router.get("/card")
def decision_card_view(symbol: str = "600000", capital: float = 30000, mae_quantile: str = None,
                       base_date: str = None, horizons: str = None):
    """Increment 26 交易决策 MVP 决策卡：买入区间/最高买价/卖出/止盈止损/成本后收益与风险收益比 + 模型×周期对比 + 归一化验证等级（诚实标注；ELIGIBLE=0 时绝不为 VERIFIED_OOS）。"""
    return _build_card_payload(symbol, capital, mae_quantile, base_date=base_date, horizons=horizons)


@router.get("/{decision_id}")
def get_one(decision_id: str):
    rec = decision_repository.get_decision(decision_id)
    if not rec:
        return {"ok": False, "reason": "decision_not_found", "decision_id": decision_id}
    return {"ok": True, "decision": rec}
