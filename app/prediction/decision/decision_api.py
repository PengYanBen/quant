"""增量13.3 买卖决策 API（P0-01/P0-02 服务器端证据绑定 + Section 5 契约）。

正式接口 /full /buy /sell：
- **只接受** ``prediction_event_ids``（{horizon: prediction_event_id}）或单个 ``prediction_event_id``；
  后端从数据库读取不可变事件 + 事件携带的真实预测分布 + 供应商证据（server_bound）。
- **拒绝**客户端直接提交的 ``prediction_event`` 对象与 ``horizons`` 预测分布（防止伪造 PIT/分布）。
- 缺有效事件 / 供应商证据 / 分布 / 成熟 OOS MAE → BLOCKED，不返回正式 OK，客户端无法绕过。
GET /schema 五区域契约；GET /horizons /history /{id} 不变。
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields

from fastapi import APIRouter, Request

from . import decision_service, decision_repository, schemas
from .formulas import TradingCostConfig, TradingCostEvidence, MarketRuleEvidence

router = APIRouter(prefix="/api/prediction/decision", tags=["decision"])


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


def _formal_reject(b):
    """P0-01/P0-02：正式接口拒绝客户端预测载荷；只允许 prediction_event_id(s)。"""
    if isinstance(b.get("prediction_event"), dict):
        return _blocked("client_prediction_payload_forbidden_for_formal: 正式决策只接受 prediction_event_id / "
                        "prediction_event_ids，拒绝客户端提交的 prediction_event 对象")
    if isinstance(b.get("horizons"), dict) and b.get("horizons"):
        return _blocked("client_distribution_forbidden_for_formal: 正式决策不接受客户端传入的 horizons 预测分布，"
                        "请改传服务器端 prediction_event_id(s)")
    if not b.get("prediction_event_ids") and not b.get("prediction_event_id"):
        return _blocked("prediction_event_id_required: 正式决策必须提供服务器端 prediction_event_id 或 prediction_event_ids")
    if not b.get("symbol") or b.get("current_price") is None:
        return _blocked("missing symbol/current_price")
    return None


def _compute_server_bound(b):
    return decision_service.compute_full_decision(
        symbol=b["symbol"], base_time=b.get("base_time"), current_price=float(b["current_price"]),
        horizon_predictions={}, cost_cfg=_mk_cfg(b.get("cost_config")),
        cost_evidence=_mk_cost_ev(b.get("cost_evidence")),
        market_rule_evidence=_mk_rule_ev(b.get("market_rule_evidence")),
        risk_params=b.get("risk_params") or {}, capital=b.get("capital"), shares=b.get("shares"),
        board=b.get("board"), is_st=bool(b.get("is_st")), prev_close=b.get("prev_close"),
        trade_date=b.get("trade_date"), persist=bool(b.get("persist", True)),
        server_bound=True, prediction_event_ids=b.get("prediction_event_ids"),
        prediction_event_id=b.get("prediction_event_id"))


@router.get("/horizons")
def horizons():
    return {"ok": True, "horizons": schemas.HORIZON_ORDER, "formula_version": schemas.FORMULA_VERSION,
            "statuses": list(schemas.ALL_STATUSES)}


@router.get("/schema")
def schema():
    return {
        "ok": True, "formula_version": schemas.FORMULA_VERSION,
        "formal_request": {"prediction_event_ids": "{horizon: prediction_event_id} 或",
                           "prediction_event_id": "单个事件 id",
                           "forbidden": "prediction_event 对象 / horizons 分布（正式接口拒绝）"},
        "regions": {
            "1_horizon_comparison": ["horizon", "status", "quantiles", "net_return", "expected_net_return",
                                     "net_rr", "mae", "mfe", "loss_probability", "quantile_coverage",
                                     "p50_prediction_error", "max_drawdown", "reason"],
            "2_buy_analysis": ["legal_price_limit_low", "legal_price_limit_high", "reasonable_buy_low",
                               "reasonable_buy_high", "preferred_entry_price", "max_acceptable_buy_price",
                               "no_buy_above_price", "order_shares", "order_amount", "remaining_cash",
                               "buy_range_basis", "price_sensitivity"],
            "3_sell_analysis": ["breakeven_sell_price", "preferred_sell_price", "take_profit_1", "take_profit_2",
                                "stop_loss_price", "time_exit_price", "time_exit_date", "risk_notes"],
            "4_return_risk": ["net_profit_breakdown", "scenario_pnl", "expected_net_profit", "expected_net_return",
                              "mae", "mfe", "max_drawdown", "risk_reward_ratio"],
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
    return {"ok": True, "decision_status": dec.get("status"),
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
    return {"ok": True, "decision_status": dec.get("status"),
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
