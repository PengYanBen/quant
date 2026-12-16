"""增量13 买卖决策 API（复用 decision_service，不改旧接口）。

- POST /api/prediction/decision/full   一次性多周期比较 + 买入 + 卖出 + 收益/风险 + 依据
- POST /api/prediction/decision/buy    仅买入决策
- POST /api/prediction/decision/sell   仅卖出计划
- GET  /api/prediction/decision/horizons
- GET  /api/prediction/decision/history?symbol=
- GET  /api/prediction/decision/{decision_id}

所有计算在后端完成，前端不得自算买卖价。失败/缺证据返回带 decision_status 的结构（不抛 500）。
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


@router.get("/horizons")
def horizons():
    return {"ok": True, "horizons": schemas.HORIZON_ORDER, "formula_version": schemas.FORMULA_VERSION,
            "statuses": list(schemas.ALL_STATUSES)}


@router.post("/full")
async def full(request: Request):
    b = await _body(request)
    if not b.get("symbol") or b.get("current_price") is None or not isinstance(b.get("horizons"), dict):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = decision_service.compute_full_decision(
        symbol=b["symbol"], base_time=b.get("base_time"), current_price=float(b["current_price"]),
        horizon_predictions=b["horizons"], cost_cfg=_mk_cfg(b.get("cost_config")),
        cost_evidence=_mk_cost_ev(b.get("cost_evidence")),
        market_rule_evidence=_mk_rule_ev(b.get("market_rule_evidence")),
        risk_params=b.get("risk_params") or {}, capital=b.get("capital"), shares=b.get("shares"),
        board=b.get("board"), is_st=bool(b.get("is_st")), prev_close=b.get("prev_close"),
        trade_date=b.get("trade_date"), persist=bool(b.get("persist", True)),
        prediction_snapshot_id=b.get("prediction_snapshot_id"))
    return {"ok": True, "decision": dec}


@router.post("/buy")
async def buy(request: Request):
    b = await _body(request)
    if not b.get("symbol") or b.get("current_price") is None or not isinstance(b.get("horizons"), dict):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = decision_service.compute_full_decision(
        symbol=b["symbol"], base_time=b.get("base_time"), current_price=float(b["current_price"]),
        horizon_predictions=b["horizons"], cost_cfg=_mk_cfg(b.get("cost_config")),
        cost_evidence=_mk_cost_ev(b.get("cost_evidence")),
        market_rule_evidence=_mk_rule_ev(b.get("market_rule_evidence")),
        risk_params=b.get("risk_params") or {}, capital=b.get("capital"), shares=b.get("shares"),
        board=b.get("board"), is_st=bool(b.get("is_st")), prev_close=b.get("prev_close"),
        trade_date=b.get("trade_date"), persist=bool(b.get("persist", True)),
        prediction_snapshot_id=b.get("prediction_snapshot_id"))
    sel = dec.get("selection", {}).get("recommended")
    hres = dec.get("horizon_results", {})
    return {"ok": True, "decision_status": dec.get("status"), "recommended_horizon": sel,
            "horizon_results": hres, "selection": dec.get("selection"),
            "explanation": dec.get("explanation")}


@router.post("/sell")
async def sell(request: Request):
    b = await _body(request)
    if not b.get("symbol") or b.get("current_price") is None or not isinstance(b.get("horizons"), dict):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = decision_service.compute_full_decision(
        symbol=b["symbol"], base_time=b.get("base_time"), current_price=float(b["current_price"]),
        horizon_predictions=b["horizons"], cost_cfg=_mk_cfg(b.get("cost_config")),
        cost_evidence=_mk_cost_ev(b.get("cost_evidence")),
        market_rule_evidence=_mk_rule_ev(b.get("market_rule_evidence")),
        risk_params=b.get("risk_params") or {}, capital=b.get("capital"), shares=b.get("shares"),
        board=b.get("board"), is_st=bool(b.get("is_st")), prev_close=b.get("prev_close"),
        trade_date=b.get("trade_date"), persist=bool(b.get("persist", True)),
        prediction_snapshot_id=b.get("prediction_snapshot_id"))
    sells = {h: (ph.get("sell") or {}) for h, ph in dec.get("horizon_results", {}).items()}
    return {"ok": True, "decision_status": dec.get("status"),
            "recommended_horizon": dec.get("selection", {}).get("recommended"), "sell_plans": sells}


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
