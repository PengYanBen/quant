"""增量13.2 买卖决策 API（P0-02 强制门禁 + Section 5 数据契约）。

- POST /api/prediction/decision/full /buy /sell：**统一强制** require_prediction_event=True 与
  require_mae_provenance=True——客户端无法通过传 require_prediction_event=false 绕过门禁；
  缺有效预测事件 / 缺 MAE 证据 → 不返回正式 OK。
- GET  /api/prediction/decision/schema：前端五区域数据契约（字段含义）。
- GET  /horizons /history /{decision_id}：不变。
所有计算在后端完成，前端不得自算买卖价/收益；失败/缺证据返回带 decision_status 的结构（不抛 500）。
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


def _compute(b):
    """统一入口：强制严格门禁（不可被客户端 bypass）。"""
    return decision_service.compute_full_decision(
        symbol=b["symbol"], base_time=b.get("base_time"), current_price=float(b["current_price"]),
        horizon_predictions=b["horizons"], cost_cfg=_mk_cfg(b.get("cost_config")),
        cost_evidence=_mk_cost_ev(b.get("cost_evidence")),
        market_rule_evidence=_mk_rule_ev(b.get("market_rule_evidence")),
        risk_params=b.get("risk_params") or {}, capital=b.get("capital"), shares=b.get("shares"),
        board=b.get("board"), is_st=bool(b.get("is_st")), prev_close=b.get("prev_close"),
        trade_date=b.get("trade_date"), persist=bool(b.get("persist", True)),
        prediction_snapshot_id=b.get("prediction_snapshot_id"),
        prediction_event=b.get("prediction_event"),
        prediction_event_id=b.get("prediction_event_id"),
        prediction_events=b.get("prediction_events"),
        require_prediction_event=True,        # 强制，客户端无法关闭
        require_mae_provenance=True)          # 强制，客户端无法关闭


def _bad_request(b):
    return (not b.get("symbol") or b.get("current_price") is None
            or not isinstance(b.get("horizons"), dict))


@router.get("/horizons")
def horizons():
    return {"ok": True, "horizons": schemas.HORIZON_ORDER, "formula_version": schemas.FORMULA_VERSION,
            "statuses": list(schemas.ALL_STATUSES)}


@router.get("/schema")
def schema():
    """Section 5：前端五区域稳定数据契约（字段含义）。"""
    return {
        "ok": True, "formula_version": schemas.FORMULA_VERSION,
        "regions": {
            "1_horizon_comparison": {
                "desc": "持有周期比较 T+1/T+3/T+5",
                "fields": ["horizon", "net_return", "net_rr", "bearish_net", "status",
                           "reason", "quantile_coverage", "p50_prediction_error", "mae", "mfe",
                           "max_drawdown", "loss_probability", "mature_sample_count",
                           "oos_sample_count", "market_regime", "confidence_interval"],
                "note": "只有 status==OK 且买入 READY 才可正式推荐；模拟候选单列 simulated_candidates"},
            "2_buy_analysis": {
                "desc": "买入分析",
                "fields": ["reasonable_buy_low", "reasonable_buy_high", "preferred_entry_price",
                           "max_acceptable_buy_price", "no_buy_above_price", "order_shares",
                           "price_sensitivity", "buy_range_basis"],
                "note": "最高可接受买入价=max_acceptable_buy_price；超过 no_buy_above_price 不再买入；"
                        "首选挂单价格=preferred_entry_price；合理区间下限需价值依据，不用涨跌停下沿冒充"},
            "3_sell_analysis": {
                "desc": "卖出分析",
                "fields": ["breakeven_sell_price", "preferred_sell_price", "take_profit_1",
                           "take_profit_2", "stop_loss_price", "time_exit_price", "time_exit_date"],
                "note": "P50/P75/P90 仅情景价，非承诺成交价；止损不保证成交（跳空/跌停）"},
            "4_return_risk": {
                "desc": "收益风险 P10/P50/P90",
                "fields": ["net_profit_breakdown", "scenario_pnl", "mae", "mfe",
                           "max_drawdown", "risk_reward_ratio"],
                "note": "每情景含 毛利/佣金/印花税/过户费/滑点/净利润/净收益率，可重算"},
            "5_decision_evidence": {
                "desc": "决策依据",
                "fields": ["formula_version", "cost_config_version", "model_version", "feature_version",
                           "calibration_status", "pit_status", "prediction_event_id", "mae_provenance",
                           "sample_count", "calculation_trace"],
                "note": "prediction_event 必须由真实推理创建且经 PIT 证据重算；缺证据不得正式 OK"},
        },
        "statuses": list(schemas.ALL_STATUSES),
        "note": "前端只展示后端结果，不得自算买卖价/收益/成本。",
    }


@router.post("/full")
async def full(request: Request):
    b = await _body(request)
    if _bad_request(b):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = _compute(b)
    return {"ok": True, "decision": dec}


@router.post("/buy")
async def buy(request: Request):
    b = await _body(request)
    if _bad_request(b):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = _compute(b)
    return {"ok": True, "decision_status": dec.get("status"),
            "recommended_horizon": dec.get("selection", {}).get("recommended"),
            "horizon_results": dec.get("horizon_results", {}), "selection": dec.get("selection"),
            "buy_plans": {h: ((ph.get("buy") or {}).get("buy_price_plan") or {})
                          for h, ph in dec.get("per_horizon", {}).items()},
            "explanation": dec.get("explanation")}


@router.post("/sell")
async def sell(request: Request):
    b = await _body(request)
    if _bad_request(b):
        return {"ok": False, "decision_status": schemas.DECISION_BLOCKED,
                "reason": "missing symbol/current_price/horizons"}
    dec = _compute(b)
    sells = {h: (ph.get("sell") or {}) for h, ph in dec.get("per_horizon", {}).items()}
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
