"""增量13.6 P0-05：DecisionInputResolver —— 服务器端可信决策输入解析。

正式决策不再信任客户端提交的 current_price / prev_close / board / is_st / trade_date /
cost_config / cost_evidence / market_rule_evidence。服务器端从「预测事件关联的不可变 Data Snapshot」
重建行情，用服务器端证券状态 / 交易规则 / 版本化成本配置产生权威输入；客户端只允许提交
symbol / prediction_event_id(s) / capital / shares / 受限 risk_params。

本模块只做「解析 + 校验」，不改动 PIT / OOS 门禁：strict PIT 仍需 vendor vintage 证据，
LIVE 证据由 prediction_events.classify_evidence_mode 判定。
"""
from __future__ import annotations

from . import formulas as F
from .. import config as pconfig
from .. import phase1_store as ps
from .. import trading_rules, security_status, timeutil
from .. import prediction_events as pe

# 服务器端版本化默认成本配置（A 股普通股票；平台默认，非券商核验）
SERVER_COST_CONFIG_VERSION = "cn_a_share_server_default_v1"
SERVER_COST_CONFIG_EFFECTIVE_DATE = "2026-01-01"

# risk_params 允许的键与取值范围（越界/类型不符/未知键 → 拒绝，防绕过硬性限制）
RISK_PARAM_BOUNDS = {
    "r_min": (0.0, 1.0),
    "dd_max_ratio": (0.0, 1.0),
    "rr_min": (0.0, 100.0),
    "max_acceptable_loss_ratio": (0.0, 1.0),
    "alpha": (0.0, 20.0),
    "gap_ratio": (0.0, 1.0),
    "min_stop_dist": (0.0, 1.0),
}


def get_server_cost_config(security_type="stock") -> F.TradingCostConfig:
    """服务器端版本化默认成本配置（服务端管理，客户端不可覆盖）。"""
    return F.TradingCostConfig(
        security_type=(security_type or "stock"),
        version=SERVER_COST_CONFIG_VERSION,
        effective_date=SERVER_COST_CONFIG_EFFECTIVE_DATE,
        cost_status="server_managed_default",
    )


def _exchange_of(board, code):
    c = str(code or "")
    if board == "bse" or c.startswith(("8", "4", "920", "83", "87", "43")):
        return "BSE"
    if c.startswith(("60", "68", "51", "58", "11", "500", "900")):
        return "SSE"
    if c.startswith(("00", "30", "12", "15", "16", "18", "159")):
        return "SZSE"
    return "SSE"


def validate_risk_params(rp):
    """类型/范围校验。返回 (ok, issues, normalized_risk_params)。未知键或越界一律拒绝。"""
    issues, norm = [], {}
    if rp is None:
        return True, issues, {}
    if not isinstance(rp, dict):
        return False, ["risk_params_not_dict"], {}
    for k, v in rp.items():
        if k not in RISK_PARAM_BOUNDS:
            issues.append("unknown_risk_param(%s)" % k)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            issues.append("risk_param_not_number(%s)" % k)
            continue
        lo, hi = RISK_PARAM_BOUNDS[k]
        if not (lo <= float(v) <= hi):
            issues.append("risk_param_out_of_range(%s=%s not in [%s,%s])" % (k, v, lo, hi))
            continue
        norm[k] = float(v)
    return (len(issues) == 0), issues, norm


def _blocked(reasons, symbol=None):
    return {"ok": False, "status": "BLOCKED", "symbol": symbol,
            "blocked_reasons": reasons if isinstance(reasons, list) else [reasons]}


def resolve_trusted_inputs(symbol, event, user_risk_params=None):
    """根据预测事件关联的 Data Snapshot 解析服务器端权威决策输入。

    返回 dict：ok / status / blocked_reasons / current_price / prev_close / quote_type /
    data_as_of / trade_date / board / is_st / security_type / cost_cfg / cost_evidence /
    market_rule_evidence / risk_params / evidence_mode / calculation_trace。
    """
    sym = str(symbol or "").strip()
    if not sym:
        return _blocked("symbol_missing", sym)
    if not event:
        return _blocked("prediction_event_missing", sym)
    if str(event.get("symbol") or "") != sym:
        return _blocked("event_symbol_mismatch(event=%s,request=%s)" % (event.get("symbol"), sym), sym)
    dsid = event.get("input_data_snapshot_id")
    if not dsid:
        return _blocked("data_snapshot_id_missing", sym)
    meta = ps.get_data_snapshot(dsid)
    if not meta:
        return _blocked("data_snapshot_not_found(%s)" % dsid, sym)
    if str(meta.get("symbol") or "") != sym:
        return _blocked("data_snapshot_symbol_mismatch", sym)
    df = ps.reconstruct_snapshot_df(dsid)
    if df is None or len(df) < 2:
        return _blocked("data_snapshot_unavailable_or_too_short", sym)

    try:
        close = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2])
    except Exception:
        return _blocked("data_snapshot_price_unavailable", sym)
    if not (close > 0) or not (prev_close > 0):
        return _blocked("data_snapshot_invalid_price", sym)

    data_as_of = str(meta.get("data_asof") or "").strip()[:10]
    trade_date = str(event.get("data_as_of") or data_as_of or "").strip()[:10] or None
    cutoff = timeutil.to_aware(event.get("prediction_cutoff"))
    do = timeutil.to_aware(data_as_of)
    if do is None:
        return _blocked("data_as_of_missing_in_db", sym)
    if cutoff is not None:
        try:
            delta = (timeutil.to_aware(cutoff) - timeutil.to_aware(do)).days
            max_stale = int(getattr(pconfig, "PREDICTION_MAX_STALE_DAYS", 15))
            if delta > max_stale:
                return _blocked("stale_quote(%s>%s days)" % (delta, max_stale), sym)
        except Exception:
            pass

    # 服务器端证券状态 + 交易规则（忽略客户端 board/is_st）
    status = security_status.get_status(sym, trade_date)
    board = status.get("board")
    is_st = bool(status.get("is_st"))
    security_type = "stock"
    rule = trading_rules.get_rule(sym, trade_date, status=status, reference_price=prev_close)

    # 服务器端版本化成本配置
    cost_cfg = get_server_cost_config(security_type)
    # 成本证据：反映真实 cost_status（server_managed_default 非 broker 核验 → 不臆造 confirmed）
    _conf = cost_cfg.cost_status if cost_cfg.cost_status in ("broker_verified", "user_confirmed") else ""
    cost_ev = F.TradingCostEvidence(
        broker_or_account_source="server_managed_default" if _conf else "",
        commission_rate=cost_cfg.commission_rate, commission_min=cost_cfg.commission_min,
        stamp_tax_rate=cost_cfg.stamp_tax_rate, transfer_fee_rate=cost_cfg.transfer_fee_rate,
        buy_slippage_rate=cost_cfg.buy_slippage_rate, sell_slippage_rate=cost_cfg.sell_slippage_rate,
        config_version=cost_cfg.version, effective_date=cost_cfg.effective_date,
        confirmed_status=_conf)
    rule_ev = F.MarketRuleEvidence(
        exchange=_exchange_of(board, sym), board=board, security_type=security_type,
        st_status=("ST" if is_st else ""), price_limit_rule_version=rule.rule_id,
        effective_date=(trade_date or SERVER_COST_CONFIG_EFFECTIVE_DATE),
        data_source="server_trading_rules")

    rp_ok, rp_issues, rp_norm = validate_risk_params(user_risk_params)
    if not rp_ok:
        return _blocked(["invalid_risk_params:" + e for e in rp_issues], sym)

    # 证据模式（STRICT_PIT / LIVE_OBSERVED / NONE）——只读判定，不放宽门禁
    try:
        evmode = pe.classify_evidence_mode(event).get("mode")
    except Exception:
        evmode = pe.EVIDENCE_NONE

    trace = {
        "symbol": sym, "quote_type": "close", "current_price": round(close, 4),
        "prev_close": round(prev_close, 4), "data_as_of": data_as_of, "trade_date": trade_date,
        "board": board, "is_st": is_st, "security_type": security_type,
        "limit_up_pct": rule.limit_up_pct, "limit_down_pct": rule.limit_down_pct,
        "trading_rule_id": rule.rule_id, "trading_rule_status_uncertain": rule.status_uncertain,
        "cost_config_version": cost_cfg.version, "tick_size": cost_cfg.tick_size, "lot_size": cost_cfg.lot_size,
        "input_data_snapshot_id": dsid, "prediction_event_id": event.get("prediction_event_id"),
        "evidence_mode": evmode, "risk_params": rp_norm,
        "source": "server_decision_input_resolver",
    }
    return {
        "ok": True, "status": "OK", "symbol": sym,
        "current_price": close, "prev_close": prev_close, "quote_type": "close",
        "data_as_of": data_as_of, "trade_date": trade_date,
        "board": board, "is_st": is_st, "security_type": security_type,
        "cost_cfg": cost_cfg, "cost_evidence": cost_ev, "market_rule_evidence": rule_ev,
        "risk_params": rp_norm, "evidence_mode": evmode, "calculation_trace": trace,
        "blocked_reasons": [],
    }
