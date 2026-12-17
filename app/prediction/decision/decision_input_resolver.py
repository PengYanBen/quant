"""增量13.6 P0-05（PR Review 加固版）：DecisionInputResolver —— 服务器端可信决策输入解析。

正式决策不再信任客户端提交的 current_price / prev_close / board / is_st / trade_date /
cost_config / cost_evidence / market_rule_evidence。服务器端从「预测事件关联的不可变 Data Snapshot」
重建行情，用服务器端证券状态 / 交易规则 / 版本化成本配置产生权威输入。

PR Review 修复（本版）：
- P0-02：新鲜度校验 fail-closed —— prediction_cutoff 缺失/非法、data_as_of 缺失/非法、
  data_as_of 晚于 cutoff、时间计算异常、stale（按 A 股交易日历计，非自然日）一律 BLOCKED；
  严禁 `except: pass`。
- P0-03：trade_date 由 DB Data Snapshot 的 data_asof 决定；事件 JSON data_as_of 仅作一致性校验，
  不一致 → BLOCKED 并在 trace 记录冲突；绝不静默选择客户端/事件日期。
- P0-04：证券状态未知（is_st_known/is_ipo_known/is_delisting_known）不得视为「已确认非 ST」；
  未知时采用**保守**规则（按 ST 处理，收窄合法价格带），readiness 反映证据不足；不编造历史 ST。
- 额外检查：区分 adjusted_price / raw_trade_price / reference_price；禁止将复权价直接当挂单价。

不放宽 PIT / OOS 门禁：strict 仍需 vendor vintage 证据；LIVE 由 classify_evidence_mode 判定。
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

_ADJUSTED_METHODS = {"qfq", "hfq", "qfq_factor", "hfq_factor", "forward", "backward"}
_RAW_METHODS = {"none", "raw", "bfq", "no", ""}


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


def _classify_trade_price(adjust, close):
    """区分复权价 / 原始可交易价 / 参考价。返回 (trading_price_status, adjusted_price, raw_trade_price)。"""
    a = str(adjust or "").lower()
    if a in _RAW_METHODS:
        return "RAW_TRADE_PRICE", None, close
    if a in _ADJUSTED_METHODS:
        return "ADJUSTED_ONLY_NOT_TRADABLE", close, None
    return "ADJUSTMENT_UNKNOWN", None, None


def resolve_trusted_inputs(symbol, event, user_risk_params=None):
    """根据预测事件关联的 Data Snapshot 解析服务器端权威决策输入（fail-closed）。"""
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

    # ===== P0-03：DB 快照 data_asof 是 trade_date 唯一权威来源；事件 data_as_of 仅一致性校验 =====
    db_data_as_of = str(meta.get("data_asof") or "").strip()[:10]
    if not db_data_as_of:
        return _blocked("data_as_of_missing_in_db", sym)
    do = timeutil.to_aware(db_data_as_of)
    if do is None:
        return _blocked("data_as_of_unparseable_in_db", sym)
    event_do_raw = event.get("data_as_of")
    event_do = str(event_do_raw).strip()[:10] if event_do_raw else None
    date_conflict = None
    if event_do and event_do != db_data_as_of:
        date_conflict = {"event_data_as_of": event_do, "db_data_asof": db_data_as_of}
        _b = _blocked("event_db_date_inconsistent(event=%s,db=%s)" % (event_do, db_data_as_of), sym)
        _b["date_conflict"] = date_conflict
        return _b
    trade_date = db_data_as_of  # 权威

    # ===== P0-02：新鲜度 fail-closed（缺 cutoff / 非法 / 异常 / stale 一律 BLOCKED）=====
    cutoff_raw = event.get("prediction_cutoff")
    if not cutoff_raw or (isinstance(cutoff_raw, str) and not cutoff_raw.strip()):
        return _blocked("prediction_cutoff_missing", sym)
    cutoff = timeutil.to_aware(cutoff_raw)
    if cutoff is None:
        return _blocked("prediction_cutoff_unparseable", sym)
    try:
        cutoff_day = cutoff.strftime("%Y-%m-%d")
        do_day = do.strftime("%Y-%m-%d")
        if do_day > cutoff_day:
            return _blocked("data_as_of_after_cutoff(db=%s>cutoff=%s)" % (do_day, cutoff_day), sym)
        from .. import trading_calendar as tcal
        tdays = tcal.trading_days_between(do_day, cutoff_day)   # 含两端；跨周末/节假日不计入
        trading_gap = max(0, len(tdays) - 1)                    # 排除 data_as_of 当天
        max_stale = int(getattr(pconfig, "PREDICTION_MAX_STALE_DAYS", 15))
        if trading_gap > max_stale:
            return _blocked("stale_or_suspended_quote(trading_gap=%s>%s; 行情可能过期或停牌，"
                            "缺少停牌/权威实时数据无法判定，不作为实时价)" % (trading_gap, max_stale), sym)
    except Exception as e:  # fail-closed，绝不 pass
        return _blocked("time_computation_error:%s: %s" % (type(e).__name__, str(e)[:120]), sym)

    # ===== P0-04：证券状态未知不得等于已确认非 ST；未知采用保守规则 =====
    status = security_status.get_status(sym, trade_date)
    board = status.get("board")
    if not board:
        return _blocked("board_unknown", sym)
    is_st_raw = status.get("is_st")
    is_st_known = bool(status.get("is_st_known", False))
    is_ipo_known = bool(status.get("is_ipo_known", False))
    is_delisting_known = bool(status.get("is_delisting_known", False))
    status_reference_price = status.get("reference_price")
    status_uncertain = security_status.status_is_uncertain(status)
    # 未知 ST 状态 → 保守按 ST 处理（收窄合法价格带，绝不用普通主板规则冒充已确认）
    effective_is_st = bool(is_st_raw) or (not is_st_known)
    security_type = "stock"
    _status_for_rule = dict(status)
    _status_for_rule["is_st"] = effective_is_st
    rule = trading_rules.get_rule(sym, trade_date, status=_status_for_rule, reference_price=prev_close)

    # ===== 额外检查：复权价 / 原始可交易价 / 参考价 =====
    adjust = meta.get("adjust")
    trading_price_status, adjusted_price, raw_trade_price = _classify_trade_price(adjust, close)
    reference_price_trade = raw_trade_price   # 挂单价只允许原始可交易价

    # 服务器端版本化成本配置 + 证据
    cost_cfg = get_server_cost_config(security_type)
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
        st_status=("ST" if effective_is_st else ("UNKNOWN" if not is_st_known else "")),
        price_limit_rule_version=rule.rule_id,
        effective_date=(trade_date or SERVER_COST_CONFIG_EFFECTIVE_DATE),
        data_source="server_trading_rules")

    rp_ok, rp_issues, rp_norm = validate_risk_params(user_risk_params)
    if not rp_ok:
        return _blocked(["invalid_risk_params:" + e for e in rp_issues], sym)

    try:
        evmode = pe.classify_evidence_mode(event).get("mode")
    except Exception:
        evmode = pe.EVIDENCE_NONE

    market_input_status = "PASS" if not status_uncertain else "UNCERTAIN"
    trading_rule_status = "PASS" if (not status_uncertain and not rule.status_uncertain) else "UNCERTAIN"
    cost_config_status = "PASS" if F.cost_evidence_confirmed(cost_ev) else "UNCERTAIN"
    tradable = (trading_price_status == "RAW_TRADE_PRICE")
    decision_input_ready = bool(
        tradable and not status_uncertain and not rule.status_uncertain
        and F.market_rule_confirmed(rule_ev) and F.cost_evidence_confirmed(cost_ev))

    trace = {
        "symbol": sym, "quote_type": "close",
        "current_price": round(close, 4), "prev_close": round(prev_close, 4),
        "adjusted_price": (round(adjusted_price, 4) if adjusted_price is not None else None),
        "raw_trade_price": (round(raw_trade_price, 4) if raw_trade_price is not None else None),
        "reference_price": (round(reference_price_trade, 4) if reference_price_trade is not None else None),
        "trading_price_status": trading_price_status, "adjust_method": str(adjust or "unknown"),
        "data_as_of": db_data_as_of, "data_as_of_source": "db_data_snapshot",
        "date_conflict": date_conflict, "trade_date": trade_date,
        "board": board, "is_st": effective_is_st, "is_st_known": is_st_known,
        "is_ipo_known": is_ipo_known, "is_delisting_known": is_delisting_known,
        "status_reference_price": status_reference_price, "status_uncertain": status_uncertain,
        "security_type": security_type,
        "limit_up_pct": rule.limit_up_pct, "limit_down_pct": rule.limit_down_pct,
        "trading_rule_id": rule.rule_id, "trading_rule_status_uncertain": rule.status_uncertain,
        "cost_config_version": cost_cfg.version, "tick_size": cost_cfg.tick_size, "lot_size": cost_cfg.lot_size,
        "input_data_snapshot_id": dsid, "prediction_event_id": event.get("prediction_event_id"),
        "evidence_mode": evmode, "risk_params": rp_norm,
        "market_input_status": market_input_status, "trading_rule_status": trading_rule_status,
        "cost_config_status": cost_config_status, "decision_input_ready": decision_input_ready,
        "source": "server_decision_input_resolver",
    }
    return {
        "ok": True, "status": "OK", "symbol": sym,
        "current_price": close, "prev_close": prev_close, "quote_type": "close",
        "data_as_of": db_data_as_of, "trade_date": trade_date,
        "board": board, "is_st": effective_is_st, "is_st_known": is_st_known,
        "is_ipo_known": is_ipo_known, "is_delisting_known": is_delisting_known,
        "status_uncertain": status_uncertain, "security_type": security_type,
        "adjusted_price": adjusted_price, "raw_trade_price": raw_trade_price,
        "reference_price": reference_price_trade, "trading_price_status": trading_price_status,
        "cost_cfg": cost_cfg, "cost_evidence": cost_ev, "market_rule_evidence": rule_ev,
        "risk_params": rp_norm, "evidence_mode": evmode,
        "market_input_status": market_input_status, "trading_rule_status": trading_rule_status,
        "cost_config_status": cost_config_status, "decision_input_ready": decision_input_ready,
        "calculation_trace": trace, "blocked_reasons": [],
    }
