"""增量13.6 P0-05（第二轮 PR Review 加固）：DecisionInputResolver —— 服务器端可信决策输入解析。

正式决策不信任客户端 current_price/prev_close/board/is_st/trade_date/cost_config/
cost_evidence/market_rule_evidence。服务器端从预测事件关联的不可变 Data Snapshot 重建行情。

第二轮 Review 修复：
- P0-02 复权识别：只有明确、经数据源契约确认的未复权标识（raw/none/bfq）才判 RAW_TRADE_PRICE；
  None / 空串 / unknown / 缺失 / 无法识别 / adjust 与 adjust_method 冲突 → ADJUSTMENT_UNKNOWN，阻断真实挂单价。
- P0-03 快照内容一致性：meta.data_asof / date_max / 重建 df 最大日期、row_count、date_min、
  content_hash 逐项核对；重复/非递增/非法日期、异常价格 → 结构化 blocked_reasons。
- P0-04 交易日历可信：新鲜度仅在权威日历(或 test 注入)下作为通过依据；fallback_weekday → 不通过(标记
  UNVERIFIED)；空日历/越界/异常 → BLOCKED；不把周末节假日当停牌、无停牌数据如实标注。
- 额外：区分 adjusted_price / raw_trade_price / reference_price。

不放宽 PIT/OOS 门禁：strict 仍需 vendor vintage 证据；LIVE 由 classify_evidence_mode 判定。
"""
from __future__ import annotations

from . import formulas as F
from .. import config as pconfig
from .. import phase1_store as ps
from .. import trading_rules, security_status, timeutil
from .. import prediction_events as pe

SERVER_COST_CONFIG_VERSION = "cn_a_share_server_default_v1"
SERVER_COST_CONFIG_EFFECTIVE_DATE = "2026-01-01"

RISK_PARAM_BOUNDS = {
    "r_min": (0.0, 1.0),
    "dd_max_ratio": (0.0, 1.0),
    "rr_min": (0.0, 100.0),
    "max_acceptable_loss_ratio": (0.0, 1.0),
    "alpha": (0.0, 20.0),
    "gap_ratio": (0.0, 1.0),
    "min_stop_dist": (0.0, 1.0),
}

# 只有明确、经契约确认的「未复权」标识才允许 RAW_TRADE_PRICE（P0-02）
_CONFIRMED_RAW_METHODS = {"raw", "none", "bfq"}          # 不复权/原始成交价
_ADJUSTED_METHODS = {"qfq", "hfq", "qfq_factor", "hfq_factor", "forward", "backward"}


def get_server_cost_config(security_type="stock") -> F.TradingCostConfig:
    """服务器端版本化默认成本配置（服务端管理，客户端不可覆盖）。默认=估算（非券商核验）。"""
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
    issues, norm = [], {}
    if rp is None:
        return True, issues, {}
    if not isinstance(rp, dict):
        return False, ["risk_params_not_dict"], {}
    for k, v in rp.items():
        if k not in RISK_PARAM_BOUNDS:
            issues.append("unknown_risk_param(%s)" % k); continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            issues.append("risk_param_not_number(%s)" % k); continue
        lo, hi = RISK_PARAM_BOUNDS[k]
        if not (lo <= float(v) <= hi):
            issues.append("risk_param_out_of_range(%s=%s not in [%s,%s])" % (k, v, lo, hi)); continue
        norm[k] = float(v)
    return (len(issues) == 0), issues, norm


def _blocked(reasons, symbol=None):
    return {"ok": False, "status": "BLOCKED", "symbol": symbol,
            "blocked_reasons": reasons if isinstance(reasons, list) else [reasons]}


def _classify_trade_price(adjust, adjust_method, close):
    """P0-02：区分复权价/原始可交易价/参考价。返回 (status, adjusted_price, raw_trade_price, basis)。

    只有 adjust ∈ 已确认未复权标识 且与 adjust_method 不冲突 → RAW_TRADE_PRICE。
    None / 空串 / unknown / 缺失 / 无法识别 / 冲突 → ADJUSTMENT_UNKNOWN（阻断挂单价）。
    """
    a = None if adjust is None else str(adjust).strip().lower()
    m = None if adjust_method is None else str(adjust_method).strip().lower()
    basis = {"adjust": adjust, "adjust_method": adjust_method}
    # adjust 与 adjust_method 冲突（两者都明确却不是同一语义）
    if a and m and a != m:
        basis["conflict"] = "%s!=%s" % (a, m)
        return "ADJUSTMENT_UNKNOWN", None, None, basis
    eff = a or m
    if eff is None or eff == "" or eff == "unknown":
        basis["reason"] = "adjust_missing_or_unknown"
        return "ADJUSTMENT_UNKNOWN", None, None, basis
    if eff in _ADJUSTED_METHODS:
        basis["reason"] = "adjusted_series"
        return "ADJUSTED_ONLY_NOT_TRADABLE", close, None, basis
    if eff in _CONFIRMED_RAW_METHODS:
        basis["reason"] = "confirmed_raw"
        return "RAW_TRADE_PRICE", None, close, basis
    basis["reason"] = "unrecognized_adjust_method"
    return "ADJUSTMENT_UNKNOWN", None, None, basis


# P0-04（增量13.9）：统一价格类型枚举
PRICE_CLASS_HISTORICAL_CLOSE = "HISTORICAL_CLOSE"
PRICE_CLASS_LATEST_MARKET_QUOTE = "LATEST_MARKET_QUOTE"
PRICE_CLASS_LIVE_EXECUTABLE_QUOTE = "LIVE_EXECUTABLE_QUOTE"
PRICE_CLASS_ADJUSTED_REFERENCE_PRICE = "ADJUSTED_REFERENCE_PRICE"
PRICE_CLASS_UNKNOWN = "UNKNOWN"
PRICE_CLASSES = (PRICE_CLASS_HISTORICAL_CLOSE, PRICE_CLASS_LATEST_MARKET_QUOTE,
                 PRICE_CLASS_LIVE_EXECUTABLE_QUOTE, PRICE_CLASS_ADJUSTED_REFERENCE_PRICE,
                 PRICE_CLASS_UNKNOWN)


def _classify_price_class(meta, trading_price_status):
    """P0-04：区分历史收盘 / 最新行情 / 实时可执行 / 复权参考 / 未知。
    Data Snapshot 默认为历史收盘；只有快照显式声明实时报价且带有效报价时间，才可能归为实时类型。
    返回 (price_class, quote_time)。
    """
    m = meta or {}
    q = str(m.get("quote_type") or m.get("price_type") or "").strip().lower()
    qt = m.get("quote_time") or m.get("quote_timestamp")
    if trading_price_status == "ADJUSTED_ONLY_NOT_TRADABLE":
        return PRICE_CLASS_ADJUSTED_REFERENCE_PRICE, None
    if trading_price_status == "ADJUSTMENT_UNKNOWN":
        return PRICE_CLASS_UNKNOWN, None
    if q in ("live", "realtime", "real_time", "live_executable", "tick") and qt:
        return PRICE_CLASS_LIVE_EXECUTABLE_QUOTE, qt
    if q in ("latest", "latest_market_quote", "snapshot_quote", "quote") and qt:
        return PRICE_CLASS_LATEST_MARKET_QUOTE, qt
    return PRICE_CLASS_HISTORICAL_CLOSE, None


def _classify_execution_price_status(price_class, quote_time, freshness_ok, status_uncertain,
                                     rule_confirmed, cost_confirmed):
    """P0-04：实时执行资格。历史/复权参考价只能作参考，绝不 LIVE_READY；
    实时可执行报价须同时具备有效报价时间、行情新鲜、状态已知、交易规则与成本确认。
    返回 {LIVE_READY, LIVE_ESTIMATE, HISTORICAL_REFERENCE, UNKNOWN}。
    """
    if price_class == PRICE_CLASS_UNKNOWN:
        return "UNKNOWN"
    if price_class in (PRICE_CLASS_HISTORICAL_CLOSE, PRICE_CLASS_ADJUSTED_REFERENCE_PRICE):
        return "HISTORICAL_REFERENCE"
    if price_class == PRICE_CLASS_LIVE_EXECUTABLE_QUOTE:
        if quote_time and freshness_ok and not status_uncertain and rule_confirmed and cost_confirmed:
            return "LIVE_READY"
        return "LIVE_ESTIMATE"
    if price_class == PRICE_CLASS_LATEST_MARKET_QUOTE:
        return "LIVE_ESTIMATE"
    return "UNKNOWN"


def _verify_snapshot_content(meta, df):
    """P0-03：验证 metadata 与重建 OHLCV 内容一致。返回 (ok, issues, info)。"""
    import pandas as pd
    from .. import data_versioning as dv
    issues = []
    try:
        dates = pd.to_datetime(df["date"], errors="coerce")
    except Exception:
        return False, ["snapshot_date_column_invalid"], {}
    if dates.isna().any():
        issues.append("snapshot_illegal_date")
    dstr = dates.dt.strftime("%Y-%m-%d")
    if dstr.duplicated().any():
        issues.append("snapshot_duplicate_date")
    if not dates.is_monotonic_increasing:
        issues.append("snapshot_date_not_increasing")
    df_min = str(dstr.iloc[0]) if len(dstr) else None
    df_max = str(dstr.iloc[-1]) if len(dstr) else None
    m_asof = str(meta.get("data_asof") or "").strip()[:10]
    m_date_max = str(meta.get("date_max") or "").strip()[:10]
    m_date_min = str(meta.get("date_min") or "").strip()[:10]
    if not m_date_max:
        issues.append("snapshot_metadata_date_max_missing")
    if not m_date_min:
        issues.append("snapshot_metadata_date_min_missing")
    if m_date_max and m_date_max != df_max:
        issues.append("snapshot_date_max_mismatch(meta=%s,df=%s)" % (m_date_max, df_max))
    if m_date_min and m_date_min != df_min:
        issues.append("snapshot_date_min_mismatch(meta=%s,df=%s)" % (m_date_min, df_min))
    if m_asof and m_date_max and m_asof != m_date_max:
        issues.append("snapshot_data_asof_vs_date_max_mismatch(%s!=%s)" % (m_asof, m_date_max))
    if m_asof and df_max and m_asof != df_max:
        issues.append("snapshot_data_asof_vs_content_max_mismatch(%s!=%s)" % (m_asof, df_max))
    rc = meta.get("row_count")
    if rc is None:
        issues.append("snapshot_row_count_missing")
    else:
        try:
            if int(rc) != len(df):
                issues.append("snapshot_row_count_mismatch(meta=%s,df=%s)" % (rc, len(df)))
        except Exception:
            issues.append("snapshot_row_count_invalid")
    m_hash = meta.get("content_hash")
    recomputed = None
    try:
        # df 即由 Data Snapshot 的 content_json 重建出的内容（reconstruct_snapshot_df）
        recomputed = dv.content_hash(df)
    except Exception as e:  # noqa
        issues.append("snapshot_content_rebuild_error:%s" % type(e).__name__)
    if not m_hash:
        issues.append("snapshot_content_hash_missing")
    elif recomputed is not None and str(recomputed) != str(m_hash):
        issues.append("snapshot_content_hash_mismatch(recomputed=%s,stored=%s)"
                      % (str(recomputed)[:10], str(m_hash)[:10]))
    for c in ("open", "high", "low", "close"):
        if c in df.columns:
            try:
                vals = pd.to_numeric(df[c], errors="coerce")
                if vals.isna().any() or (vals <= 0).any():
                    issues.append("snapshot_price_invalid(%s)" % c)
            except Exception:
                issues.append("snapshot_price_invalid(%s)" % c)
    info = {"data_asof": m_asof, "date_min": m_date_min, "date_max": m_date_max,
            "df_date_min": df_min, "df_date_max": df_max, "row_count": len(df),
            "content_hash_match": bool(m_hash) and recomputed is not None and str(recomputed) == str(m_hash)}
    return (len(issues) == 0), issues, info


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

    # ===== P0-03：快照内容一致性（data_asof/date_max/row_count/content_hash/日期/价格）=====
    snap_ok, snap_issues, snap_info = _verify_snapshot_content(meta, df)
    if not snap_ok:
        _b = _blocked(["snapshot_inconsistent:" + x for x in snap_issues], sym)
        _b["snapshot_consistency"] = snap_info
        return _b

    try:
        close = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2])
    except Exception:
        return _blocked("data_snapshot_price_unavailable", sym)
    if not (close > 0) or not (prev_close > 0):
        return _blocked("data_snapshot_invalid_price", sym)

    # ===== P0-03：DB 快照 data_asof 是 trade_date 唯一权威；事件 data_as_of 仅一致性校验 =====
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
    trade_date = db_data_as_of

    # ===== P0-02：新鲜度 fail-closed（缺 cutoff / 非法 / 异常 / stale 一律 BLOCKED）=====
    cutoff_raw = event.get("prediction_cutoff")
    if not cutoff_raw or (isinstance(cutoff_raw, str) and not cutoff_raw.strip()):
        return _blocked("prediction_cutoff_missing", sym)
    cutoff = timeutil.to_aware(cutoff_raw)
    if cutoff is None:
        return _blocked("prediction_cutoff_unparseable", sym)
    do_day = do.strftime("%Y-%m-%d")
    cutoff_day = cutoff.strftime("%Y-%m-%d")
    if do_day > cutoff_day:
        return _blocked("data_as_of_after_cutoff(db=%s>cutoff=%s)" % (do_day, cutoff_day), sym)

    # ===== P0-04：交易日历权威性（新鲜度仅权威日历可作为通过依据）=====
    try:
        from .. import trading_calendar as tcal
        cal_info = tcal.calendar_info() or {}
        cal_days = cal_info.get("days") or []
        cal_auth = bool(tcal.is_authoritative())
        cal_source = cal_info.get("source")
        cal_start = cal_info.get("coverage_start")
        cal_end = cal_info.get("coverage_end")
        if not cal_days:
            return _blocked("calendar_empty: 交易日历为空，无法校验行情新鲜度", sym)
        if cal_start and do_day < str(cal_start):
            return _blocked("data_as_of_before_calendar_coverage(%s<%s)" % (do_day, cal_start), sym)
        if cal_end and cutoff_day > str(cal_end):
            return _blocked("cutoff_beyond_calendar_coverage(%s>%s)" % (cutoff_day, cal_end), sym)
        tdays = tcal.trading_days_between(do_day, cutoff_day)
        trading_gap = max(0, len(tdays) - 1)
        max_stale = int(getattr(pconfig, "PREDICTION_MAX_STALE_DAYS", 15))
        if trading_gap > max_stale:
            return _blocked("stale_or_suspended_quote(trading_gap=%s>%s; 行情可能过期或停牌，"
                            "缺少停牌/权威实时数据无法判定，不作为实时价)" % (trading_gap, max_stale), sym)
    except Exception as e:  # fail-closed
        return _blocked("time_computation_error:%s: %s" % (type(e).__name__, str(e)[:120]), sym)
    # 非权威日历（fallback_weekday）即便未 stale 也不能作为正式「通过」依据
    freshness_ok = cal_auth
    freshness_reasons = [] if cal_auth else ["calendar_not_authoritative(source=%s)" % cal_source]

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
    effective_is_st = bool(is_st_raw) or (not is_st_known)
    security_type = "stock"
    _status_for_rule = dict(status); _status_for_rule["is_st"] = effective_is_st
    rule = trading_rules.get_rule(sym, trade_date, status=_status_for_rule, reference_price=prev_close)

    # ===== P0-02：复权 / 原始可交易价识别 =====
    trading_price_status, adjusted_price, raw_trade_price, price_basis = _classify_trade_price(
        meta.get("adjust"), meta.get("adjust_method"), close)
    reference_price_trade = raw_trade_price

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
    # ===== P0-04：统一价格类型 + 实时可执行资格（历史快照绝不 LIVE_READY）=====
    price_class, quote_time = _classify_price_class(meta, trading_price_status)
    execution_price_status = _classify_execution_price_status(
        price_class, quote_time, freshness_ok, status_uncertain,
        F.market_rule_confirmed(rule_ev), F.cost_evidence_confirmed(cost_ev))
    tradable = (trading_price_status == "RAW_TRADE_PRICE")
    decision_input_ready = bool(
        tradable and freshness_ok and not status_uncertain and not rule.status_uncertain
        and F.market_rule_confirmed(rule_ev) and F.cost_evidence_confirmed(cost_ev))

    trace = {
        "symbol": sym, "quote_type": "close",
        "current_price": round(close, 4), "prev_close": round(prev_close, 4),
        "adjusted_price": (round(adjusted_price, 4) if adjusted_price is not None else None),
        "raw_trade_price": (round(raw_trade_price, 4) if raw_trade_price is not None else None),
        "reference_price": (round(reference_price_trade, 4) if reference_price_trade is not None else None),
        "trading_price_status": trading_price_status, "price_classification_basis": price_basis,
        "price_class": price_class, "quote_time": quote_time,
        "execution_price_status": execution_price_status,
        "data_as_of": db_data_as_of, "data_as_of_source": "db_data_snapshot",
        "date_conflict": date_conflict, "trade_date": trade_date,
        "snapshot_consistency": snap_info,
        "freshness_ok": freshness_ok, "freshness_reasons": freshness_reasons,
        "calendar_source": cal_source, "calendar_authoritative": cal_auth,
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
        "price_class": price_class, "quote_time": quote_time,
        "execution_price_status": execution_price_status,
        "freshness_ok": freshness_ok, "calendar_authoritative": cal_auth,
        "cost_cfg": cost_cfg, "cost_evidence": cost_ev, "market_rule_evidence": rule_ev,
        "risk_params": rp_norm, "evidence_mode": evmode,
        "market_input_status": market_input_status, "trading_rule_status": trading_rule_status,
        "cost_config_status": cost_config_status, "decision_input_ready": decision_input_ready,
        "calculation_trace": trace, "snapshot_consistency": snap_info, "blocked_reasons": [],
    }
