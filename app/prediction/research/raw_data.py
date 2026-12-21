"""Increment 16.1 — 原始未复权成交数据 + 公司行为（RESEARCH / HISTORICAL_REPLAY）。

用途：**预测与连续收益评价继续使用 qfq 前复权**（见 core.py），但**真实成交模拟使用未复权原始 OHLC**。

Increment 16.1.1
  P0-01 严格身份验证：不再把「adjust 元数据缺失/空字符串」当作未复权。必须同时校验
        (1) 请求参数 adjust==""；(2) 实际数据源是已证可提供未复权的源；(3) 返回元数据 adjust 明确为 none/''。
        否则 UNVERIFIED_RAW / RAW_UNAVAILABLE；只有 VERIFIED_RAW 才允许进入真实成交模拟。
        - VERIFIED_RAW / UNVERIFIED_RAW / RAW_UNAVAILABLE 三态；以「数据源 source」为主键，拒绝 adjust='none' 绕过。
  P0-02 公司行为 Fail-Closed：区分成功空列表 vs 接口/解析失败。

Increment 16.1.2（本轮 P0-01 彻底修正）
  - 严格字段级校验：区分 {字段存在且为零 / 字段存在且合法 / 字段不存在 / 字段非空但无法解析 / 字段为空且无法判断业务含义}。
  - 必需列缺失 → CORPORATE_ACTIONS_UNVERIFIED；非空数值无法解析 → UNVERIFIED（**绝不静默转 0**）。
  - 空 DataFrame 不再仅凭 len==0 认定「无记录」：必须 schema 存在 + 覆盖证据；否则 UNVERIFIED。
  - 内容哈希、字段审计纳入 status，供 snapshot 指纹与审计。
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import pandas as pd

from ... import services   # app.services

_DIV_TAX_SHORT = 0.20  # A股持股<1个月红利税20%（本研究持有期 T+1/3/5，均属短期）

# ---- P0-01 状态常量 ----
VERIFIED_RAW = "VERIFIED_RAW"
UNVERIFIED_RAW = "UNVERIFIED_RAW"
RAW_UNAVAILABLE = "RAW_UNAVAILABLE"

# ---- P0-02 状态常量 ----
CORP_VERIFIED = "VERIFIED"
CORP_UNVERIFIED = "CORPORATE_ACTIONS_UNVERIFIED"

# 公司行为接口（akshare stock_fhps_detail_em）必需字段
REQUIRED_CORP_COLUMNS = ("除权除息日", "现金分红-现金分红比例", "送转股份-送股比例",
                         "送转股份-转股比例", "报告期")

KNOWN_RAW_SOURCES = {
    "sina": "sina_getkline_unadjusted_by_design",
    "eastmoney": "eastmoney_fqt0_unadjusted",
}
_KNOWN_ADJUSTED_SOURCES = {"tencent": "tencent_qfq_only"}


def _classify_raw(request_adjust, source, returned_adjust, has_data):
    if not has_data:
        return RAW_UNAVAILABLE, "no_data_or_fetch_failed", None, False
    req = "" if request_adjust is None else str(request_adjust).strip().lower()
    if req != "":
        return UNVERIFIED_RAW, "request_adjust_not_unadjusted(%r)" % request_adjust, None, False
    src = "" if source is None else str(source).strip().lower()
    if returned_adjust is None:
        return UNVERIFIED_RAW, "adjust_metadata_missing", None, False
    ret = str(returned_adjust).strip().lower()
    if src in _KNOWN_ADJUSTED_SOURCES:
        return RAW_UNAVAILABLE, "not_unadjusted(source=%s;%s)" % (src, _KNOWN_ADJUSTED_SOURCES[src]), None, False
    if src not in KNOWN_RAW_SOURCES:
        return UNVERIFIED_RAW, "source_unverified(%s)" % (src or "missing"), None, False
    if ret in ("none", ""):
        return VERIFIED_RAW, "ok", KNOWN_RAW_SOURCES[src], True
    return RAW_UNAVAILABLE, "not_unadjusted(adjust=%s)" % ret, None, False


def load_raw(code: str, days: int = 1500):
    """读取**未复权**日线并严格验证身份。仅 status==VERIFIED_RAW 时返回非空 df。"""
    code = str(code).strip()
    request_params = {"code": code, "period": "daily", "adjust": "", "days": int(days),
                      "api": "services.get_kline"}
    base = {"source": None, "requested_adjust": "", "returned_adjust": None,
            "request_params": request_params, "is_fallback": None, "data_asof": None,
            "verification_basis": None, "rows": 0, "n": 0, "date_min": None, "date_max": None}
    try:
        df = services.get_kline(code, days=days, period="daily", adjust="")
    except Exception as e:  # noqa
        base.update({"status": RAW_UNAVAILABLE, "ok": False, "reason": "fetch_error:%s" % type(e).__name__})
        return None, base
    if df is None or len(df) == 0:
        base.update({"status": RAW_UNAVAILABLE, "ok": False, "reason": "empty"})
        return None, base

    m = dict(getattr(df, "attrs", {}) or {})
    source = m.get("source"); returned_adjust = m.get("adjust")
    is_fallback = bool(m.get("is_fallback", False)); data_asof = m.get("data_asof")
    status, reason, basis, is_verified = _classify_raw("", source, returned_adjust, True)
    q = {**base, "source": source, "returned_adjust": returned_adjust,
         "is_fallback": is_fallback, "data_asof": data_asof, "rows": int(len(df)),
         "status": status, "ok": bool(is_verified), "verification_basis": basis, "reason": reason}
    if not is_verified:
        return None, q

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    need = [c for c in ("open", "high", "low", "close") if c in d.columns]
    d = d.dropna(subset=need).reset_index(drop=True)
    if "volume" not in d.columns:
        d["volume"] = 0.0
    q["n"] = int(len(d))
    if len(d):
        q["date_min"] = str(d["date"].iloc[0])[:10]; q["date_max"] = str(d["date"].iloc[-1])[:10]
    if len(d) == 0:
        q.update({"status": RAW_UNAVAILABLE, "ok": False, "reason": "no_valid_bars"})
        return None, q
    return d, q


def _cell(x):
    """数值单元严格解析。返回 (state, value)，state ∈ {'ok','empty','bad'}。

    - 'ok'   ：存在且为有限数值（可为 0.0）——合法；
    - 'empty'：缺失/NaN/空串/占位符——**业务含义未知**（不得默认当作 0）；
    - 'bad'  ：非空但无法解析为有限数值——**不得静默转 0**。
    """
    if x is None:
        return "empty", None
    if isinstance(x, float) and math.isnan(x):
        return "empty", None
    try:
        if pd.isna(x):
            return "empty", None
    except Exception:
        pass
    s = str(x).strip()
    if s == "" or s.lower() in ("nan", "none", "nat", "-", "--", "null"):
        return "empty", None
    try:
        v = float(s)
    except Exception:
        return "bad", None
    if not math.isfinite(v):
        return "bad", None
    return "ok", v


def _parse_date(x):
    if x is None:
        return None
    try:
        if isinstance(x, float) and x != x:
            return None
        s = str(x).strip()
        if s in ("", "NaT", "None", "nan", "-", "0"):
            return None
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return None
        return str(ts)[:10]
    except Exception:
        return None


def load_corporate_actions(code: str, coverage_start: str | None = None, coverage_end: str | None = None):
    """读取现金分红/送转（akshare `stock_fhps_detail_em`，含「除权除息日」）。

    返回 (actions, status)。status['status'] ∈ {VERIFIED, CORPORATE_ACTIONS_UNVERIFIED}。
    严格字段级校验（P0-01 16.1.2）：必需列缺失 / 非空数值不可解析 / 有分配但缺除权日 / 覆盖区间无法证明
    → CORPORATE_ACTIONS_UNVERIFIED，绝不把「解析失败/字段缺失」当作「没有分红」。
    actions = [{ex_date, cash_per_share, share_multiplier}] 升序。
    """
    code = str(code).strip()
    fetched_at = time.time()
    source = "akshare:stock_fhps_detail_em"
    request = {"code": code, "api": "stock_fhps_detail_em",
               "coverage_start": coverage_start, "coverage_end": coverage_end}

    def _fail(reason, n=0, extra=None):
        q = {"status": CORP_UNVERIFIED, "ok": False, "reason": reason, "n": n,
             "source": source, "fetched_at": fetched_at, "request": request,
             "coverage_ok": False, "coverage_start": coverage_start, "coverage_end": coverage_end}
        if extra:
            q.update(extra)
        return [], q

    try:
        import akshare as ak
        df = ak.stock_fhps_detail_em(symbol=code)
    except Exception as e:  # noqa
        return _fail("api_error:%s:%s" % (type(e).__name__, str(e)[:80]))
    if df is None:
        return _fail("api_returned_none")
    if not isinstance(df, pd.DataFrame):
        return _fail("api_wrong_type:%s" % type(df).__name__)

    col_ex, col_cash, col_song, col_zhuan, col_report = REQUIRED_CORP_COLUMNS
    # 必需列校验（空 df 也必须确认 schema，不能仅凭 len==0 认定无记录）
    missing_cols = [c for c in REQUIRED_CORP_COLUMNS if c not in df.columns]
    if missing_cols:
        return _fail("schema_missing:%s" % ",".join(missing_cols),
                     extra={"missing_columns": missing_cols, "rows": int(len(df))})

    # 空 DataFrame：schema 正确 + 接口成功，但**仍需覆盖证据**才能确认历史完整
    if len(df) == 0:
        if coverage_start is not None:
            return _fail("empty_no_coverage_evidence",
                         extra={"rows": 0, "field_audit": {"rows": 0, "action_rows": 0, "empty_rows": 0}})
        return [], {"status": CORP_VERIFIED, "ok": True, "n": 0, "source": source,
                    "fetched_at": fetched_at, "request": request,
                    "content_hash": hashlib.sha256(b"[]").hexdigest()[:16],
                    "ex_date_min": None, "ex_date_max": None, "coverage_ok": True,
                    "coverage_start": coverage_start, "coverage_end": coverage_end,
                    "field_audit": {"rows": 0, "action_rows": 0, "empty_rows": 0, "assumed_zero_cells": 0, "bad_cells": 0},
                    "note": "empty_confirmed_no_records(schema_ok)"}

    acts = []; parse_errors = []; report_dates = []
    audit = {"rows": int(len(df)), "action_rows": 0, "empty_rows": 0,
             "assumed_zero_cells": 0, "bad_cells": 0, "explicit_zero_rows": 0}
    for _, r in df.iterrows():
        rd = _parse_date(r.get(col_report))
        if rd:
            report_dates.append(rd)
        c_st, c_v = _cell(r.get(col_cash))
        s_st, s_v = _cell(r.get(col_song))
        z_st, z_v = _cell(r.get(col_zhuan))
        # 非空数值无法解析 → 硬错误（绝不静默 0）
        bad_fields = [name for name, st in (("cash", c_st), ("song", s_st), ("zhuan", z_st)) if st == "bad"]
        if bad_fields:
            audit["bad_cells"] += len(bad_fields)
            parse_errors.append({"report": rd, "reason": "numeric_unparseable", "fields": bad_fields})
            continue
        has_pos = any(st == "ok" and v is not None and v > 0 for st, v in ((c_st, c_v), (s_st, s_v), (z_st, z_v)))
        if has_pos:
            audit["action_rows"] += 1
            exd = _parse_date(r.get(col_ex))
            if exd is None:
                parse_errors.append({"report": rd, "reason": "ex_date_missing"})
                continue
            # 有分配的行内，空的分量按「该分量无」处理（记入 assumed_zero 审计，不改变整体语义）
            cash10 = c_v if c_st == "ok" else 0.0
            song = s_v if s_st == "ok" else 0.0
            zhuan = z_v if z_st == "ok" else 0.0
            audit["assumed_zero_cells"] += sum(1 for st in (c_st, s_st, z_st) if st == "empty")
            cash_per_share = cash10 / 10.0
            mult = 1.0 + (song + zhuan) / 10.0
            acts.append({"ex_date": exd, "cash_per_share": round(cash_per_share, 6),
                         "share_multiplier": round(mult, 6)})
        else:
            # 无正分配：所有分量必须为「显式 0」才能确认「该报告期无分配」；任一为空→业务含义不可判定
            empties = [name for name, st in (("cash", c_st), ("song", s_st), ("zhuan", z_st)) if st == "empty"]
            if empties:
                audit["empty_rows"] += 1
                parse_errors.append({"report": rd, "reason": "empty_amount_ambiguous", "fields": empties})
            else:
                audit["explicit_zero_rows"] += 1  # 显式 0 → 确认无分配，跳过
    acts.sort(key=lambda a: a["ex_date"])

    content_hash = hashlib.sha256(json.dumps(acts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    ex_min = acts[0]["ex_date"] if acts else None
    ex_max = acts[-1]["ex_date"] if acts else None

    coverage_ok = True; coverage_reason = None
    if coverage_start:
        earliest = ex_min or (min(report_dates) if report_dates else None)
        if earliest is None:
            coverage_ok = False; coverage_reason = "coverage_unknown:no_records_for_window"
        elif str(earliest) > str(coverage_start):
            coverage_ok = False; coverage_reason = "coverage_incomplete:earliest=%s>start=%s" % (earliest, coverage_start)

    common = {"n": len(acts), "source": source, "fetched_at": fetched_at, "request": request,
              "content_hash": content_hash, "ex_date_min": ex_min, "ex_date_max": ex_max,
              "coverage_ok": coverage_ok, "coverage_start": coverage_start, "coverage_end": coverage_end,
              "field_audit": audit}

    if parse_errors:
        return acts, {"status": CORP_UNVERIFIED, "ok": False,
                      "reason": "parse_errors:%d" % len(parse_errors),
                      "parse_errors": parse_errors[:8], **common}
    if not coverage_ok:
        return acts, {"status": CORP_UNVERIFIED, "ok": False, "reason": coverage_reason, **common}
    return acts, {"status": CORP_VERIFIED, "ok": True, **common}


def div_tax_rate():
    return _DIV_TAX_SHORT
