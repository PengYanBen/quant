"""Increment 16.1 — 原始未复权成交数据 + 公司行为（RESEARCH / HISTORICAL_REPLAY）。

用途：**预测与连续收益评价继续使用 qfq 前复权**（见 core.py），但**真实成交模拟使用未复权原始 OHLC**。

Increment 16.1.1（本轮修正）
  P0-01 严格身份验证：不再把「adjust 元数据缺失/空字符串」当作未复权。必须同时校验
        (1) 请求参数 adjust==""（显式请求未复权）；(2) 实际数据源(data source)是已证可提供
        未复权的源；(3) 返回元数据 adjust 明确为 none/''。三者不满足即判 UNVERIFIED_RAW / RAW_UNAVAILABLE，
        并且**只有 VERIFIED_RAW 的行情才允许进入真实成交模拟**。
        - VERIFIED_RAW     ：可证明为原始未复权行情（sina 天然未复权；东财 fqt=0）。
        - UNVERIFIED_RAW   ：拿到了数据但无法证明为未复权（源未知/元数据缺失/请求非未复权）。
        - RAW_UNAVAILABLE  ：拿不到数据，或拿到的明确是复权(qfq/hfq/tencent)数据。
        不允许通过人为填充 adjust="none" 绕过：验证以「数据源 source」为主键，见 KNOWN_RAW_SOURCES。
  P0-02 公司行为 Fail-Closed：load_corporate_actions 区分「成功但无记录」(VERIFIED, n=0) 与「接口/解析失败」
        (CORPORATE_ACTIONS_UNVERIFIED)。后者不得被解释为「没有分红」，并会阻断该股的成交模拟。
        记录数据源 / 获取时间 / 覆盖区间 / 记录数 / 内容哈希 / 除权日缺失等依据。
"""
from __future__ import annotations

import hashlib
import json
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

# 已证可提供「未复权」行情的数据源（key=小写 source，value=验证依据）
KNOWN_RAW_SOURCES = {
    "sina": "sina_getkline_unadjusted_by_design",   # 新浪 getKLineData(scale=240) 返回真实成交价，未复权
    "eastmoney": "eastmoney_fqt0_unadjusted",        # 东财 push2his 以 fqt=0 请求时返回未复权
}
# 明确「是复权」的源（tencent 兜底只提供 qfq）——用于给出清晰 RAW_UNAVAILABLE 理由
_KNOWN_ADJUSTED_SOURCES = {"tencent": "tencent_qfq_only"}


def _classify_raw(request_adjust, source, returned_adjust, has_data):
    """返回 (status, reason, verification_basis, is_verified)。

    以「数据源」为主键判定是否能证明未复权，避免通过填充 adjust='none' 绕过。
    """
    if not has_data:
        return RAW_UNAVAILABLE, "no_data_or_fetch_failed", None, False
    req = "" if request_adjust is None else str(request_adjust).strip().lower()
    if req != "":
        # 只有「显式请求未复权」才可能被验证为 raw；请求 qfq/hfq 一律不可当 raw
        return UNVERIFIED_RAW, "request_adjust_not_unadjusted(%r)" % request_adjust, None, False
    src = "" if source is None else str(source).strip().lower()
    if returned_adjust is None:
        # adjust 元数据完全缺失 → 无法证明，绝不默认按未复权
        return UNVERIFIED_RAW, "adjust_metadata_missing", None, False
    ret = str(returned_adjust).strip().lower()
    if src in _KNOWN_ADJUSTED_SOURCES:
        return RAW_UNAVAILABLE, "not_unadjusted(source=%s;%s)" % (src, _KNOWN_ADJUSTED_SOURCES[src]), None, False
    if src not in KNOWN_RAW_SOURCES:
        return UNVERIFIED_RAW, "source_unverified(%s)" % (src or "missing"), None, False
    if ret in ("none", ""):
        basis = KNOWN_RAW_SOURCES[src]
        return VERIFIED_RAW, "ok", basis, True
    # 已知 raw 源，但返回的 adjust 明确是 qfq/hfq 等 → 视为不可用（不是未复权）
    return RAW_UNAVAILABLE, "not_unadjusted(adjust=%s)" % ret, None, False


def load_raw(code: str, days: int = 1500):
    """读取**未复权**日线并严格验证身份。返回 (df|None, quality dict)。

    仅当 quality['status'] == VERIFIED_RAW 时返回非空 df；否则 df=None。
    quality 记录：status / ok / reason / source / requested_adjust / returned_adjust /
    request_params / is_fallback / data_asof / rows / n / date_min / date_max / verification_basis。
    """
    code = str(code).strip()
    request_params = {"code": code, "period": "daily", "adjust": "", "days": int(days),
                      "api": "services.get_kline"}
    base = {
        "source": None, "requested_adjust": "", "returned_adjust": None,
        "request_params": request_params, "is_fallback": None, "data_asof": None,
        "verification_basis": None, "rows": 0, "n": 0,
        "date_min": None, "date_max": None,
    }
    try:
        df = services.get_kline(code, days=days, period="daily", adjust="")
    except Exception as e:  # noqa
        base.update({"status": RAW_UNAVAILABLE, "ok": False,
                     "reason": "fetch_error:%s" % type(e).__name__})
        return None, base
    if df is None or len(df) == 0:
        base.update({"status": RAW_UNAVAILABLE, "ok": False, "reason": "empty"})
        return None, base

    m = dict(getattr(df, "attrs", {}) or {})
    source = m.get("source")
    returned_adjust = m.get("adjust")
    is_fallback = bool(m.get("is_fallback", False))
    data_asof = m.get("data_asof")

    status, reason, basis, is_verified = _classify_raw("", source, returned_adjust, True)
    q = {**base, "source": source, "returned_adjust": returned_adjust,
         "is_fallback": is_fallback, "data_asof": data_asof, "rows": int(len(df)),
         "status": status, "ok": bool(is_verified), "verification_basis": basis,
         "reason": reason}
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
        q["date_min"] = str(d["date"].iloc[0])[:10]
        q["date_max"] = str(d["date"].iloc[-1])[:10]
    if len(d) == 0:
        q.update({"status": RAW_UNAVAILABLE, "ok": False, "reason": "no_valid_bars"})
        return None, q
    return d, q


def _num(x):
    try:
        v = float(x)
        return v if v == v else 0.0
    except Exception:
        return 0.0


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
      - VERIFIED：接口成功，且（可为空列表 = 已确认无记录）解析成功、覆盖区间可选校验通过。
      - CORPORATE_ACTIONS_UNVERIFIED：接口异常 / schema 缺失 / 除权日缺失 / 覆盖区间不完整。
    绝不把接口失败当作「没有分红」。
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

    col_ex = "除权除息日"
    col_cash = "现金分红-现金分红比例"
    col_song = "送转股份-送股比例"
    col_zhuan = "送转股份-转股比例"
    col_report = "报告期"

    # 成功返回空 → 明确「已确认无记录」（区别于接口失败）
    if len(df) == 0:
        return [], {"status": CORP_VERIFIED, "ok": True, "n": 0, "source": source,
                    "fetched_at": fetched_at, "request": request,
                    "content_hash": hashlib.sha256(b"[]").hexdigest()[:16],
                    "ex_date_min": None, "ex_date_max": None, "coverage_ok": True,
                    "coverage_start": coverage_start, "coverage_end": coverage_end,
                    "note": "empty_confirmed_no_records"}

    if col_ex not in df.columns:
        return _fail("schema_missing:%s" % col_ex)

    acts = []
    parse_errors = []
    report_dates = []
    for _, r in df.iterrows():
        rd = _parse_date(r.get(col_report)) if col_report in df.columns else None
        if rd:
            report_dates.append(rd)
        cash10 = _num(r.get(col_cash))
        song = _num(r.get(col_song))
        zhuan = _num(r.get(col_zhuan))
        has_action = (cash10 > 0) or (song > 0) or (zhuan > 0)
        if not has_action:
            continue
        exd = _parse_date(r.get(col_ex))
        if exd is None:
            # 有分红/送转但缺除权日 → 无法落到持有期，判为不可验证
            parse_errors.append({"report": rd, "reason": "ex_date_missing"})
            continue
        cash_per_share = cash10 / 10.0
        mult = 1.0 + (song + zhuan) / 10.0
        acts.append({"ex_date": exd, "cash_per_share": round(cash_per_share, 6),
                     "share_multiplier": round(mult, 6)})
    acts.sort(key=lambda a: a["ex_date"])

    content_hash = hashlib.sha256(
        json.dumps(acts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    ex_min = acts[0]["ex_date"] if acts else None
    ex_max = acts[-1]["ex_date"] if acts else None

    # 覆盖区间校验：fhpst 返回全历史，最早记录应早于研究区间起点；否则认为历史被截断 → 覆盖不完整
    coverage_ok = True
    coverage_reason = None
    if coverage_start:
        earliest = ex_min or (min(report_dates) if report_dates else None)
        if earliest is None:
            coverage_ok = False
            coverage_reason = "coverage_unknown:no_records_for_window"
        elif str(earliest) > str(coverage_start):
            coverage_ok = False
            coverage_reason = "coverage_incomplete:earliest=%s>start=%s" % (earliest, coverage_start)

    common = {"n": len(acts), "source": source, "fetched_at": fetched_at, "request": request,
              "content_hash": content_hash, "ex_date_min": ex_min, "ex_date_max": ex_max,
              "coverage_ok": coverage_ok, "coverage_start": coverage_start,
              "coverage_end": coverage_end}

    if parse_errors:
        return acts, {"status": CORP_UNVERIFIED, "ok": False,
                      "reason": "parse_errors:%d" % len(parse_errors),
                      "parse_errors": parse_errors[:8], **common}
    if not coverage_ok:
        return acts, {"status": CORP_UNVERIFIED, "ok": False, "reason": coverage_reason, **common}

    return acts, {"status": CORP_VERIFIED, "ok": True, **common}


def div_tax_rate():
    return _DIV_TAX_SHORT
