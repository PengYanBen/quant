"""Baostock 数据真实性与门禁校验（RESEARCH）。

核心原则：一切结论基于**实际数据计算**，不预先假定口径；无法确认时标 UNVERIFIED，绝不臆测。
判定状态严格区分：
  - 复权关系：VERIFIED / UNVERIFIED
  - 公司行为：VERIFIED / UNVERIFIED
  - 原始价格门禁：VERIFIED_RAW / UNVERIFIED_RAW / RAW_UNAVAILABLE
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERIFIED = "VERIFIED"
UNVERIFIED = "UNVERIFIED"
VERIFIED_RAW = "VERIFIED_RAW"
UNVERIFIED_RAW = "UNVERIFIED_RAW"
RAW_UNAVAILABLE = "RAW_UNAVAILABLE"


def _rel_err(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    denom = np.maximum(np.abs(a), 1e-9)
    return np.abs(a - b) / denom


def governing_factor(af_df: pd.DataFrame, d) -> dict | None:
    """返回对日期 d 生效的复权因子行（dividOperateDate <= d 的最新一行）。"""
    if af_df is None or len(af_df) == 0:
        return None
    d = pd.Timestamp(d)
    sub = af_df[af_df["dividOperateDate"] <= d]
    if len(sub) == 0:
        return None
    r = sub.iloc[-1]
    return {"dividOperateDate": r["dividOperateDate"], "foreAdjustFactor": float(r["foreAdjustFactor"]),
            "backAdjustFactor": float(r["backAdjustFactor"])}


def verify_adjust_relation(df_raw: pd.DataFrame, df_qfq: pd.DataFrame, df_hfq: pd.DataFrame,
                           af_df: pd.DataFrame, tol: float = 5e-3, min_points: int = 8) -> dict:
    """实测验证：hfq = raw × backAdjustFactor，qfq = raw × foreAdjustFactor（按治理因子行）。

    返回 {status, formula, n_checked, max_rel_err_hfq, max_rel_err_qfq, ratio_consistency, samples, reason}。
    不臆测公式——用 r/q/h 三份数据的收盘价逐日交叉核验。
    """
    out = {"status": UNVERIFIED, "formula": None, "n_checked": 0,
           "max_rel_err_hfq": None, "max_rel_err_qfq": None, "samples": [], "reason": None}
    if df_raw is None or df_qfq is None or df_hfq is None or len(df_raw) == 0 or len(df_qfq) == 0 or len(df_hfq) == 0:
        out["reason"] = "raw/qfq/hfq 数据缺失，无法核验"
        return out
    m = (df_raw[["date", "close"]].rename(columns={"close": "raw"})
         .merge(df_qfq[["date", "close"]].rename(columns={"close": "qfq"}), on="date", how="inner")
         .merge(df_hfq[["date", "close"]].rename(columns={"close": "hfq"}), on="date", how="inner"))
    if len(m) == 0:
        out["reason"] = "三口径无对齐日期"
        return out
    recs = []
    for _, row in m.iterrows():
        g = governing_factor(af_df, row["date"])
        if g is None:
            continue
        exp_hfq = row["raw"] * g["backAdjustFactor"]
        exp_qfq = row["raw"] * g["foreAdjustFactor"]
        recs.append({
            "date": str(pd.Timestamp(row["date"]).date()),
            "raw": float(row["raw"]), "qfq": float(row["qfq"]), "hfq": float(row["hfq"]),
            "backAdjustFactor": g["backAdjustFactor"], "foreAdjustFactor": g["foreAdjustFactor"],
            "exp_hfq": float(exp_hfq), "exp_qfq": float(exp_qfq),
            "err_hfq": float(_rel_err(row["hfq"], exp_hfq)),
            "err_qfq": float(_rel_err(row["qfq"], exp_qfq)),
        })
    if len(recs) < min_points:
        out["reason"] = "有效核验点不足(%d<%d)，可能缺乏覆盖全区间的复权因子" % (len(recs), min_points)
        out["n_checked"] = len(recs)
        return out
    err_h = max(r["err_hfq"] for r in recs)
    err_q = max(r["err_qfq"] for r in recs)
    out.update({"n_checked": len(recs), "max_rel_err_hfq": round(err_h, 8),
                "max_rel_err_qfq": round(err_q, 8)})
    # 抽样（首/中/尾各一）
    idx = sorted({0, len(recs) // 2, len(recs) - 1})
    out["samples"] = [{k: recs[i][k] for k in ("date", "raw", "qfq", "hfq", "exp_qfq", "exp_hfq",
                                                "err_qfq", "err_hfq")} for i in idx]
    if err_h <= tol and err_q <= tol:
        out["status"] = VERIFIED
        out["formula"] = ("hfq = raw × backAdjustFactor；qfq = raw × foreAdjustFactor；"
                          "治理因子行 = dividOperateDate ≤ 交易日 的最新一行（实测残差≤%.1e）" % tol)
    else:
        out["status"] = UNVERIFIED
        out["reason"] = "复权关系残差超阈值(hfq=%.3e, qfq=%.3e > %.1e)；口径未确认" % (err_h, err_q, tol)
    return out


def verify_corp_actions(af_df, div_df, window=None, tol_days=5) -> dict:
    """公司行为验证（严格一对一；Increment 19.2 P0 修复）。

    - 每个 adjust_factor 事件最多匹配一个 dividend 事件；每个 dividend 事件最多匹配一个。
    - 精确日期优先；精确候选 >1 -> ambiguous（不随意选择第一条）。
    - ±tol_days 容差仅在候选**唯一**且未被占用时采纳；>1 候选 -> ambiguous；不因「日期接近」直接认定同一事件。
    - 已用 dividend 事件不再复用（杜绝多个 adjust_factor 复用同一 dividend 而误判 VERIFIED）。
    - VERIFIED 仅当：所有 af 均独立唯一匹配、所有 div 均被解释、无重复日期、无 ambiguous、且至少一个匹配。
    - 无法唯一匹配 -> UNVERIFIED 并保留详细原因。
    - 字段兼容：保留 matched_exact/matched_within_tol/matched_ex_dates/only_in_af/only_in_div/duplicate_af_dates；
      新增 matched(明细)/ambiguous/duplicate_div_dates（只增不删）。
    """
    res = {"status": UNVERIFIED, "n_af_events": 0, "n_af_total": 0, "n_div_events": 0,
           "matched_exact": [], "matched_within_tol": [], "matched_ex_dates": [], "matched": [],
           "only_in_af": [], "only_in_div": [], "ambiguous": [],
           "duplicate_af_dates": [], "duplicate_div_dates": [],
           "report_year_vs_exdate": [], "window": None, "tol_days": tol_days, "reason": None}
    if af_df is None or len(af_df) == 0:
        res["reason"] = "无复权因子记录"
        return res
    af = af_df.copy()
    af["dividOperateDate"] = pd.to_datetime(af["dividOperateDate"], errors="coerce")
    res["n_af_total"] = int(af["dividOperateDate"].notna().sum())
    if window is not None:
        s = pd.Timestamp(window[0]); e = pd.Timestamp(window[1])
        af = af[(af["dividOperateDate"] >= s) & (af["dividOperateDate"] <= e)]
        res["window"] = [str(s.date()), str(e.date())]
    af_dates = sorted(pd.Timestamp(x) for x in af["dividOperateDate"].dropna().tolist())
    res["n_af_events"] = len(af_dates)
    from collections import Counter
    res["duplicate_af_dates"] = sorted([d for d, c in Counter(str(x.date()) for x in af_dates).items() if c > 1])
    div_dates = []
    if div_df is not None and len(div_df) and "dividOperateDate" in div_df.columns:
        for x in div_df["dividOperateDate"].tolist():
            s2 = str(x).strip()
            if not s2 or s2.lower() in ("nan", "nat", "none", ""):
                continue
            try:
                dd = pd.Timestamp(s2)
            except Exception:
                continue
            if window is not None and not (pd.Timestamp(window[0]) <= dd <= pd.Timestamp(window[1])):
                continue
            div_dates.append(dd)
    div_dates.sort()
    res["n_div_events"] = len(div_dates)
    res["duplicate_div_dates"] = sorted([d for d, c in Counter(str(x.date()) for x in div_dates).items() if c > 1])
    used_div = set()
    assigned_af = set()
    matched = []
    # Phase 1：精确日期（唯一候选才匹配；>1 候选 -> ambiguous）
    for ai, a in enumerate(af_dates):
        exact = [di for di, d in enumerate(div_dates) if d == a and di not in used_div]
        if len(exact) == 1:
            di = exact[0]; used_div.add(di); assigned_af.add(ai)
            matched.append({"af_date": str(a.date()), "div_date": str(div_dates[di].date()),
                            "date_diff_days": 0, "method": "exact"})
        elif len(exact) > 1:
            res["ambiguous"].append({"af_date": str(a.date()),
                                     "candidates": [str(div_dates[di].date()) for di in exact],
                                     "reason": "multiple_exact_candidates"})
    # Phase 2：容差（唯一候选才匹配；>1 -> ambiguous；不因接近直接认定）
    if tol_days and int(tol_days) > 0:
        for ai, a in enumerate(af_dates):
            if ai in assigned_af:
                continue
            near = [di for di, d in enumerate(div_dates)
                    if di not in used_div and d != a and abs((d - a).days) <= int(tol_days)]
            if len(near) == 1:
                di = near[0]; used_div.add(di); assigned_af.add(ai)
                matched.append({"af_date": str(a.date()), "div_date": str(div_dates[di].date()),
                                "date_diff_days": int((div_dates[di] - a).days), "method": "tolerance"})
            elif len(near) > 1:
                res["ambiguous"].append({"af_date": str(a.date()),
                                         "candidates": [str(div_dates[di].date()) for di in near],
                                         "reason": "multiple_tolerance_candidates"})
    amb_af = {amb["af_date"] for amb in res["ambiguous"]}
    res["matched"] = matched
    res["matched_exact"] = sorted(m["af_date"] for m in matched if m["method"] == "exact")
    res["matched_within_tol"] = sorted([{"af": m["af_date"], "div": m["div_date"], "days": m["date_diff_days"]}
                                        for m in matched if m["method"] == "tolerance"], key=lambda z: z["af"])
    res["matched_ex_dates"] = sorted(m["af_date"] for m in matched)
    res["only_in_af"] = sorted(str(a.date()) for ai, a in enumerate(af_dates)
                               if ai not in assigned_af and str(a.date()) not in amb_af)
    res["only_in_div"] = sorted(str(div_dates[di].date()) for di in range(len(div_dates)) if di not in used_div)
    if div_df is not None and "_report_year" in getattr(div_df, "columns", []):
        for _, row in div_df.iterrows():
            op = str(row.get("dividOperateDate") or "").strip()
            if op and op.lower() not in ("nan", "nat", "none", ""):
                try:
                    res["report_year_vs_exdate"].append({"report_year": str(row.get("_report_year")),
                        "dividOperateDate": str(pd.Timestamp(op).date())})
                except Exception:
                    pass
    reasons = []
    if res["duplicate_af_dates"]:
        reasons.append("重复adjust_factor日期:%s" % ",".join(res["duplicate_af_dates"]))
    if res["duplicate_div_dates"]:
        reasons.append("重复dividend日期:%s" % ",".join(res["duplicate_div_dates"]))
    if res["ambiguous"]:
        reasons.append("匹配歧义%d处" % len(res["ambiguous"]))
    if res["only_in_af"]:
        reasons.append("未匹配adjust_factor事件%s" % ",".join(res["only_in_af"][:8]))
    if res["only_in_div"]:
        reasons.append("未解释dividend事件%s" % ",".join(res["only_in_div"][:8]))
    if not af_dates:
        reasons.append("窗口内无adjust_factor事件")
    if not matched:
        reasons.append("无任何匹配")
    if not reasons:
        res["status"] = VERIFIED
        res["note"] = ("窗口内 adjust_factor 与 dividend 严格一对一匹配（精确%d + 容差%d）"
                       % (len(res["matched_exact"]), len(res["matched_within_tol"])))
    else:
        res["status"] = UNVERIFIED
        res["reason"] = "公司行为未通过：" + "；".join(reasons)
    return res


def verify_raw_baostock(df_raw: pd.DataFrame, code: str, cal_df: pd.DataFrame,
                        start: str, end: str, coverage_min: float = 0.98,
                        corp_ok: bool | None = None, provenance: dict | None = None) -> dict:
    """VERIFIED_RAW 门禁（Baostock 不复权数据仅为候选，须通过全套检查）。

    检查：列齐/有限值/正价/成交量非负/OHLC 关系/重复日期/代码合法/日期区间/交易日历覆盖/来源可追溯/公司行为。
    任一失败 -> UNVERIFIED_RAW；空数据 -> RAW_UNAVAILABLE。**不因 adjustflag=3 直接置 VERIFIED_RAW**。
    """
    prov = dict(provenance or {})
    res = {"status": RAW_UNAVAILABLE, "source": prov.get("source", "baostock"), "adjust": "none",
           "code": str(code), "checks": {}, "issues": [], "reason": None, "provenance": prov,
           "rows": 0, "date_min": None, "date_max": None, "coverage_ratio": None}
    checks = res["checks"]
    if df_raw is None or len(df_raw) == 0:
        res["reason"] = "空数据（不作为有效历史）"
        return res
    df = df_raw.copy()
    res["rows"] = int(len(df))
    # 必要列
    need = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in df.columns]
    checks["columns_ok"] = len(missing) == 0
    if missing:
        res["issues"].append("缺列:%s" % ",".join(missing))
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        res["date_min"] = str(df["date"].min().date()) if df["date"].notna().any() else None
        res["date_max"] = str(df["date"].max().date()) if df["date"].notna().any() else None
    # 交易行（tradestatus==1）；无 tradestatus 列则全视为交易行
    if "tradestatus" in df.columns:
        traded = df[pd.to_numeric(df["tradestatus"], errors="coerce").fillna(1) == 1].copy()
    else:
        traded = df.copy()
    # 代码合法
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    checks["code_valid"] = len(digits) == 6
    # 日期区间
    try:
        checks["date_in_range"] = bool(res["date_min"] and res["date_max"]
                                       and res["date_min"] >= str(pd.Timestamp(start).date())
                                       and res["date_max"] <= str(pd.Timestamp(end).date()))
    except Exception:
        checks["date_in_range"] = False
    # 有限/正价/OHLC（在交易行上校验）
    for c in ["open", "high", "low", "close", "volume"]:
        if c in traded.columns:
            traded[c] = pd.to_numeric(traded[c], errors="coerce")
    ohlc = [c for c in ["open", "high", "low", "close"] if c in traded.columns]
    finite_ok = True; pos_ok = True; ohlc_ok = True; vol_ok = True
    if ohlc:
        val = traded[ohlc]
        finite_ok = not val.isna().any().any() and np.isfinite(val.to_numpy(dtype=float, na_value=np.nan)[~np.isnan(val.to_numpy(dtype=float, na_value=np.nan))]).all() if val.notna().any().any() else False
        pos_ok = bool((val > 0).all().all())
        hi = traded["high"]; lo = traded["low"]
        high_ok = hi + 1e-9 >= val.max(axis=1)
        low_ok = lo - 1e-9 <= val.min(axis=1)
        ohlc_ok = bool((high_ok & low_ok).all())
    if "volume" in traded.columns:
        vol_ok = bool((traded["volume"].fillna(0) >= 0).all())
    checks["finite_ok"] = bool(finite_ok)
    checks["positive_ok"] = bool(pos_ok)
    checks["ohlc_ok"] = bool(ohlc_ok)
    checks["volume_ok"] = bool(vol_ok)
    if not finite_ok: res["issues"].append("OHLC 含非有限值")
    if not pos_ok: res["issues"].append("存在非正价格")
    if not ohlc_ok: res["issues"].append("OHLC 关系错误(high<max(o,c,l) 或 low>min(o,c,h))")
    if not vol_ok: res["issues"].append("存在负成交量")
    # 重复日期
    if "date" in df.columns:
        dup = int(df["date"].duplicated().sum())
        checks["dup_free"] = dup == 0
        if dup: res["issues"].append("重复日期 %d 行" % dup)
    # 交易日历覆盖（在 [date_min, date_max] 内的交易日）
    cov = None
    if cal_df is not None and len(cal_df) and "is_trading_day" in cal_df.columns and res["date_min"]:
        cal = cal_df.copy()
        cal["calendar_date"] = pd.to_datetime(cal["calendar_date"], errors="coerce")
        cal = cal[(cal["calendar_date"] >= pd.Timestamp(res["date_min"])) &
                  (cal["calendar_date"] <= pd.Timestamp(end)) &
                  (pd.to_numeric(cal["is_trading_day"], errors="coerce") == 1)]
        tdays = set(str(x.date()) for x in cal["calendar_date"])
        have = set(str(x.date()) for x in df["date"].dropna())
        if len(tdays):
            cov = len(tdays & have) / len(tdays)
    res["coverage_ratio"] = round(cov, 5) if cov is not None else None
    checks["coverage_ok"] = (cov is None) or (cov >= coverage_min)
    if cov is not None and cov < coverage_min:
        res["issues"].append("交易日历覆盖不足 %.4f < %.2f" % (cov, coverage_min))
    # 来源可追溯
    checks["provenance_ok"] = bool(prov.get("source") and (prov.get("fetched_at") or prov.get("baostock_version")))
    if not checks["provenance_ok"]:
        res["issues"].append("缺少来源/抓取时间/版本(不可追溯)")
    # 公司行为
    if corp_ok is not None:
        checks["corp_ok"] = bool(corp_ok)
        if not corp_ok:
            res["issues"].append("公司行为覆盖未通过门禁")

    all_ok = all([checks.get("columns_ok"), checks.get("code_valid"), checks.get("date_in_range"),
                  checks.get("finite_ok"), checks.get("positive_ok"), checks.get("ohlc_ok"),
                  checks.get("volume_ok"), checks.get("dup_free", True), checks.get("coverage_ok", True),
                  checks.get("provenance_ok")])
    if corp_ok is not None:
        all_ok = all_ok and checks.get("corp_ok")
    if all_ok:
        res["status"] = VERIFIED_RAW
    else:
        res["status"] = UNVERIFIED_RAW
        res["reason"] = "；".join(res["issues"]) or "未通过 VERIFIED_RAW 门禁"
    return res


def verify_all(code: str, start: str, end: str, *, session=None, coverage_min: float = 0.98) -> dict:
    """端到端核验单只股票（真实 baostock 数据）：raw/qfq/hfq 关系 + 公司行为 + VERIFIED_RAW。

    返回合并报告 dict；每项含 status 与证据。任一硬项未通过即整体不可用于正式研究。
    """
    from . import baostock_source as B
    rep = {"code": str(code), "start": start, "end": end, "provenance_source": "baostock",
           "baostock_version": B.baostock_version(), "adjust_relation": None,
           "corporate_actions": None, "verified_raw": None, "usable_for_formal_research": False,
           "blocking_reasons": []}
    use_session = session is not None
    ctx = session if use_session else B.BaostockSession()
    if use_session:
        _inner(ctx, rep, code, start, end, coverage_min)
    else:
        with ctx as sess:
            _inner(sess, rep, code, start, end, coverage_min)
    return rep


def _inner(sess, rep, code, start, end, coverage_min):
    from . import baostock_source as B
    import time
    raw = B.fetch_kline(code, start, end, "raw", session=sess)
    qfq = B.fetch_kline(code, start, end, "qfq", session=sess)
    hfq = B.fetch_kline(code, start, end, "hfq", session=sess)
    af = B.fetch_adjust_factor(code, "2000-01-01", end, session=sess)
    div = B.fetch_dividends_range(code, int(start[:4]) - 1, int(end[:4]), session=sess)
    cal = B.fetch_trade_dates(start, end, session=sess)

    rep["adjust_relation"] = verify_adjust_relation(raw, qfq, hfq, af)
    rep["corporate_actions"] = verify_corp_actions(af, div, window=(start, end))
    prov = {"source": "baostock", "adjustflag": "3", "code": code,
            "fetched_at": time.time(), "baostock_version": B.baostock_version(),
            "data_asof": raw.attrs.get("data_asof") if hasattr(raw, "attrs") else None,
            "adjust_factor_rows": int(len(af)), "dividend_rows": int(len(div))}
    rep["verified_raw"] = verify_raw_baostock(raw, code, cal, start, end, coverage_min=coverage_min,
                                              corp_ok=(rep["corporate_actions"].get("status") == VERIFIED),
                                              provenance=prov)
    rep["data"] = {
        "raw_rows": int(len(raw)), "qfq_rows": int(len(qfq)), "hfq_rows": int(len(hfq)),
        "adjust_factor_rows": int(len(af)), "dividend_rows": int(len(div)),
        "raw_date_min": raw.attrs.get("data_asof"), "raw_empty": bool(raw.attrs.get("empty", False)),
    }
    ok = (rep["adjust_relation"].get("status") == VERIFIED
          and rep["corporate_actions"].get("status") == VERIFIED
          and rep["verified_raw"].get("status") == VERIFIED_RAW)
    rep["usable_for_formal_research"] = bool(ok)
    if rep["adjust_relation"].get("status") != VERIFIED:
        rep["blocking_reasons"].append("adjust_relation:" + str(rep["adjust_relation"].get("reason")))
    if rep["corporate_actions"].get("status") != VERIFIED:
        rep["blocking_reasons"].append("corporate_actions:" + str(rep["corporate_actions"].get("reason")))
    if rep["verified_raw"].get("status") != VERIFIED_RAW:
        rep["blocking_reasons"].append("verified_raw:" + str(rep["verified_raw"].get("reason")))


# ============================ Increment 19.1：公司行为补充核验入口（Tushare 第二来源，RESEARCH） ============================
PARTIAL = "PARTIAL"   # 补充核验中间态：部分补充/未完全核实；**不得进入 CORP_VERIFIED 门禁**


def _ev_evidence(source, code, ev, match_status, match_method, reason, matched=None, fetched_at=None, data_version=None):
    """单事件可追溯证据结构（字段不适用则留空，绝不填造）。"""
    ev = ev or {}
    d = {"source": source, "stock_code": str(code),
         "event_date": ev.get("event_date"), "event_type": ev.get("event_type"),
         "cash_div": ev.get("cash_div"), "stk_div": ev.get("stk_div"),
         "stk_bo_rate": ev.get("stk_bo_rate"), "stk_co_rate": ev.get("stk_co_rate"),
         "match_status": match_status, "match_method": match_method,
         "source_record": ev.get("source_record"),
         "fetched_at": fetched_at, "data_version": data_version, "verification_reason": reason}
    if matched is not None:
        d["matched_with"] = {"source": matched.get("source"), "event_date": matched.get("event_date"),
                             "event_type": matched.get("event_type")}
    return d


def supplement_corp_with_tushare(code, af_df, baostock_div_df, window, *, use_tushare=True,
                                 ts_div_df=None, ts_fetch=None, tol_days=0, field_tol=0.02):
    """公司行为补充核验入口（RESEARCH）。

    - Baostock 原始验证先执行并**原样保留**（baostock_original）；
    - 仅当 Baostock 未通过且有明确 only_in_af 缺口时，才**按需**请求 Tushare 作为第二来源证据；
    - 合并结果保留双方原始数据（baostock_original / tushare_events），不覆盖/不伪造/不冒充；
    - **不因 Tushare 调用成功而自动提升状态**：只剩 Baostock 无法交叉核对字段时，最高仅 PARTIAL；
    - PARTIAL / UNVERIFIED 一律 can_enter_corp_gate=False；
    - 每个公司行为事件产出可追溯 evidence（source/date/type/cash/stock/match/reason/data_version）。
    """
    from . import tushare_source as T
    rep = {"code": str(code), "window": [str(window[0]), str(window[1])],
           "tags": ["RESEARCH", "HISTORICAL_REPLAY"], "writes_production": False, "oos_eligible": False,
           "baostock_original": None, "tushare_status": None, "tushare_events": None,
           "supplement_match": None, "final_status": UNVERIFIED, "can_enter_corp_gate": False,
           "evidence": [], "blocking_reasons": [], "tushare_used": False,
           "data_version": {"baostock": None, "tushare": None}}

    bres = verify_corp_actions(af_df, baostock_div_df, window=(window[0], window[1]))
    rep["baostock_original"] = bres
    try:
        from . import baostock_source as B
        rep["data_version"]["baostock"] = B.baostock_version()
    except Exception:
        pass

    b_div_events = T.baostock_div_df_to_events(baostock_div_df, window=window)
    _amb = bres.get("ambiguous", []) or []
    gap = sorted(set(bres.get("only_in_af", [])) | {a.get("af_date") for a in _amb if a.get("af_date")})
    if _amb:
        rep["blocking_reasons"].append("Baostock 公司行为存在匹配歧义 %d 处(ambiguous)，不得放行" % len(_amb))
    bstat = "baostock_field_verified" if bres.get("status") == VERIFIED else "baostock_partial_evidence"
    for e in b_div_events:
        rep["evidence"].append(_ev_evidence("baostock", code, e, bstat, "baostock_adjust_factor<->dividend",
                                            "Baostock 内部 adjust_factor 与 dividend 对齐",
                                            data_version=rep["data_version"]["baostock"]))

    if bres.get("status") == VERIFIED:
        rep["final_status"] = VERIFIED
        rep["can_enter_corp_gate"] = True
        return rep

    if not gap:
        rep["final_status"] = PARTIAL if bres.get("matched_ex_dates") else UNVERIFIED
        rep["blocking_reasons"].append("Baostock 公司行为未通过但无明确 only_in_af 缺口；不自动放行")
        return rep

    if not use_tushare:
        rep["final_status"] = PARTIAL
        rep["blocking_reasons"].append("Tushare 未启用；gap=%d 未补充 -> PARTIAL" % len(gap))
        for d in gap:
            rep["evidence"].append(_ev_evidence("baostock", code, {"event_date": d, "event_type": "unknown"},
                                                "unmatched", None, "Tushare 未启用，gap 未验证"))
        return rep

    rep["tushare_used"] = True
    try:
        if ts_div_df is None:
            ts_div_df = ts_fetch(code) if ts_fetch is not None else T.fetch_dividend(code)
        rep["data_version"]["tushare"] = T.tushare_version()
        rep["tushare_status"] = "OK"
    except T.TushareRateLimit as e:
        rep["tushare_status"] = "RATE_LIMITED"
        rep["blocking_reasons"].append("tushare_rate_limited: %s" % str(e)[:120])
        rep["final_status"] = PARTIAL if bres.get("matched_ex_dates") else UNVERIFIED
        for d in gap:
            rep["evidence"].append(_ev_evidence("baostock", code, {"event_date": d, "event_type": "unknown"},
                                                "unmatched", None, "Tushare 限流，未取到补充证据(BLOCKED)"))
        return rep
    except T.TushareAuthError as e:
        rep["tushare_status"] = "AUTH_ERROR"
        rep["blocking_reasons"].append("tushare_auth: %s" % str(e)[:100])
        rep["final_status"] = UNVERIFIED
        return rep
    except Exception as e:  # noqa: BLE001
        rep["tushare_status"] = "ERROR:%s" % type(e).__name__
        rep["blocking_reasons"].append("tushare_error: %s" % str(e)[:120])
        rep["final_status"] = UNVERIFIED
        return rep

    ts_events = T.normalize_tushare_dividend_events(ts_div_df, window=window)
    rep["tushare_events"] = ts_events
    af_gap_events = [{"source": "baostock", "event_date": d, "event_type": "unknown",
                      "cash_div": None, "stk_div": None, "stk_bo_rate": None, "stk_co_rate": None,
                      "source_record": {"dividOperateDate": d}} for d in gap]
    m = T.strict_match_events(af_gap_events, ts_events, tol_days=tol_days, field_tol=field_tol)
    rep["supplement_match"] = m
    for mt in m["matched"]:
        rep["evidence"].append(_ev_evidence("baostock", code, mt["baostock"], "supplemented_by_tushare",
                                            mt["match_method"],
                                            "Tushare 提供该日第二来源事件(cash/stock 见 tushare)；baostock af 无 cash/stock 字段 -> 仅日期佐证，PARTIAL",
                                            matched=mt["tushare"], data_version=rep["data_version"]["tushare"]))
    for u in m["unmatched_baostock"]:
        rep["evidence"].append(_ev_evidence("baostock", code, u, "unmatched", None, "Tushare 无对应事件"))
    for a in m["ambiguous"]:
        rep["evidence"].append(_ev_evidence("baostock", code, a["baostock"], "ambiguous", None,
                                            "候选歧义: %s" % a.get("reason")))
    for c in m["conflicts"]:
        rep["evidence"].append(_ev_evidence("baostock", code, c["baostock"], "conflict", None,
                                            "冲突: %s" % c.get("reason")))
    for te in ts_events:
        rep["evidence"].append(_ev_evidence("tushare", code, te, "tushare_raw_event", "tushare_dividend",
                                            "Tushare 原始事件(实施)", data_version=rep["data_version"]["tushare"]))

    n_gap, n_sup = len(af_gap_events), len(m["matched"])
    if n_gap > 0 and n_sup == n_gap and not m["conflicts"] and not m["ambiguous"]:
        rep["final_status"] = PARTIAL
        rep["blocking_reasons"].append("gap 全部由 Tushare 第二来源日期精确覆盖，但 Baostock af 无 cash/stock 字段可交叉核对 -> PARTIAL（不进入 CORP_VERIFIED）")
    elif n_sup > 0:
        rep["final_status"] = PARTIAL
        rep["blocking_reasons"].append("部分补充: %d/%d gap 事件被 Tushare 匹配" % (n_sup, n_gap))
    else:
        rep["final_status"] = UNVERIFIED
        rep["blocking_reasons"].append("Tushare 未能匹配任何 gap 事件")
    rep["can_enter_corp_gate"] = False
    return rep
