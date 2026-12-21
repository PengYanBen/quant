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
    """公司行为验证：adjust_factor 除权除息日 vs dividend dividOperateDate 交叉核对（限研究窗口）。
    - 精确匹配 + 容差匹配(±tol_days，同一事件日期漂移) 均算命中；
    - only_in_af 仅保留「超出容差、无对应分红事件」的孤立事件（如特别分红/配股未在 dividend 返回）；
    - 明确「报告年度 != 实际除权除息日」。"""
    res = {"status": UNVERIFIED, "n_af_events": 0, "n_af_total": 0, "n_div_events": 0,
           "matched_exact": [], "matched_within_tol": [], "matched_ex_dates": [],
           "only_in_af": [], "only_in_div": [], "duplicate_af_dates": [],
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
    af_dates = [pd.Timestamp(x) for x in af["dividOperateDate"].dropna().tolist()]
    res["n_af_events"] = len(af_dates)
    from collections import Counter
    af_str = [str(x.date()) for x in af_dates]
    res["duplicate_af_dates"] = [d for d, c in Counter(af_str).items() if c > 1]
    div_dates = []
    if div_df is not None and len(div_df) and "dividOperateDate" in div_df.columns:
        for x in div_df["dividOperateDate"].tolist():
            s2 = str(x).strip()
            if s2 and s2.lower() not in ("nan", "nat", "none", ""):
                try:
                    dd = pd.Timestamp(s2)
                    if window is not None and not (pd.Timestamp(window[0]) <= dd <= pd.Timestamp(window[1])):
                        continue
                    div_dates.append(dd)
                except Exception:
                    pass
    res["n_div_events"] = len(div_dates)
    used_div = set(); matched_exact = []; matched_tol = []; only_af = []
    for a2 in af_dates:
        exact = [d for d in div_dates if d == a2]
        if exact:
            matched_exact.append(str(a2.date())); used_div.add(exact[0]); continue
        near = [d for d in div_dates if abs((d - a2).days) <= int(tol_days)]
        if near:
            d0 = near[0]; matched_tol.append({"af": str(a2.date()), "div": str(d0.date()), "days": int((a2 - d0).days)})
            used_div.add(d0)
        else:
            only_af.append(str(a2.date()))
    only_div = [str(d.date()) for d in div_dates if d not in used_div]
    res["matched_exact"] = sorted(matched_exact)
    res["matched_within_tol"] = sorted(matched_tol, key=lambda z: z["af"])
    res["matched_ex_dates"] = sorted(set(matched_exact) | {m["af"] for m in matched_tol})
    res["only_in_af"] = sorted(only_af)
    res["only_in_div"] = sorted(only_div)
    if div_df is not None and "_report_year" in getattr(div_df, "columns", []):
        for _, row in div_df.iterrows():
            op = str(row.get("dividOperateDate") or "").strip()
            if op and op.lower() not in ("nan", "nat", "none", ""):
                try:
                    res["report_year_vs_exdate"].append({"report_year": str(row.get("_report_year")),
                        "dividOperateDate": str(pd.Timestamp(op).date())})
                except Exception:
                    pass
    ok = (len(af_dates) > 0 and len(res["duplicate_af_dates"]) == 0 and len(only_af) == 0
          and len(only_div) == 0 and (len(matched_exact) + len(matched_tol)) > 0)
    if ok:
        res["status"] = VERIFIED
        res["note"] = ("窗口内 adjust_factor 与分红送转事件全部对应（精确 %d + 容差 %d, tol≤%dd）"
                       % (len(matched_exact), len(matched_tol), int(tol_days)))
    else:
        res["reason"] = ("公司行为未通过：dup=%d, exact=%d, tol=%d, only_in_af=%d%s, only_in_div=%d"
                         % (len(res["duplicate_af_dates"]), len(matched_exact), len(matched_tol),
                            len(only_af), ("(" + ",".join(sorted(only_af)) + ")" if only_af else ""), len(only_div)))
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
