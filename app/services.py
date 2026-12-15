"""Service / orchestration layer.

Ties together: eastmoney kline client, spot snapshot, SQLite cache, and the analysis
modules (indicators, signals, patterns, chip, strategies). The web/API layer only calls
into here. Everything is cache-first so the UI stays responsive under upstream throttling.
"""
import math
import os
import time
import threading
import pandas as pd
from . import em_client, cache, indicators, signals, patterns, chip, strategies
from .config import TTL_SPOT, TTL_KLINE, DEFAULT_KLINE_DAYS

# Curated liquid universe (code -> name) for quick access & bounded technical scans.
UNIVERSE = [
    ("600000", "浦发银行"), ("600036", "招商银行"), ("600519", "贵州茅台"), ("601398", "工商银行"),
    ("601288", "农业银行"), ("601318", "中国平安"), ("600030", "中信证券"), ("601012", "隆基绿能"),
    ("600276", "恒瑞医药"), ("600887", "伊利股份"), ("601088", "中国神华"), ("600900", "长江电力"),
    ("601899", "紫金矿业"), ("600028", "中国石化"), ("601857", "中国石油"), ("600585", "海螺水泥"),
    ("000001", "平安银行"), ("000002", "万科A"), ("000333", "美的集团"), ("000651", "格力电器"),
    ("000858", "五粮液"), ("000725", "京东方A"), ("002415", "海康威视"), ("002594", "比亚迪"),
    ("002714", "牧原股份"), ("300750", "宁德时代"), ("300059", "东方财富"), ("300015", "爱尔眼科"),
    ("300760", "迈瑞医疗"), ("300124", "汇川技术"), ("002230", "科大讯飞"), ("002475", "立讯精密"),
    ("601888", "中国中免"), ("603288", "海天味业"), ("688981", "中芯国际"), ("688111", "金山办公"),
    ("601668", "中国建筑"), ("600309", "万华化学"), ("002352", "顺丰控股"), ("601166", "兴业银行"),
]
UNIVERSE_CODES = [c for c, _ in UNIVERSE]


# ----------------------------- data access -----------------------------
_refresh_lock = threading.Lock()
_inflight = set()


def _bg_refresh_spot():
    try:
        d = em_client.spot()
        if d is not None and len(d):
            cache.save_df("spot", d)
    except Exception:
        pass
    finally:
        with _refresh_lock:
            _inflight.discard("spot")


def _kline_meta(code, period, adjust, df):
    # P1-01：保存数据「真实」来源/复权方式，严禁用调用方请求参数覆盖实际行情属性
    # （否则新浪未复权回退数据会被错误持久化为 adjust=qfq，误导下游数据门禁）。
    _attrs = getattr(df, "attrs", {}) or {}
    meta = {"source": _attrs.get("source"),
            "adjust": _attrs.get("adjust"),          # 真实复权方式（新浪回退=none）
            "is_fallback": bool(_attrs.get("is_fallback", False)),
            "requested_adjust": adjust,              # 调用方请求值，仅审计用
            "fetched_at": time.time()}
    try:
        meta["data_asof"] = str(df["date"].iloc[-1]) if len(df) else None
    except Exception:
        meta["data_asof"] = None
    return meta


def _bg_refresh_kline(code, period, adjust, table):
    try:
        new = em_client.kline(code, period=period, adjust=adjust)
        if new is not None and len(new):
            cache.save_df(table, new, _kline_meta(code, period, adjust, new))
    except Exception:
        pass
    finally:
        with _refresh_lock:
            _inflight.discard(table)


_spot_fail_until = [0.0]
SPOT_FAIL_COOLDOWN = float(os.getenv("SPOT_FAIL_COOLDOWN", "45"))


def get_spot(force=False) -> pd.DataFrame:
    """Stale-while-revalidate: serve cache instantly, refresh stale cache in background.

    断路器（Phase 5）：上游 spot 快照失败后，冷却 SPOT_FAIL_COOLDOWN 秒内不再重试，
    直接返回最近缓存或空，避免每次调用都阻塞数秒~数十秒（push2 clist 在部分环境不可达）。
    """
    df, fresh = cache.get_df("spot", TTL_SPOT)
    if df is not None and len(df) and not force:
        if not fresh:
            with _refresh_lock:
                if "spot" not in _inflight:
                    _inflight.add("spot")
                    threading.Thread(target=_bg_refresh_spot, daemon=True).start()
        return df
    if not force and time.time() < _spot_fail_until[0]:
        return df if df is not None else pd.DataFrame()
    try:
        fresh_df = em_client.spot()
        if fresh_df is not None and len(fresh_df):
            cache.save_df("spot", fresh_df)
            _spot_fail_until[0] = 0.0
            return fresh_df
        _spot_fail_until[0] = time.time() + SPOT_FAIL_COOLDOWN
    except Exception:
        _spot_fail_until[0] = time.time() + SPOT_FAIL_COOLDOWN
    return df if df is not None else pd.DataFrame()


def get_kline(code, days=DEFAULT_KLINE_DAYS, period="daily", adjust="qfq", force=False) -> pd.DataFrame:
    """Stale-while-revalidate: cached bars return instantly; miss triggers a blocking fetch.

    P1-02：返回的 DataFrame.attrs 携带行情来源/复权/新鲜度元数据(source/adjust/is_fallback/
    cache_age_seconds/data_asof)，供预测适配器判断数据可信度，避免"回退到未复权源仍标记为东财qfq"。
    """
    table = f"kline_{code}_{period}_{adjust or 'none'}"
    df, fresh = cache.get_df(table, TTL_KLINE)
    if df is not None and len(df) and not force:
        if not fresh:
            with _refresh_lock:
                if table not in _inflight:
                    _inflight.add(table)
                    threading.Thread(target=_bg_refresh_kline, args=(code, period, adjust, table), daemon=True).start()
        out = df.tail(days).reset_index(drop=True)
        meta = dict(cache.get_meta(table) or {})
        meta["cache_age_seconds"] = cache.age(table)
        meta["from_cache"] = True
        out.attrs.update(meta)
        return out
    try:
        new = em_client.kline(code, period=period, adjust=adjust)
        if new is not None and len(new):
            cache.save_df(table, new, _kline_meta(code, period, adjust, new))
            df = new
    except Exception:
        pass
    if df is None:
        return pd.DataFrame()
    out = df.tail(days).reset_index(drop=True)
    meta = _kline_meta(code, period, adjust, df)
    meta["from_cache"] = False
    out.attrs.update(meta)
    return out


def stock_name(code) -> str:
    spot = get_spot()
    if len(spot):
        row = spot[spot["code"].astype(str) == str(code)]
        if len(row):
            return str(row.iloc[0]["name"])
    for c, n in UNIVERSE:
        if c == code:
            return n
    return code


def stock_basic(code) -> dict:
    spot = get_spot()
    info = {"code": code, "name": stock_name(code)}
    if len(spot):
        row = spot[spot["code"].astype(str) == str(code)]
        if len(row):
            r = row.iloc[0].to_dict()
            for k in ["price", "pct_chg", "change", "amount", "turnover", "pe", "pb",
                      "total_mv", "circ_mv", "high", "low", "open", "pre_close", "industry", "vol_ratio"]:
                v = r.get(k)
                info[k] = None if (v is None or (isinstance(v, float) and math.isnan(v))) else v
    return info


# ----------------------------- helpers -----------------------------
def _num(x, nd=3):
    try:
        if x is None:
            return None
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, nd)
    except Exception:
        return None


def _series_to_list(s: pd.Series, nd=3):
    return [_num(v, nd) for v in s.tolist()]


# ----------------------------- analysis -----------------------------
def analyze(code, days=300, indicator_groups=None) -> dict:
    """Full analysis payload for the K-line page."""
    kline = get_kline(code, days=max(days, 260))
    if len(kline) == 0:
        return {"code": code, "name": stock_name(code), "error": "无法获取K线数据（可能被限流，请稍后重试）",
                "dates": [], "ohlc": [], "volume": [], "indicators": {}, "signals": {}, "patterns": [], "chip": {}}
    kline = kline.tail(days).reset_index(drop=True)
    basic = stock_basic(code)
    name = basic.get("name") or kline["name"].iloc[-1] or code

    dates = [str(d) for d in kline["date"].tolist()]
    ohlc = [[_num(r.open), _num(r.close), _num(r.low), _num(r.high)] for r in kline.itertuples()]
    volume = [_num(v, 0) for v in kline["volume"].tolist()]

    ind = indicators.compute_all(kline)
    want = indicator_groups or list(ind.keys())
    ind_out = {}
    for g in want:
        if g in ind:
            ind_out[g] = {col: _series_to_list(ind[g][col]) for col in ind[g].columns}

    sig = signals.evaluate(kline)
    pats = patterns.active(kline, window=1)
    try:
        chip_res = chip.compute(kline, days=210)
    except Exception:
        chip_res = {"levels": [], "stats": {}}

    # latest highlight values
    latest = {}
    try:
        macd = ind["MACD"].iloc[-1]; kdj = ind["KDJ"].iloc[-1]
        latest = {"DIF": _num(macd["DIF"]), "DEA": _num(macd["DEA"]), "MACD": _num(macd["MACD"]),
                  "K": _num(kdj["K"]), "D": _num(kdj["D"]), "J": _num(kdj["J"])}
    except Exception:
        pass

    return {
        "code": code, "name": name, "basic": basic,
        "dates": dates, "ohlc": ohlc, "volume": volume,
        "indicators": ind_out, "indicator_labels": indicators.INDICATOR_LABELS,
        "signals": sig, "patterns": pats,
        "pattern_all": list(patterns.compute_all(kline).values()),
        "chip": chip_res, "latest": latest,
        "bars": len(kline),
    }


def quick_signal(code, days=260) -> dict:
    kline = get_kline(code, days=days)
    if len(kline) == 0:
        return {"code": code, "name": stock_name(code), "recommendation": "无数据", "net_score": 0}
    sig = signals.evaluate(kline)
    return {"code": code, "name": stock_name(code),
            "recommendation": sig["recommendation"], "net_score": sig["net_score"],
            "buy_score": sig["buy_score"], "sell_score": sig["sell_score"],
            "signals": sig["signals"]}


# ----------------------------- screening -----------------------------
def fundamental_screen(pe_max=None, pe_min=None, pb_max=None, price_min=None, price_max=None,
                       pct_min=None, turnover_min=None, mv_min_yi=None, industry=None,
                       limit=200) -> dict:
    spot = get_spot()
    if len(spot) == 0:
        return {"error": "无实时行情缓存，请稍后重试（东方财富限流恢复后自动可用）", "rows": [], "total": 0}
    df = spot.copy()
    df = df[df["price"].notna()]
    cond = pd.Series(True, index=df.index)
    if pe_max is not None: cond &= (df["pe"] > 0) & (df["pe"] <= pe_max)
    if pe_min is not None: cond &= (df["pe"] >= pe_min)
    if pb_max is not None: cond &= (df["pb"] > 0) & (df["pb"] <= pb_max)
    if price_min is not None: cond &= (df["price"] >= price_min)
    if price_max is not None: cond &= (df["price"] <= price_max)
    if pct_min is not None: cond &= (df["pct_chg"] >= pct_min)
    if turnover_min is not None: cond &= (df["turnover"] >= turnover_min)
    if mv_min_yi is not None: cond &= (df["circ_mv"] >= mv_min_yi * 1e8)
    if industry: cond &= (df["industry"].astype(str).str.contains(industry, na=False))
    res = df[cond].sort_values("pct_chg", ascending=False)
    total = int(len(res))
    rows = res.head(limit).to_dict("records")
    rows = [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows]
    return {"total": total, "rows": rows}


def technical_screen(strategy_key, codes=None, limit=60) -> dict:
    strat = strategies.REGISTRY.get(strategy_key)
    if not strat:
        return {"error": f"未知策略 {strategy_key}", "matched": []}
    codes = codes or UNIVERSE_CODES[:limit]
    funda = None
    spot = get_spot()
    matched, scanned = [], 0
    for code in codes:
        kline = get_kline(code, days=400)
        scanned += 1
        if len(kline) < 60:
            continue
        f = None
        if strat.requires_fundamental and len(spot):
            row = spot[spot["code"].astype(str) == str(code)]
            if len(row):
                r = row.iloc[0]
                f = {"pe": r.get("pe"), "pb": r.get("pb"), "roe": None}  # ROE needs financials
        try:
            r = strat.evaluate(kline, f)
        except Exception:
            continue
        if r.get("matched"):
            matched.append({"code": code, "name": stock_name(code),
                            "reason": r.get("reason"), "metrics": r.get("metrics", {})})
    return {"strategy": strat.name, "key": strategy_key, "scanned": scanned,
            "matched_count": len(matched), "matched": matched}


def signal_scan(codes=None, limit=40) -> dict:
    codes = codes or UNIVERSE_CODES[:limit]
    out = []
    for code in codes:
        kline = get_kline(code, days=260)
        if len(kline) < 60:
            continue
        sig = signals.evaluate(kline)
        if sig["recommendation"] in ("买入", "卖出"):
            out.append({"code": code, "name": stock_name(code),
                        "recommendation": sig["recommendation"], "net_score": sig["net_score"],
                        "buy_score": sig["buy_score"], "sell_score": sig["sell_score"]})
    out.sort(key=lambda x: x["net_score"], reverse=True)
    return {"count": len(out), "rows": out}


def universe_list():
    spot = get_spot()
    price_map = {}
    if len(spot):
        for _, r in spot.iterrows():
            price_map[str(r["code"])] = r.to_dict()
    out = []
    for code, name in UNIVERSE:
        p = price_map.get(code, {})
        out.append({"code": code, "name": name,
                    "price": _num(p.get("price")), "pct_chg": _num(p.get("pct_chg")),
                    "pe": _num(p.get("pe")), "pb": _num(p.get("pb")), "industry": p.get("industry")})
    return out


def _limit_pct(code, name) -> float:
    """按板块 + ST 估算个股当日涨跌停幅度（%）。

    A 股各板块涨跌停规则不同：固定用 ±9.8% 会把创业板/科创板(±20%)、北交所(±30%)
    的非涨跌停股票误计为涨跌停，也会漏掉 ST(±5%) 的涨跌停。这里按代码前缀 + 名称是否
    含 ST 估算：
      - 北交所：43/83/87/88 开头 或 920 开头 -> 30%
      - 创业板：300/301/302；科创板：688/689 -> 20%（注册制，ST 亦为 20%）
      - 主板：名称含 ST -> 5%，否则 10%
    """
    c = str(code).strip().zfill(6)
    nm = str(name or "").upper()
    if c[:3] == "920" or c[:1] in ("4", "8"):
        return 30.0
    if c[:3] in ("300", "301", "302", "688", "689"):
        return 20.0
    return 5.0 if "ST" in nm else 10.0


def market_overview() -> dict:
    spot = get_spot()
    if len(spot) == 0:
        return {"error": "行情缓存尚未就绪", "count": 0}
    up = int((spot["pct_chg"] > 0).sum())
    down = int((spot["pct_chg"] < 0).sum())
    flat = int((spot["pct_chg"] == 0).sum())
    # 涨跌停：按各板块实际涨跌停幅度判定（含 0.2% 四舍五入容差），而非固定 ±9.8%
    limit_up = limit_down = 0
    eps = 0.2
    for code, name, p in zip(spot["code"], spot["name"], spot["pct_chg"]):
        try:
            p = float(p)
        except (TypeError, ValueError):
            continue
        if math.isnan(p):
            continue
        lim = _limit_pct(code, name) - eps
        if p >= lim:
            limit_up += 1
        elif p <= -lim:
            limit_down += 1
    top = spot.sort_values("pct_chg", ascending=False).head(10)
    top = top[["code", "name", "price", "pct_chg", "amount", "turnover"]].to_dict("records")
    top = [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in top]
    return {"count": int(len(spot)), "up": up, "down": down, "flat": flat,
            "limit_up": limit_up, "limit_down": limit_down, "top_gainers": top}
