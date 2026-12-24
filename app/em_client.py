"""Direct Eastmoney HTTP client (no akshare) for the highest-value, most reliable feeds:
  * daily/weekly/monthly K-line  (push2his)  -> backbone of the charts
  * full A-share spot snapshot   (push2 clist, one call -> price/PE/PB/mktcap/turnover)

A global rate-limiter + retry/backoff protects against the push2 temporary throttling.
All higher layers cache results into SQLite, so a throttled call degrades gracefully.
"""
import os
import time
import threading
import requests
import json
import re
import pandas as pd
from .config import USER_AGENT, EM_MIN_INTERVAL, EM_MAX_RETRY, EM_COOKIE

_session = requests.Session()
_headers = {
    "User-Agent": USER_AGENT,
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "*/*",
}
if EM_COOKIE:
    _headers["Cookie"] = EM_COOKIE
_session.headers.update(_headers)

_rate_lock = threading.Lock()
_last_call = [0.0]


def _throttle():
    with _rate_lock:
        dt = time.time() - _last_call[0]
        if dt < EM_MIN_INTERVAL:
            time.sleep(EM_MIN_INTERVAL - dt)
        _last_call[0] = time.time()


def _get_json(url, params):
    import random
    last = None
    for attempt in range(EM_MAX_RETRY):
        try:
            _throttle()
            r = _session.get(url, params=params, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:                       # noqa
            last = e
            time.sleep(1.5 * (2 ** attempt) + random.uniform(0, 0.6))
    raise RuntimeError(f"eastmoney request failed: {last}")


def secid(code: str) -> str:
    """Map a 6-digit code to eastmoney secid (market.code)."""
    code = str(code).strip()
    if code.startswith("920"):                       # 优先北交所 920
        return f"0.{code}"
    if code.startswith(("6", "9", "5")):             # SH stocks / funds / indexes
        return f"1.{code}"
    if code.startswith(("0", "2", "3", "1")):        # SZ
        return f"0.{code}"
    if code.startswith(("4", "8")):                  # BJ
        return f"0.{code}"
    return f"1.{code}"


def _sina_symbol(code: str) -> str:
    code = str(code).strip()
    if code.startswith("920"):                       # 优先北交所 920
        return "bj" + code
    if code.startswith(("6", "9", "5")):
        return "sh" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    return "sz" + code


def _sina_kline(code: str, datalen: int = 1200) -> pd.DataFrame:
    """Fallback daily K-line from Sina finance (unadjusted); same schema as eastmoney kline."""
    url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    params = {"symbol": _sina_symbol(code), "scale": "240", "ma": "no", "datalen": str(datalen)}
    r = _session.get(url, params=params, timeout=15)
    r.raise_for_status()
    txt = (r.text or "").strip()
    if not txt or txt in ("null", "[]"):
        return pd.DataFrame()
    txt = re.sub(r'([{,])\s*([A-Za-z_]\w*)\s*:', r'\1"\2":', txt)
    arr = json.loads(txt)
    if not arr:
        return pd.DataFrame()
    rows = []
    prev_close = None
    for it in arr:
        try:
            o = float(it["open"]); h = float(it["high"]); l = float(it["low"]); c = float(it["close"])
            v = float(it["volume"]) / 100.0
        except Exception:
            continue
        pc = prev_close if prev_close else o
        rows.append({"date": str(it["day"]), "open": o, "close": c, "high": h, "low": l,
                     "volume": v, "amount": round(c * v * 100, 2),
                     "amplitude": round((h - l) / pc * 100, 2) if pc else 0.0,
                     "pct_chg": round((c / pc - 1) * 100, 2) if pc else 0.0,
                     "change": round(c - pc, 3) if pc else 0.0, "turnover": float("nan")})
        prev_close = c
    df = pd.DataFrame(rows); df["code"] = str(code); df["name"] = ""
    return df


def _tencent_kline_qfq(code: str, datalen: int = 1550) -> pd.DataFrame:
    """Fallback daily K-line from Tencent -- 前复权(qfq). Same schema as eastmoney kline.

    东财 push2his 在部分网络环境不可达时，用腾讯「前复权」日线兜底（qfq 质量，可进严格预测）。
    腾讯该接口仅支持沪深；北交所返回空 -> 交由上层（Sina 兜底 / 严格门禁拒绝）。
    腾讯 qfqday 行格式: [date, open, close, high, low, volume, ...]。
    """
    sym = _sina_symbol(code)
    if sym.startswith("bj"):
        return pd.DataFrame()
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    params = {"param": "%s,day,,,%d,qfq" % (sym, int(datalen))}
    r = _session.get(url, params=params, timeout=15,
                     headers={"Referer": "https://gu.qq.com/", "User-Agent": USER_AGENT})
    r.raise_for_status()
    js = r.json()
    node = (js.get("data") or {}).get(sym) or {}
    rows = node.get("qfqday") or []   # P1-01：只接受 qfqday(真实前复权)；缺 qfqday 时不用 day 冒充 qfq
    if not rows:
        return pd.DataFrame()
    recs = []
    prev_close = None
    for it in rows:
        try:
            dt = str(it[0]); o = float(it[1]); c = float(it[2]); h = float(it[3]); l = float(it[4]); v = float(it[5])
        except Exception:
            continue
        pc = prev_close if prev_close else o
        recs.append({"date": dt, "open": o, "close": c, "high": h, "low": l, "volume": v,
                     "amount": round(c * v * 100, 2),
                     "amplitude": round((h - l) / pc * 100, 2) if pc else 0.0,
                     "pct_chg": round((c / pc - 1) * 100, 2) if pc else 0.0,
                     "change": round(c - pc, 3) if pc else 0.0, "turnover": float("nan")})
        prev_close = c
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    df["code"] = str(code); df["name"] = ""
    try:
        df.attrs.update({"source": "tencent", "adjust": "qfq", "is_fallback": True,
                         "trusted_qfq": True, "qfq_field": "qfqday",
                         "amount_is_estimated": True, "volume_unit": "lot",
                         "fetched_at": time.time()})
        df.attrs["data_asof"] = str(df["date"].iloc[-1])
    except Exception:
        pass
    return df


# ===================== Tushare 前复权 K线数据源（daily + adj_factor） =====================
# 说明：东财 push2his 在部分沙箱/网络环境被反爬重置(Empty reply)；Tushare 的 api.tushare.pro
# 在本环境可达，用 daily(不复权) + adj_factor 计算前复权(qfq)，schema 对齐 em_client.kline。
_ts_lock = threading.Lock()
_ts_last = [0.0]
_ts_pro_cache = [None]


def _tushare_enabled():
    # 测试期（pytest）不自动触发真实 Tushare 网络，避免拖慢/污染单测；由单测显式 mock。
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    return str(os.getenv("TUSHARE_ENABLED", "0")).lower() in ("1", "true", "yes", "on")


def _tushare_token():
    tok = os.getenv("TUSHARE_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    try:
        from .prediction.research import tushare_source as _tss
        return _tss.get_token()
    except Exception:
        return None


def _ts_code(code):
    c = "".join(ch for ch in str(code).strip() if ch.isdigit())
    if len(c) != 6:
        return None
    if c[0] in ("6", "9"):
        return c + ".SH"
    if c[0] in ("0", "1", "2", "3"):
        return c + ".SZ"
    if c[0] in ("4", "5", "8"):
        return c + ".BJ"
    return None


def _ts_interval():
    try:
        return max(0.0, float(os.getenv("TUSHARE_KLINE_MIN_INTERVAL", "0.8")))
    except Exception:
        return 0.8


def _ts_throttle():
    dt = time.time() - _ts_last[0]
    iv = _ts_interval()
    if dt < iv:
        time.sleep(iv - dt)
    _ts_last[0] = time.time()


def _ts_pro():
    if _ts_pro_cache[0] is None:
        import tushare as ts
        tok = _tushare_token()
        if not tok:
            raise RuntimeError("TUSHARE_TOKEN 未配置")
        _ts_pro_cache[0] = ts.pro_api(tok)
    return _ts_pro_cache[0]


def _tushare_kline_qfq(code, datalen=1600):
    """用 Tushare daily + adj_factor 计算前复权(qfq) 日线，返回与 kline() 同 schema 的 DataFrame。
    不可用(未装/无token/无数据)返回空 DataFrame（fail-closed，交由上层兜底/拒绝）。"""
    ts_code = _ts_code(code)
    if not ts_code:
        return pd.DataFrame()
    import datetime as _dt
    end = _dt.date.today().strftime("%Y%m%d")
    start = (_dt.date.today() - _dt.timedelta(days=int(max(int(datalen), 300)) * 2 + 120)).strftime("%Y%m%d")
    pro = _ts_pro()
    _ts_throttle()
    dly = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
    if dly is None or len(dly) == 0:
        return pd.DataFrame()
    _ts_throttle()
    adj = pro.adj_factor(ts_code=ts_code, start_date=start, end_date=end)
    if adj is None or len(adj) == 0:
        return pd.DataFrame()
    dly = dly.sort_values("trade_date").reset_index(drop=True)
    adj = adj.sort_values("trade_date").reset_index(drop=True)
    m = dly.merge(adj[["trade_date", "adj_factor"]], on="trade_date", how="left")
    m["adj_factor"] = pd.to_numeric(m["adj_factor"], errors="coerce").ffill().bfill()
    if m["adj_factor"].isna().all():
        return pd.DataFrame()
    af_latest = float(m["adj_factor"].iloc[-1])
    if af_latest <= 0:
        return pd.DataFrame()
    rows = []
    prev_adj_close = None
    for _, r in m.iterrows():
        af = float(r["adj_factor"]); ratio = af / af_latest
        o = float(r["open"]) * ratio; c = float(r["close"]) * ratio
        h = float(r["high"]) * ratio; l = float(r["low"]) * ratio
        vol = float(r["vol"])                          # 手
        amt = float(r.get("amount", 0.0)) * 1000.0     # 千元 -> 元
        pc = prev_adj_close if prev_adj_close else o
        pct = float(r["pct_chg"]) if r.get("pct_chg") is not None else ((c / pc - 1) * 100 if pc else 0.0)
        d = str(r["trade_date"])
        d = "%s-%s-%s" % (d[0:4], d[4:6], d[6:8]) if len(d) == 8 else d
        rows.append({"date": d, "open": round(o, 4), "close": round(c, 4),
                     "high": round(h, 4), "low": round(l, 4), "volume": vol,
                     "amount": round(amt, 2),
                     "amplitude": round((h - l) / pc * 100, 2) if pc else 0.0,
                     "pct_chg": round(pct, 2),
                     "change": round(c - pc, 3) if pc else 0.0,
                     "turnover": float("nan")})
        prev_adj_close = c
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["code"] = str(code); df["name"] = ""
    df = df.tail(int(datalen)).reset_index(drop=True)
    try:
        df.attrs.update({"source": "tushare", "adjust": "qfq", "is_fallback": False,
                         "trusted_qfq": True, "qfq_field": "adj_factor",
                         "amount_is_estimated": False, "volume_unit": "lot",
                         "fetched_at": time.time()})
        df.attrs["data_asof"] = str(df["date"].iloc[-1])
    except Exception:
        pass
    return df


def _baostock_enabled():
    # 测试期不自动触发真实网络；BAOSTOCK_ENABLED=0 可关闭；未安装 baostock 则不可用
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if str(os.getenv("BAOSTOCK_ENABLED", "1")).lower() in ("0", "false", "no", "off"):
        return False
    try:
        import baostock  # noqa
        return True
    except Exception:
        return False


def _baostock_kline_qfq(code, datalen=1600):
    """baostock 免费前复权(qfq) 日线，归一化为 em_client.kline 同 schema。
    baostock 内置前复权（无需 adj_factor），在本沙箱可达；不可用返回空 DataFrame。"""
    import datetime as _dt
    from .prediction.research import baostock_source as _bs
    start = (_dt.date.today() - _dt.timedelta(days=int(max(int(datalen), 300)) * 2 + 120)).strftime("%Y-%m-%d")
    end = _dt.date.today().strftime("%Y-%m-%d")
    raw = _bs.fetch_kline(str(code), start, end, "qfq")
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    df = raw.copy()
    df = df.rename(columns={"pctChg": "pct_chg", "pctchg": "pct_chg"})
    for c in ("open", "high", "low", "close"):
        if c not in df:
            return pd.DataFrame()
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "volume" in df:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100.0   # 股 -> 手
    else:
        df["volume"] = float("nan")
    if "amount" in df:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    else:
        df["amount"] = float("nan")
    if "pct_chg" not in df:
        df["pct_chg"] = df["close"].pct_change() * 100
    else:
        df["pct_chg"] = pd.to_numeric(df["pct_chg"], errors="coerce")
    df["change"] = df["close"].diff().round(3)
    prev = df["close"].shift(1)
    df["amplitude"] = (((df["high"] - df["low"]) / prev) * 100).round(2)
    df["turnover"] = float("nan")
    df["code"] = str(code); df["name"] = ""
    keep = ["date", "open", "close", "high", "low", "volume", "amount",
            "amplitude", "pct_chg", "change", "turnover", "code", "name"]
    for k in keep:
        if k not in df:
            df[k] = float("nan")
    df = df[keep].dropna(subset=["open", "high", "low", "close"]).tail(int(datalen)).reset_index(drop=True)
    if len(df) == 0:
        return pd.DataFrame()
    try:
        df.attrs.update({"source": "baostock", "adjust": "qfq", "is_fallback": False,
                         "trusted_qfq": True, "qfq_field": "baostock_qfq",
                         "amount_is_estimated": False, "volume_unit": "lot",
                         "fetched_at": time.time()})
        df.attrs["data_asof"] = str(df["date"].iloc[-1])
    except Exception:
        pass
    return df


_KLT = {"daily": 101, "weekly": 102, "monthly": 103, "60m": 60, "30m": 30, "15m": 15, "5m": 5, "1m": 1}


def kline(code: str, period: str = "daily", adjust: str = "qfq", beg: str = "0", end: str = "20500101") -> pd.DataFrame:
    """Daily/weekly/monthly K-line. adjust: qfq|hfq|''(none). Returns tidy DataFrame."""
    fqt = {"qfq": 1, "hfq": 2, "": 0, "none": 0}.get(adjust, 1)
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid(code), "klt": _KLT.get(period, 101), "fqt": fqt,
        "beg": beg, "end": end, "lmt": "100000",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }
    cols = ["date", "open", "close", "high", "low", "volume", "amount",
            "amplitude", "pct_chg", "change", "turnover"]
    df = None
    try:
        _throttle()
        _resp = _session.get(url, params=params, timeout=5)
        _resp.raise_for_status()
        js = _resp.json()
        data = js.get("data") or {}
        klines = data.get("klines") or []
        if klines:
            rows = [line.split(",") for line in klines]
            df = pd.DataFrame(rows, columns=cols)
            for col in ["open", "close", "high", "low", "volume", "amount", "amplitude", "pct_chg", "change", "turnover"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["code"] = str(code)
            df["name"] = data.get("name", "")
            df = df.reset_index(drop=True)
    except Exception:
        df = None
    if df is not None and len(df):
        try:
            df.attrs.update({"source": "eastmoney", "adjust": adjust,
                             "is_fallback": False, "fetched_at": time.time()})
            df.attrs["data_asof"] = str(df["date"].iloc[-1])
        except Exception:
            pass
        return df
    # 东财不可达/限流时的日线兜底：优先腾讯「前复权(qfq)」，其次新浪「未复权」(最后兜底)
    if period == "daily":
        if adjust == "qfq" and _baostock_enabled():
            # P1-01：东财不可达时，用 baostock 免费前复权(qfq) 可信真实数据源兜底
            try:
                bd = _baostock_kline_qfq(code)
                if bd is not None and len(bd):
                    return bd
            except Exception:
                pass
        if adjust == "qfq":   # P1-01：仅前复权请求才用腾讯 qfq 兜底，其他复权口径保持原语义
            try:
                td = _tencent_kline_qfq(code)
                if td is not None and len(td):
                    return td
            except Exception:
                pass
        try:
            sd = _sina_kline(code)
            if sd is not None and len(sd):
                try:
                    sd.attrs.update({"source": "sina", "adjust": "none",
                                     "is_fallback": True, "fetched_at": time.time()})
                    sd.attrs["data_asof"] = str(sd["date"].iloc[-1])
                except Exception:
                    pass
                return sd
        except Exception:
            pass
    return pd.DataFrame(columns=cols + ["code", "name"])


# spot snapshot fields: (field_code -> friendly name)
_SPOT_FIELDS = {
    "f12": "code", "f14": "name", "f2": "price", "f3": "pct_chg", "f4": "change",
    "f5": "volume", "f6": "amount", "f7": "amplitude", "f8": "turnover",
    "f9": "pe", "f10": "vol_ratio", "f15": "high", "f16": "low", "f17": "open",
    "f18": "pre_close", "f20": "total_mv", "f21": "circ_mv", "f23": "pb",
    "f62": "main_net_inflow", "f100": "industry", "f13": "market",
}
_SPOT_NUM = ["price", "pct_chg", "change", "volume", "amount", "amplitude", "turnover",
             "pe", "vol_ratio", "high", "low", "open", "pre_close", "total_mv", "circ_mv",
             "pb", "main_net_inflow"]
_SPOT_FS = "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048"   # SH + SZ + BJ A shares



# ---------------------------------------------------------------------------
# Sina market-center spot fallback.
# push2.eastmoney.com/clist is unreachable in some sandbox/network environments;
# Sina exposes the same full A-share snapshot paginated (100 rows/page). We fetch
# pages concurrently and map them onto the _SPOT_FIELDS schema so every caller of
# spot()/get_spot() keeps working unchanged. Never raises; empty frame on failure.
# ---------------------------------------------------------------------------
def _sina_to_num(v):
    try:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().replace(",", "")
        if s in ("", "-", "--", "None"):
            return None
        return float(s)
    except Exception:
        return None


def _sina_spot() -> pd.DataFrame:
    import json as _json
    import urllib.request as _urlreq
    from concurrent.futures import ThreadPoolExecutor

    base = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/"
            "json_v2.php/Market_Center.getHQNodeData")
    hdr = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
    cols = list(_SPOT_FIELDS.values())

    def fetch_page(p):
        url = (base + "?page=%d&num=100&sort=changepercent&asc=0"
               "&node=hs_a&symbol=&_s_r_a=page") % p
        try:
            req = _urlreq.Request(url, headers=hdr)
            with _urlreq.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode("utf-8", "ignore")
            return _json.loads(raw) or []
        except Exception:
            return []

    try:
        first = fetch_page(1)
        if not first:
            return pd.DataFrame(columns=cols)
        rows = list(first)
        # ~56 pages cover all A shares (~5581). Cap at 70 pages for safety.
        with ThreadPoolExecutor(max_workers=10) as ex:
            for chunk in ex.map(fetch_page, range(2, 71)):
                if chunk:
                    rows += chunk
    except Exception:
        return pd.DataFrame(columns=cols)

    seen, recs = set(), []
    for r in rows:
        code = str(r.get("code") or "").strip()
        if not code or code in seen:
            continue
        seen.add(code)
        recs.append({
            "code": code, "name": r.get("name"),
            "price": _sina_to_num(r.get("trade")),
            "pct_chg": _sina_to_num(r.get("changepercent")),
            "change": _sina_to_num(r.get("pricechange")),
            "volume": _sina_to_num(r.get("volume")),
            "amount": _sina_to_num(r.get("amount")),
            "amplitude": None,
            "turnover": _sina_to_num(r.get("turnoverratio")),
            "pe": _sina_to_num(r.get("per")),
            "vol_ratio": None,
            "high": _sina_to_num(r.get("high")),
            "low": _sina_to_num(r.get("low")),
            "open": _sina_to_num(r.get("open")),
            "pre_close": _sina_to_num(r.get("settlement")),
            "total_mv": _sina_to_num(r.get("mktcap")),
            "circ_mv": _sina_to_num(r.get("nmc")),
            "pb": _sina_to_num(r.get("pb")),
            "main_net_inflow": None, "industry": None, "market": None,
        })
    if not recs:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(recs)
    df = df[[c for c in cols if c in df.columns]]
    return df.reset_index(drop=True)


def _spot_rows_to_df(diff) -> pd.DataFrame:
    """把 push2 clist 的 diff 行转为标准 spot DataFrame（含数值化与去重）。"""
    df = pd.DataFrame(diff)
    if df.empty:
        return pd.DataFrame(columns=list(_SPOT_FIELDS.values()))
    df = df.rename(columns=_SPOT_FIELDS)
    df = df[[c for c in _SPOT_FIELDS.values() if c in df.columns]]
    for col in _SPOT_NUM:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "code" in df.columns:
        df = df.drop_duplicates(subset="code")
    return df.reset_index(drop=True)


def spot() -> pd.DataFrame:
    """全市场 A 股实时快照。

    修复（数据准确性）：push2 clist 即使 pz 设很大，单页也最多返回 100 行
    （响应里的 data.total 是真实总数，但 diff 只有首批 100 条，且默认按 pct_chg 降序）。
    旧实现把「首批」当全市场，导致仪表盘「上涨/下跌/涨跌停家数」只统计了涨幅榜前 100
    只，出现「100 只全上涨、0 只下跌」的错误。
    现策略：
      1) 先取第 1 页，读 data.total；
      2) total <= 返回行数 => 一次已覆盖全市场，直接用 push2（字段最全）；
      3) 否则说明被截断 => 改用 Sina 全市场快照 _sina_spot()（并发翻页抓全部 A 股）；
      4) Sina 也失败时，退化为 push2 首批（尽力而为，绝不抛异常）。
    """
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    params = {
        "pn": 1, "pz": 100, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f3",
        "fs": _SPOT_FS, "fields": ",".join(_SPOT_FIELDS.keys()),
    }
    first_df, total = None, None
    try:
        _throttle()
        r = _session.get(url, params=params, timeout=8)
        r.raise_for_status()
        js = r.json()
        data = js.get("data") or {}
        total = data.get("total")
        diff = data.get("diff") or []
        if isinstance(diff, dict):                   # sometimes keyed by index
            diff = list(diff.values())
        if diff:
            first_df = _spot_rows_to_df(diff)
    except Exception:
        first_df, total = None, None

    # 一次即覆盖全市场：直接用 push2（保留 industry 等完整字段）
    try:
        if first_df is not None and len(first_df) and total is not None and int(total) <= len(first_df):
            return first_df
    except Exception:
        pass

    # 被截断 / 首批失败：用 Sina 全市场快照，保证全市场统计正确
    sina = _sina_spot()
    if sina is not None and len(sina):
        return sina

    # 兜底：push2 首批（若有），否则空表
    if first_df is not None and len(first_df):
        return first_df
    return pd.DataFrame(columns=list(_SPOT_FIELDS.values()))


def spot_by_code() -> dict:
    df = spot()
    return {str(r["code"]): r.to_dict() for _, r in df.iterrows()}
