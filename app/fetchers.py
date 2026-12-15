"""Extensible daily-data feed framework (registry + akshare-backed fetchers).

Each feed is a FeedSpec with a fetch function, a cache table name and TTL. The web
layer calls fetch_feed(key); it returns cached data when fresh, otherwise refetches
(with retry/backoff). If upstream is throttled/unavailable it degrades gracefully to
stale cache (marked stale=True) or an empty frame with an `error` note — never raises.

ADD A NEW FEED: define a `fetch_xxx()` returning a DataFrame, then FEEDS["key"]=FeedSpec(...).
"""
import time
import datetime as dt
import pandas as pd
from . import cache

try:
    import akshare as ak
    _HAS_AK = True
except Exception:
    _HAS_AK = False

    class _MissingAkshare:
        """akshare 未安装时的占位对象：任何属性访问都抛出清晰、可操作的错误，
        由 fetch_feed 统一捕获并作为 error 返回给 UI（避免裸 'name ak is not defined'）。"""

        def __getattr__(self, name):
            raise RuntimeError(
                "akshare 未安装，该数据源不可用；请在部署环境执行 `pip install akshare` 后重启服务")

    ak = _MissingAkshare()


def _today():
    return dt.date.today().strftime("%Y%m%d")


def _recent_days(n=10):
    """Return list of recent date strings (today backwards)."""
    out = []
    d = dt.date.today()
    for _ in range(n):
        out.append(d.strftime("%Y%m%d"))
        d -= dt.timedelta(days=1)
    return out


def _recent_quarter_ends(n=12):
    """最近 n 个「不晚于今天」的季度末日（YYYYMMDD，近→远），用于按报告期查询的接口。"""
    out = []
    today = dt.date.today()
    for yy in range(today.year, today.year - 4, -1):
        for mm in (12, 9, 6, 3):
            qe = (dt.date(yy + (1 if mm == 12 else 0), (1 if mm == 12 else mm + 1), 1)
                  - dt.timedelta(days=1))
            if qe <= today:
                out.append(qe.strftime("%Y%m%d"))
            if len(out) >= n:
                return out
    return out


def _ak_retry(fn, tries=3, wait=2.0, **kw):
    last = None
    for i in range(tries):
        try:
            return fn(**kw)
        except Exception as e:                       # noqa
            last = e
            time.sleep(wait * (i + 1))
    raise RuntimeError(f"{getattr(fn,'__name__','feed')} failed: {str(last)[:160]}")


class FeedSpec:
    def __init__(self, key, name, category, fn, ttl=6 * 3600, note=""):
        self.key = key; self.name = name; self.category = category
        self.fn = fn; self.ttl = ttl; self.note = note


FEEDS = {}


def register_feed(key, name, category, ttl=6 * 3600, note=""):
    def deco(fn):
        FEEDS[key] = FeedSpec(key, name, category, fn, ttl, note)
        return fn
    return deco


def fetch_feed(key, force=False, **params):
    """Return dict {key,name,data(records),columns,stale,error,updated}."""
    spec = FEEDS.get(key)
    if not spec:
        return {"key": key, "error": f"unknown feed {key}", "data": [], "columns": [], "stale": True}
    table = f"feed_{key}"
    cached = cache.load_df(table)
    age = cache.age(table)
    fresh = age is not None and age < spec.ttl
    if cached is not None and fresh and not force:
        return _payload(spec, cached, stale=False, updated=age)
    try:
        df = spec.fn(**_merge_params(key, params))
        if df is None:
            df = pd.DataFrame()
        df = _to_native(df)
        cache.save_df(table, df)
        return _payload(spec, df, stale=False, updated=0)
    except Exception as e:
        if cached is not None and len(cached):
            return _payload(spec, cached, stale=True, updated=age, error=str(e)[:160])
        return {"key": key, "name": spec.name, "category": spec.category,
                "data": [], "columns": [], "stale": True, "error": str(e)[:160], "updated": None}


def _merge_params(key, params):
    p = dict(params)
    if key in ("dragon_tiger", "block_trade") and "start_date" not in p:
        p["start_date"] = _recent_days(20)[-1]
        p["end_date"] = _today()
    if key == "limit_up" and "date" not in p:
        p["date"] = _today()
    return p


def _records(df: pd.DataFrame):
    """Convert DataFrame to JSON-safe records: NaN / ±Inf -> None (not NaN)."""
    if df is None or len(df) == 0:
        return []
    d = df.replace([float("inf"), float("-inf")], float("nan"))
    mask = d.notna()
    d = d.astype(object).where(mask, None)
    return d.to_dict("records")


def _payload(spec, df, stale, updated, error=None):
    df = _to_native(df)
    return {
        "key": spec.key, "name": spec.name, "category": spec.category,
        "columns": [str(c) for c in df.columns],
        "data": _records(df),
        "rows": int(len(df)), "stale": stale, "error": error,
        "updated_sec": None if updated is None else round(float(updated)),
    }


def _to_native(df: pd.DataFrame) -> pd.DataFrame:
    """Make JSON-serialisable + drop all-NA columns."""
    if df is None or len(df) == 0:
        return pd.DataFrame() if df is None else df
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].astype(str)
    return df


# ---------------------- feed implementations ----------------------
@register_feed("dividends", "股票分红配送", "basic", ttl=24 * 3600)
def fetch_dividends(date=None):
    """分红配送按「报告期」查询（如 20251231=年报、20250630=中报）。

    akshare `stock_fhps_em` 需要报告期日期；传非报告期(如今天)会返回空并抛
    `'NoneType' object is not subscriptable`。未指定 date 时向前回溯最近季度末，
    优先返回「数据较完整」的报告期（近→远），都很稀疏时回退到最近的非空报告期。
    """
    if date:
        try:
            return ak.stock_fhps_em(date=str(date))
        except Exception:
            return pd.DataFrame()
    latest_nonempty = None
    for d in _recent_quarter_ends(12):
        try:
            df = ak.stock_fhps_em(date=d)
        except Exception:
            continue
        if df is not None and len(df):
            if latest_nonempty is None:
                latest_nonempty = df
            if len(df) >= 50:   # 数据较完整的报告期直接返回（避免只展示十余行的稀疏季报）
                return df
    return latest_nonempty if latest_nonempty is not None else pd.DataFrame()


@register_feed("dragon_tiger", "股票龙虎榜", "basic", ttl=12 * 3600)
def fetch_dragon_tiger(start_date=None, end_date=None):
    return _ak_retry(ak.stock_lhb_detail_em, start_date=start_date, end_date=end_date, tries=2)


@register_feed("block_trade", "股票大宗交易", "basic", ttl=12 * 3600)
def fetch_block_trade(start_date=None, end_date=None):
    return _ak_retry(ak.stock_dzjy_mrmx, symbol="A股", start_date=start_date, end_date=end_date, tries=2)


@register_feed("industry_fund_flow", "行业资金流向", "money", ttl=3600)
def fetch_industry_fund_flow(indicator="今日"):
    return _ak_retry(ak.stock_fund_flow_sector_rank_em, indicator=indicator,
                     sector_type="行业资金流", tries=2, wait=3)


@register_feed("concept_fund_flow", "概念资金流向", "money", ttl=3600)
def fetch_concept_fund_flow(indicator="今日"):
    return _ak_retry(ak.stock_fund_flow_sector_rank_em, indicator=indicator,
                     sector_type="概念资金流", tries=2, wait=3)


@register_feed("limit_up", "涨停原因揭密", "market", ttl=3600)
def fetch_limit_up(date=None):
    date = date or _today()
    # try today then previous days until non-empty (needs a trading day)
    for d in _recent_days(8):
        try:
            df = ak.stock_zt_pool_em(date=d)
            if df is not None and len(df):
                return df
        except Exception:
            time.sleep(1.0)
    return pd.DataFrame()


@register_feed("limit_down", "跌停股池", "market", ttl=3600)
def fetch_limit_down(date=None):
    for d in _recent_days(8):
        try:
            df = ak.stock_zt_pool_dtgc_em(date=d)
            if df is not None and len(df):
                return df
        except Exception:
            time.sleep(1.0)
    return pd.DataFrame()


@register_feed("etf", "每日ETF数据", "basic", ttl=3600)
def fetch_etf():
    return _ak_retry(ak.fund_etf_spot_em, tries=2, wait=3)


@register_feed("popularity", "股吧人气排名", "popularity", ttl=3600)
def fetch_popularity():
    return _ak_retry(ak.stock_hot_rank_em, tries=2)


@register_feed("comment", "千股千评", "popularity", ttl=6 * 3600)
def fetch_comment():
    return _ak_retry(ak.stock_comment_em, tries=2)


@register_feed("industry_boards", "行业板块", "scope", ttl=24 * 3600)
def fetch_industry_boards():
    return _ak_retry(ak.stock_board_industry_name_em, tries=2, wait=3)


@register_feed("concept_boards", "概念板块", "scope", ttl=24 * 3600)
def fetch_concept_boards():
    return _ak_retry(ak.stock_board_concept_name_em, tries=2, wait=3)


@register_feed("individual_fund_flow", "个股资金流向", "money", ttl=3600)
def fetch_individual_fund_flow(stock=None, market=None):
    stock = stock or "600000"
    market = market or ("sh" if stock.startswith("6") else "sz")
    return _ak_retry(ak.stock_fund_flow_individual_hist_em, stock=stock, market=market, tries=2)


def feed_catalog():
    return [{"key": s.key, "name": s.name, "category": s.category, "note": s.note} for s in FEEDS.values()]
