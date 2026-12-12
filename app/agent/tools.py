"""Agent 工具层：把现有 ``services / strategies / fetchers`` 封装为**只读**工具。

统一返回**信封**（绝不抛异常给 Agent，失败也返回结构化结果）：
    ok :  {"ok": True,  "data": {...}, "meta": {"source","asof","stale","ts"}}
    fail:  {"ok": False, "error": "...", "meta": {"source","asof","stale","ts"}}

所有数字都来自真实数据（eastmoney / akshare / 本地 numpy 计算），供 LLM 引用；
**禁止 LLM 自行计算或臆造**（见 prompts.SYSTEM_PROMPT 铁律 1）。

本模块只读、复用主系统，不修改任何现有模块。每个 ``*_impl`` 是不依赖 langchain 的纯函数，
方便在无 LLM 的 PoC 里直接调用做 grounding 校验；带 ``@tool`` 的版本供 langchain Agent 使用。
"""
import math
import time
from datetime import date

from .. import services, strategies, fetchers

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover - langchain 缺失时退化为普通函数（不影响主系统）
    def tool(fn=None, **_kw):
        if fn is None:
            return lambda f: f
        return fn


# ----------------------------- envelope helpers -----------------------------
def _ts() -> int:
    return int(time.time())


def _ok(data, source: str, asof=None, stale: bool = False) -> dict:
    return {"ok": True, "data": data,
            "meta": {"source": source, "asof": asof, "stale": stale, "ts": _ts()}}


def _err(msg, source: str = "unknown") -> dict:
    return {"ok": False, "error": str(msg),
            "meta": {"source": source, "asof": None, "stale": True, "ts": _ts()}}


def _clean(o):
    """递归把 NaN / ±Inf 转成 None，保证 JSON 安全。"""
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


# ----------------------------- impl (pure, no langchain) -----------------------------
def analyze_stock_impl(code: str, days: int = 300) -> dict:
    """单票全量技术分析（指标/信号/形态/筹码）。"""
    try:
        res = services.analyze(str(code), days=days)
        if res.get("error"):
            return _err(res["error"], source="eastmoney")
        dates = res.get("dates") or []
        # 只回传“决策需要”的字段，避免超大序列撑爆 prompt（数值仍全部来自真实计算）
        slim = {
            "code": res.get("code"),
            "name": res.get("name"),
            "basic": res.get("basic"),
            "latest": res.get("latest"),                 # DIF/DEA/MACD/K/D/J
            "signals": res.get("signals"),               # 买卖研判 + 各指标信号
            "patterns": res.get("patterns"),             # 最新K线形态
            "chip_stats": (res.get("chip") or {}).get("stats"),
            "bars": res.get("bars"),
            "recent_dates": dates[-5:],
        }
        return _ok(_clean(slim), source="eastmoney+calc", asof=(dates[-1] if dates else None))
    except Exception as e:  # noqa
        return _err(e, source="eastmoney+calc")


def get_quote_impl(code: str) -> dict:
    """单票实时快照（现价/涨跌幅/PE/PB/换手/市值/行业）。"""
    try:
        info = services.stock_basic(str(code))
        return _ok(_clean(info), source="eastmoney", asof=str(date.today()))
    except Exception as e:  # noqa
        return _err(e, source="eastmoney")


def backtest_strategy_impl(strategy_key: str, code: str, hold_days: int = 5, days: int = 500) -> dict:
    """单票 + 单策略的历史回测（胜率/平均收益/最大盈亏）。"""
    try:
        df = services.get_kline(str(code), days=days)
        if len(df) == 0:
            return _err(f"无法获取 {code} 的K线（可能被限流）", source="eastmoney")
        res = strategies.backtest(strategy_key, df, hold_days=hold_days)
        if res.get("error"):
            return _err(res["error"], source="calc")
        asof = str(df["date"].iloc[-1]) if "date" in df.columns and len(df) else None
        return _ok(_clean(res), source="eastmoney+calc", asof=asof)
    except Exception as e:  # noqa
        return _err(e, source="calc")


def screen_fundamental_impl(pe_max=None, pb_max=None, pct_min=None, turnover_min=None,
                            mv_min_yi=None, industry=None, limit: int = 50) -> dict:
    """基本面/行情筛选候选池。"""
    try:
        res = services.fundamental_screen(pe_max=pe_max, pb_max=pb_max, pct_min=pct_min,
                                          turnover_min=turnover_min, mv_min_yi=mv_min_yi,
                                          industry=industry, limit=limit)
        if res.get("error"):
            return _err(res["error"], source="eastmoney")
        return _ok(_clean(res), source="eastmoney", asof=str(date.today()))
    except Exception as e:  # noqa
        return _err(e, source="eastmoney")


def run_strategy_impl(strategy_key: str, codes=None, limit: int = 60) -> dict:
    """扫描单个内置策略当前命中的股票。"""
    try:
        res = services.technical_screen(strategy_key, codes=codes, limit=limit)
        if res.get("error"):
            return _err(res["error"], source="eastmoney+calc")
        return _ok(_clean(res), source="eastmoney+calc")
    except Exception as e:  # noqa
        return _err(e, source="calc")


def scan_signals_impl(codes=None, limit: int = 40) -> dict:
    """买卖信号扫描打分。"""
    try:
        res = services.signal_scan(codes=codes, limit=limit)
        return _ok(_clean(res), source="eastmoney+calc")
    except Exception as e:  # noqa
        return _err(e, source="calc")


def market_overview_impl() -> dict:
    """大盘概览（涨跌家数/涨跌停/涨幅榜）。"""
    try:
        res = services.market_overview()
        if res.get("error"):
            return _err(res["error"], source="eastmoney")
        return _ok(_clean(res), source="eastmoney", asof=str(date.today()))
    except Exception as e:  # noqa
        return _err(e, source="eastmoney")


def get_universe_impl() -> dict:
    """核心自选池（约 40 只流动性好的票）。"""
    try:
        return _ok(_clean({"rows": services.universe_list()}), source="eastmoney")
    except Exception as e:  # noqa
        return _err(e, source="eastmoney")


def get_feed_impl(key: str) -> dict:
    """每日数据（龙虎榜/资金流/千股千评等）。"""
    try:
        res = fetchers.fetch_feed(key)
        slim = {
            "key": res.get("key"), "name": res.get("name"),
            "columns": res.get("columns"), "rows": res.get("rows"),
            "data": (res.get("data") or [])[:100],
            "stale": res.get("stale"), "error": res.get("error"),
        }
        return _ok(_clean(slim), source="akshare", stale=bool(res.get("stale")))
    except Exception as e:  # noqa
        return _err(e, source="akshare")


# ----------------------------- langchain @tool wrappers -----------------------------
@tool
def analyze_stock(code: str, days: int = 300) -> dict:
    """对单只 A 股做全量技术分析（技术指标/买卖信号/K线形态/筹码分布），返回结构化数据与最新指标值。code 为 6 位股票代码，如 600000。"""
    return analyze_stock_impl(code, days)


@tool
def get_quote(code: str) -> dict:
    """获取单只股票实时快照（现价/涨跌幅/PE/PB/换手率/市值/行业）。code 为 6 位股票代码。"""
    return get_quote_impl(code)


@tool
def backtest_strategy(strategy_key: str, code: str, hold_days: int = 5) -> dict:
    """对指定内置策略在单只股票上做历史回测，返回胜率/平均收益/最大盈亏。strategy_key 可从 list_strategies 获取。"""
    return backtest_strategy_impl(strategy_key, code, hold_days)


@tool
def screen_fundamental(pe_max: float = None, pb_max: float = None, pct_min: float = None,
                       turnover_min: float = None, mv_min_yi: float = None,
                       industry: str = None, limit: int = 50) -> dict:
    """按基本面/行情过滤筛选候选池（市盈率/市净率/当日涨幅/换手率/流通市值(亿)/行业）。"""
    return screen_fundamental_impl(pe_max, pb_max, pct_min, turnover_min, mv_min_yi, industry, limit)


@tool
def run_strategy(strategy_key: str, limit: int = 60) -> dict:
    """扫描某个内置技术策略当前命中的股票（返回命中清单与命中原因）。"""
    return run_strategy_impl(strategy_key, None, limit)


@tool
def scan_signals(limit: int = 40) -> dict:
    """买卖信号扫描：对核心池打分并排序，返回买入/卖出信号清单。"""
    return scan_signals_impl(None, limit)


@tool
def market_overview() -> dict:
    """大盘概览：涨跌家数、涨跌停家数、涨幅榜前十。"""
    return market_overview_impl()


@tool
def get_universe() -> dict:
    """返回系统核心自选池（约 40 只流动性好的股票及其实时快照）。"""
    return get_universe_impl()


@tool
def get_feed(key: str) -> dict:
    """获取每日数据（如 dragon_tiger 龙虎榜 / industry_fund_flow 行业资金流 / comment 千股千评等）。"""
    return get_feed_impl(key)


# Phase 0 单票 PoC 用到的 3 个核心工具；后续可扩充为上面全部
CORE_TOOLS = [analyze_stock, get_quote, backtest_strategy]
ALL_TOOLS = [analyze_stock, get_quote, backtest_strategy, screen_fundamental,
             run_strategy, scan_signals, market_overview, get_universe, get_feed]

__all__ = ["analyze_stock", "get_quote", "backtest_strategy", "screen_fundamental",
           "run_strategy", "scan_signals", "market_overview", "get_universe", "get_feed",
           "CORE_TOOLS", "ALL_TOOLS",
           "analyze_stock_impl", "get_quote_impl", "backtest_strategy_impl"]
