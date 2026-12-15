"""A股交易日历（Multi-Horizon Point-in-Time）。

目标：把「某个基准交易日之后的第 N 个交易日」算准（跨周末 / 法定节假日 / 停市）。

数据来源优先级：
  1. akshare `tool_trade_date_hist_sina` 官方交易日序列（含节假日，最权威）；
  2. 取不到时退化为「工作日」近似（source=fallback_weekday），并在结果里如实标注 source，
     提醒调用方该日历不含法定节假日，属于降级。

所有对外接口统一使用 ``YYYY-MM-DD`` 字符串（内部转 pandas.Timestamp 比较）。
测试可通过 ``set_calendar_for_test`` 注入确定性的交易日列表，避免依赖网络。
"""
from __future__ import annotations

import bisect
import threading
import datetime as _dt

import pandas as pd

_LOCK = threading.RLock()
_CACHE = {"days": None, "source": None}

# 节假日兜底（仅当 akshare 完全不可用时用于粗略近似；不追求完整，且会显式标注 fallback）
# 这里保持为空：fallback 仅按工作日近似。akshare 可用时以官方日历为准。


def _fetch_akshare_days():
    """从 akshare 获取官方交易日列表（升序 YYYY-MM-DD）。失败返回 []。"""
    try:
        import akshare as ak
        df = ak.tool_trade_date_hist_sina()
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        days = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in df[col].tolist()})
        return days
    except Exception:
        return []


def _fallback_weekday_days():
    """从 2010-01-01 到 今天+400 天，所有周一~周五（不含节假日）。"""
    today = _dt.date.today()
    start = _dt.date(2010, 1, 1)
    end = today + _dt.timedelta(days=400)
    out = []
    d = start
    one = _dt.timedelta(days=1)
    while d <= end:
        if d.weekday() < 5:
            out.append(d.strftime("%Y-%m-%d"))
        d += one
    return out


def _ensure_loaded():
    with _LOCK:
        if _CACHE["days"] is not None:
            return _CACHE
        days = _fetch_akshare_days()
        source = "akshare_sina"
        if not days:
            days = _fallback_weekday_days()
            source = "fallback_weekday"
        _CACHE["days"] = days
        _CACHE["source"] = source
        return _CACHE


def set_calendar_for_test(days, source="test"):
    """测试注入：设置确定性交易日列表（升序 YYYY-MM-DD）。"""
    with _LOCK:
        ds = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in days})
        _CACHE["days"] = ds
        _CACHE["source"] = source


def _reset_for_test():
    with _LOCK:
        _CACHE["days"] = None
        _CACHE["source"] = None


def calendar_source() -> str:
    return _ensure_loaded()["source"]


def _days():
    return _ensure_loaded()["days"]


def is_trading_day(d) -> bool:
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s)
    return i < len(ds) and ds[i] == s


def nearest_trading_day(d, prefer="prev"):
    """返回 <=d 的最近交易日（prefer=prev）或 >=d 的最近交易日（prefer=next）。"""
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s)
    if i < len(ds) and ds[i] == s:
        return s
    if prefer == "next":
        return ds[i] if i < len(ds) else None
    return ds[i - 1] if i > 0 else None


def next_trading_day(d, n=1):
    """返回 d 之后第 n 个交易日（d 本身不计入）。若 d 非交易日，则先取 d 之后的第一个交易日再数。"""
    if n < 0:
        return prev_trading_day(d, -n)
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_right(ds, s)  # 第一个 > d 的交易日索引
    j = i + (n - 1)
    if j < 0 or j >= len(ds):
        return None
    return ds[j]


def prev_trading_day(d, n=1):
    """返回 d 之前第 n 个交易日（d 本身不计入）。"""
    if n < 0:
        return next_trading_day(d, -n)
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s) - 1  # 第一个 < d 的交易日索引
    j = i - (n - 1)
    if j < 0 or j >= len(ds):
        return None
    return ds[j]


def trading_days_between(start, end):
    """闭区间 [start, end] 内的交易日列表。"""
    ds = _days()
    a = pd.Timestamp(start).strftime("%Y-%m-%d")
    b = pd.Timestamp(end).strftime("%Y-%m-%d")
    lo = bisect.bisect_left(ds, a)
    hi = bisect.bisect_right(ds, b)
    return ds[lo:hi]


def count_trading_days(start, end):
    return len(trading_days_between(start, end))
