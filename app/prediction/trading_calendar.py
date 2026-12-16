"""A股交易日历（Multi-Horizon Point-in-Time）。

目标：把「某个基准交易日之后的第 N 个交易日」算准（跨周末 / 法定节假日 / 停市）。

数据来源优先级（P1-01 修复）：
  1. akshare `calendar_trade_date_hist_sina`（当前正式名称，含节假日，最权威）；
  2. 兼容旧版本名 `tool_trade_date_hist_sina`（若仍存在）；
  3. 都不可用时退化为「工作日」近似（source=fallback_weekday），**并标记为不可信**，
     严格历史模拟（严格 PIT）必须因日历非权威而拒绝（见 multi_horizon.validate_pit_eligibility）。

元数据：暴露 `calendar_info()`（source / version / coverage_start / coverage_end / authoritative /
coverage_sufficient_until），供预测快照落库与严格资格判定使用。

所有对外接口统一使用 ``YYYY-MM-DD`` 字符串。测试可用 ``set_calendar_for_test`` 注入确定性日历。
"""
from __future__ import annotations

import bisect
import threading
import datetime as _dt

import pandas as pd

_LOCK = threading.RLock()
_CACHE = {
    "days": None,
    "source": None,          # akshare_sina | akshare_sina_legacy | fallback_weekday | test
    "version": None,         # akshare 版本或函数名
    "coverage_start": None,
    "coverage_end": None,
    "fetched_at": None,       # 真实抓取时间（ISO）；未知=None（不得用 created/当前时间伪造）
}

_AUTHORITATIVE_SOURCES = {"akshare_sina", "akshare_sina_legacy", "test"}
_CALENDAR_FUNCS = ("calendar_trade_date_hist_sina", "tool_trade_date_hist_sina")


def _akshare_version():
    try:
        import akshare as ak
        return getattr(ak, "__version__", "?")
    except Exception:
        return "?"


def _fetch_akshare_days():
    """尝试 akshare 官方交易日历（新名优先，兼容旧名）。返回 (days, source_name) 或 ([], None)。"""
    try:
        import akshare as ak
    except Exception:
        return [], None
    for fn_name in _CALENDAR_FUNCS:
        fn = getattr(ak, fn_name, None)
        if fn is None:
            continue
        try:
            df = fn()
            col = "trade_date" if "trade_date" in df.columns else df.columns[0]
            days = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in df[col].tolist()})
            if len(days) >= 100:  # 基本合理性校验
                src = "akshare_sina" if fn_name == "calendar_trade_date_hist_sina" else "akshare_sina_legacy"
                return days, src
        except Exception:
            continue
    return [], None


def _fallback_weekday_days():
    """2010-01-01 至 今天+400 天，周一~周五（不含节假日）。"""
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


def _set_cache(days, source, version=None, fetched_at=None):
    ds = sorted(set(days))
    _CACHE["days"] = ds
    _CACHE["source"] = source
    _CACHE["version"] = version
    _CACHE["coverage_start"] = ds[0] if ds else None
    _CACHE["coverage_end"] = ds[-1] if ds else None
    _CACHE["fetched_at"] = fetched_at


def _ensure_loaded():
    with _LOCK:
        if _CACHE["days"] is not None:
            return _CACHE
        days, src = _fetch_akshare_days()
        if days:
            # 真实抓取时间 = 本次真正拉取到 akshare 日历时的时间（不伪造）
            _set_cache(days, src, _akshare_version(), fetched_at=_dt.datetime.now().isoformat(timespec="seconds"))
        else:
            # 工作日近似为回退源，无真实抓取时间 → None
            _set_cache(_fallback_weekday_days(), "fallback_weekday", None, fetched_at=None)
        return _CACHE


def set_calendar_for_test(days, source="test", fetched_at=None, version="test"):
    """测试注入：设置确定性交易日列表（升序 YYYY-MM-DD）。可注入 fetched_at 以测试可获得性。"""
    with _LOCK:
        _set_cache([pd.Timestamp(x).strftime("%Y-%m-%d") for x in days], source, version, fetched_at=fetched_at)


def _reset_for_test():
    with _LOCK:
        for k in list(_CACHE):
            _CACHE[k] = None


def calendar_source() -> str:
    return _ensure_loaded()["source"]


def is_authoritative() -> bool:
    """日历是否来自权威来源（akshare 官方 或 测试注入）。fallback_weekday 视为不可信。"""
    return _ensure_loaded()["source"] in _AUTHORITATIVE_SOURCES


def _calendar_content_hash(days) -> str:
    import json as _j
    import hashlib as _hl
    return _hl.sha256(_j.dumps(sorted(days), separators=(",", ":")).encode("utf-8")).hexdigest()


def all_trading_days() -> list:
    """返回当前日历全部交易日（升序），供不可变落库/重建。"""
    return list(_ensure_loaded()["days"] or [])


def calendar_info() -> dict:
    """Gate C P1-05：返回含内容 hash / calendar_version_id 的日历身份；未知抓取时间置 None。"""
    c = _ensure_loaded()
    days = c["days"] or []
    ch = _calendar_content_hash(days)
    return {
        "source": c["source"],
        "version": c["version"],
        "source_version": c["version"] or c["source"],
        "coverage_start": c["coverage_start"],
        "coverage_end": c["coverage_end"],
        "authoritative": c["source"] in _AUTHORITATIVE_SOURCES,
        "content_hash": ch,
        "calendar_version_id": "cal-" + ch[:16],
        "fetched_at": c.get("fetched_at"),   # 真实抓取时间；未知=None
        "days": days,
    }


def coverage_covers(target_date) -> bool:
    """日历是否覆盖到 target_date（含）。"""
    c = _ensure_loaded()
    end = c["coverage_end"]
    if not end or target_date is None:
        return False
    return pd.Timestamp(target_date).strftime("%Y-%m-%d") <= end


def _days():
    return _ensure_loaded()["days"]


def is_trading_day(d) -> bool:
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s)
    return i < len(ds) and ds[i] == s


def nearest_trading_day(d, prefer="prev"):
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s)
    if i < len(ds) and ds[i] == s:
        return s
    if prefer == "next":
        return ds[i] if i < len(ds) else None
    return ds[i - 1] if i > 0 else None


def next_trading_day(d, n=1):
    """返回 d 之后第 n 个交易日（d 本身不计入）；d 非交易日则从其后的第一个交易日起数。"""
    if n < 0:
        return prev_trading_day(d, -n)
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_right(ds, s)
    j = i + (n - 1)
    if j < 0 or j >= len(ds):
        return None
    return ds[j]


def prev_trading_day(d, n=1):
    if n < 0:
        return next_trading_day(d, -n)
    ds = _days()
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s) - 1
    j = i - (n - 1)
    if j < 0 or j >= len(ds):
        return None
    return ds[j]


def trading_days_between(start, end):
    ds = _days()
    a = pd.Timestamp(start).strftime("%Y-%m-%d")
    b = pd.Timestamp(end).strftime("%Y-%m-%d")
    lo = bisect.bisect_left(ds, a)
    hi = bisect.bisect_right(ds, b)
    return ds[lo:hi]


def count_trading_days(start, end):
    return len(trading_days_between(start, end))


# ================= 增量11 P0-02：基于「显式历史日历 days」计算（不受全局当前日历影响） =================
def is_trading_day_in(days, d) -> bool:
    """在给定的交易日列表 days 内判断 d 是否为交易日。"""
    ds = sorted(days or [])
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    i = bisect.bisect_left(ds, s)
    return i < len(ds) and ds[i] == s


def next_trading_day_in(days, d, n=1):
    """在给定 days 内返回 d 之后第 n 个交易日（d 不计入）；越界返回 None。"""
    ds = sorted(days or [])
    if not ds:
        return None
    s = pd.Timestamp(d).strftime("%Y-%m-%d")
    if n < 0:
        i = bisect.bisect_left(ds, s) - 1
        j = i - (-n - 1)
    else:
        i = bisect.bisect_right(ds, s)
        j = i + (n - 1)
    if j < 0 or j >= len(ds):
        return None
    return ds[j]
