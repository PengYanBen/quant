"""统一时间与时区工具（增量12.1 P1-01）。

目标（对齐任务书 §4）：
- 统一使用 Asia/Shanghai 作为业务时区（交易日 / 收盘 / 事件时间判断）；
- 所有事件时间采用带时区 ISO 8601（offset-aware）；
- 内部比较一律用 aware Timestamp；naive 视为 Asia/Shanghai（**不依赖系统本地时区**）；
- 禁止 naive / aware 混用比较；禁止用系统本地时区做隐含假设；
- 缺失时间字段返回 None，**不得用默认时间伪造真实语义**。

说明：naive 时间戳统一按业务时区 Asia/Shanghai 解释（而非系统本地时区），
因此同一输入在任何机器/任何系统时区下得到相同的判定结果（P1-01 #4 / 测试 #16）。
"""
from __future__ import annotations

import datetime as _dt

try:  # pragma: no cover - 环境通常都有 zoneinfo
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

BUSINESS_TZ = "Asia/Shanghai"


def _tz():
    if ZoneInfo is not None:
        return ZoneInfo(BUSINESS_TZ)
    return None  # pragma: no cover


def now() -> _dt.datetime:
    """当前时间（Asia/Shanghai，aware）。"""
    tz = _tz()
    if tz is not None:
        return _dt.datetime.now(tz)
    return _dt.datetime.now().astimezone()  # pragma: no cover - fallback


def now_iso(timespec: str = "seconds") -> str:
    """当前时间 ISO 8601（带 +08:00 偏移）。"""
    return now().isoformat(timespec=timespec)


def today_str() -> str:
    """业务时区（Asia/Shanghai）当天日期 YYYY-MM-DD。"""
    return now().strftime("%Y-%m-%d")


def to_aware(x):
    """解析为 Asia/Shanghai 的 aware ``pandas.Timestamp``；无法解析返回 ``None``。

    - ``None`` / 空串 → ``None``（不伪造）；
    - naive 时间戳 → 按 Asia/Shanghai 本地化（不使用系统本地时区）；
    - aware 时间戳 → 转换到 Asia/Shanghai（保留真实瞬时）。
    """
    if x is None or (isinstance(x, str) and x.strip() == ""):
        return None
    try:
        import pandas as pd
    except Exception:  # pragma: no cover
        pd = None
    try:
        if pd is not None:
            ts = pd.Timestamp(x)
            if ts is pd.NaT:
                return None
            try:
                if pd.isna(ts):
                    return None
            except Exception:
                pass
            if ts.tzinfo is None:
                return ts.tz_localize(BUSINESS_TZ)
            return ts.tz_convert(BUSINESS_TZ)
    except Exception:
        return None
    # 标准库兜底（无 pandas 的环境）
    try:  # pragma: no cover
        dt = x if isinstance(x, _dt.datetime) else _dt.datetime.fromisoformat(str(x))
        tz = _tz()
        if dt.tzinfo is None and tz is not None:
            dt = dt.replace(tzinfo=tz)
        return dt.astimezone(tz) if tz is not None else dt
    except Exception:  # pragma: no cover
        return None


def normalize_iso(x):
    """把任意时间输入规范化为 Asia/Shanghai aware ISO 字符串；不可解析返回 None。"""
    ts = to_aware(x)
    if ts is None:
        return None
    try:
        return ts.isoformat()
    except Exception:  # pragma: no cover
        return None


def to_date_str(x):
    """把任意时间输入取业务时区日历日期 YYYY-MM-DD；不可解析返回 None。"""
    ts = to_aware(x)
    if ts is None:
        return None
    try:
        return ts.strftime("%Y-%m-%d")
    except Exception:  # pragma: no cover
        return None
