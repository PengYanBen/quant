"""预测专用数据适配器：严格读取 + 校验历史行情。

复用 services.get_kline（东财 push2his，qfq 前复权），不重写行情获取。
严格记录数据来源与复权方式；无法确认数据质量时拒绝预测并给出明确原因。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import services
from . import config
from .schemas import DataQuality

_OHLC = ["open", "high", "low", "close"]


def _to_date_str(x) -> str:
    try:
        return pd.Timestamp(x).strftime("%Y-%m-%d")
    except Exception:
        return str(x)


def load_history(code: str, days: int | None = None, strict: bool = True):
    """读取并校验单只股票历史日线。

    返回 (df, DataQuality)。df 为按日期升序、去重、数值化的干净 DataFrame；
    若不可用，df 可能为 None，DataQuality.ok=False 且含 reason。
    """
    code = str(code).strip()
    days = int(days or config.PREDICTION_HISTORY_DAYS)
    q = DataQuality(code=code, ok=False, source="eastmoney", adjust="qfq")

    try:
        df = services.get_kline(code, days=days, period="daily", adjust="qfq")
    except Exception as e:  # noqa
        q.issues.append("获取K线异常: %s" % type(e).__name__)
        q.reason = "获取K线失败: %s" % e
        return None, q

    if df is None or len(df) == 0:
        q.issues.append("无K线数据")
        q.reason = "无K线数据（可能代码错误或上游限流）"
        return None, q

    df = df.copy()
    # 必要列
    missing = [c for c in (_OHLC + ["volume"]) if c not in df.columns]
    if missing:
        q.issues.append("缺少必要列: %s" % ",".join(missing))
        q.reason = "K线字段缺失"
        return None, q

    # 日期处理：解析/排序/去重
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_date = int(df["date"].isna().sum())
    if bad_date:
        q.warnings.append("非法日期行 %d 已剔除" % bad_date)
        df = df[df["date"].notna()]
    df = df.dropna(subset=["date"]).sort_values("date")
    before = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last")
    if len(df) < before:
        q.warnings.append("重复日期 %d 行已去重" % (before - len(df)))

    # 数值化（只处理实际存在的列，避免缺列/回退数据源时 KeyError）
    for c in [x for x in (_OHLC + ["volume", "amount", "turnover", "pct_chg"]) if x in df.columns]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 缺失值
    nan_rows = int(df[_OHLC].isna().any(axis=1).sum())
    if nan_rows:
        q.warnings.append("OHLC 含缺失值行 %d 已剔除" % nan_rows)
        df = df.dropna(subset=_OHLC)
    if len(df) == 0:
        q.issues.append("有效数据为 0")
        q.reason = "有效数据为 0"
        return None, q

    # OHLC 关系检查：high >= max(open,close), low <= min(open,close), high>=low
    hi_ok = df["high"] + 1e-9 >= df[_OHLC].max(axis=1)
    lo_ok = df["low"] - 1e-9 <= df[_OHLC].min(axis=1)
    bad_ohlc = int((~hi_ok | ~lo_ok).sum())
    if bad_ohlc:
        q.warnings.append("OHLC 关系异常 %d 行（high<max 或 low>min）" % bad_ohlc)

    # 价格需为正
    nonpos = int((df[_OHLC] <= 0).any(axis=1).sum())
    if nonpos:
        q.issues.append("存在非正价格 %d 行" % nonpos)

    # 极端收益（疑似未复权的除权跳变）：|日收益| > 25%
    df = df.reset_index(drop=True)
    ret = df["close"].pct_change()
    extreme = int((ret.abs() > 0.25).sum())
    if extreme:
        q.warnings.append("检测到 |日收益|>25%% 的极端跳变 %d 处（需警惕复权口径）" % extreme)

    df = df.reset_index(drop=True)
    q.ok = True
    q.n_days = int(len(df))
    q.date_min = _to_date_str(df["date"].iloc[0])
    q.date_max = _to_date_str(df["date"].iloc[-1])

    # 样本不足判定
    if len(df) < config.PREDICTION_MIN_HISTORY:
        q.ok = False
        q.reason = "历史样本不足：%d < 下限 %d" % (len(df), config.PREDICTION_MIN_HISTORY)

    if strict and not q.ok:
        return df, q
    return df, q
