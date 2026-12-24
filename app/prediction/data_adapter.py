"""预测专用数据适配器：严格读取 + 校验历史行情（P1-01 / P1-02）。

复用 services.get_kline（东财 push2his，前复权）；读取其 attrs 元数据记录来源/复权/新鲜度。
严格模式：严重异常（非正价格、OHLC 关系错误、非有限值/NaN、负量额、复权口径不符、数据陈旧）
一律 ok=False 拒绝预测并给出原因；不自动"修复"价格关系（避免掩盖坏数据）。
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


def load_history(code: str, days: int | None = None, strict: bool = True, check_fresh: bool = True, source: str = "auto", start: str | None = None, end: str | None = None):
    """读取并校验单只股票历史日线。

    返回 (df, DataQuality)。df 为按日期升序、去重、数值化的 DataFrame；
    只要存在致命问题（issues 非空），DataQuality.ok=False 且含 reason，调用方不得进入模型。
    strict 参数保留以兼容调用；无论 strict 与否，致命问题都会导致 ok=False（不进入模型）。
    """
    code = str(code).strip()
    days = int(days or config.PREDICTION_HISTORY_DAYS)
    q = DataQuality(code=code, ok=False, source="unknown", adjust="unknown")

    try:
        if source == "baostock":
            # Increment 18：可选 Baostock 数据源（qfq）。缺库/不可用抛错->本函数 fail-closed，不影响默认 AkShare 路径。
            from .research import baostock_source as _bs
            import datetime as _dt
            _start = start or "2015-01-01"
            _end = end or _dt.date.today().strftime("%Y-%m-%d")
            df = _bs.fetch_kline(code, _start, _end, "qfq")
        else:
            df = services.get_kline(code, days=days, period="daily", adjust="qfq")
    except Exception as e:  # noqa
        q.issues.append("获取K线异常: %s" % type(e).__name__)
        q.reason = "获取K线失败: %s" % e
        return None, q

    if df is None or len(df) == 0:
        q.issues.append("无K线数据")
        q.reason = "无K线数据（可能代码错误或上游限流）"
        return None, q

    # ---- 记录来源/复权/新鲜度元数据（P1-02）----
    meta = dict(getattr(df, "attrs", {}) or {})
    q.source = str(meta.get("source") or "unknown")
    q.adjust = str(meta.get("adjust") or "unknown")
    q.is_fallback = bool(meta.get("is_fallback", False))
    q.cache_age_seconds = meta.get("cache_age_seconds")
    q.data_asof = meta.get("data_asof")

    df = df.copy()

    # 必要列
    missing = [c for c in (_OHLC + ["volume"]) if c not in df.columns]
    if missing:
        q.issues.append("缺少必要列: %s" % ",".join(missing))
        q.reason = "K线字段缺失"
        return df, q

    # 日期处理：解析/排序/去重（可自动修复 -> 仅告警）
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_date = int(df["date"].isna().sum())
    if bad_date:
        q.warnings.append("非法日期行 %d 已剔除" % bad_date)
        df = df[df["date"].notna()]
    df = df.sort_values("date")
    before = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last")
    if len(df) < before:
        q.warnings.append("重复日期 %d 行已去重(keep=last)" % (before - len(df)))
    df = df.reset_index(drop=True)

    # 数值化（只处理实际存在的列，避免缺列/回退数据源时 KeyError）
    num_cols = [x for x in (_OHLC + ["volume", "amount", "turnover", "pct_chg"]) if x in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- 致命异常（issues，硬失败）----
    finite_cols = ["open", "high", "low", "close", "volume"] + (["amount"] if "amount" in df.columns else [])
    for c in finite_cols:
        if c in df.columns:
            arr = df[c].to_numpy(dtype=float)
            n_bad = int((~np.isfinite(arr)).sum())
            if n_bad:
                q.issues.append("列 %s 含非有限值(inf/NaN) %d 处" % (c, n_bad))

    nonpos = int((df[_OHLC] <= 0).any(axis=1).sum())
    if nonpos:
        q.issues.append("存在非正价格 %d 行" % nonpos)

    if "volume" in df.columns:
        negv = int((df["volume"] < 0).sum())
        if negv:
            q.issues.append("存在负成交量 %d 行" % negv)
    if "amount" in df.columns:
        nega = int((df["amount"] < 0).sum())
        if nega:
            q.issues.append("存在负成交额 %d 行" % nega)

    if not df[_OHLC].isna().any().any():
        hi_ok = df["high"] + 1e-9 >= df[_OHLC].max(axis=1)
        lo_ok = df["low"] - 1e-9 <= df[_OHLC].min(axis=1)
        bad_ohlc = int((~hi_ok | ~lo_ok).sum())
        if bad_ohlc:
            q.issues.append("OHLC 关系错误 %d 行(high<max(o,c) 或 low>min(o,c))" % bad_ohlc)

    # ---- 复权口径 / 来源（P1-01 硬门禁 fail-closed）----
    # 严格模式下：来源必须在白名单、复权必须确认为前复权、回退源一律拒绝；
    # 不再把 fallback / unknown 降级为 warning —— 否则未复权回退数据会污染预测。
    if config.PREDICTION_REQUIRE_QFQ:
        # 白名单为「能提供前复权(qfq)」的可信源：东财为主，腾讯 qfq 为可信兜底（东财不可达时）。
        # 未复权(none)/未知(unknown)源一律拒绝；仅「非白名单来源」的回退才拒绝。
        _allowed_sources = {"eastmoney", "tencent", "baostock", "tushare"}
        adj = str(q.adjust).lower()
        if q.source in (None, "", "unknown"):
            q.issues.append("行情来源未知(source=unknown)，严格模式拒绝预测")
        elif q.source not in _allowed_sources:
            q.issues.append("行情来源非前复权白名单(%s)，严格模式拒绝预测" % q.source)
        if adj in ("", "none", "unknown", "none"):
            q.issues.append("复权方式未确认/非前复权(%s)，严格模式拒绝预测" % q.adjust)
        elif adj != "qfq":
            q.issues.append("复权方式非前复权(%s)，严格模式拒绝预测" % q.adjust)
        if q.is_fallback and q.source not in _allowed_sources:
            q.issues.append("行情来自非可信回退源(%s)，严格模式拒绝预测" % q.source)
        elif q.is_fallback and q.source in _allowed_sources:
            q.warnings.append("行情来自可信前复权回退源(%s qfq)，已放行" % q.source)

    # ---- 数据新鲜度（P1-02）----
    if check_fresh and config.PREDICTION_MAX_STALE_DAYS and config.PREDICTION_MAX_STALE_DAYS > 0:
        asof = q.data_asof
        if not asof and q.source != "unknown":
            try:
                asof = _to_date_str(df["date"].iloc[-1])
            except Exception:
                asof = None
        if asof:
            try:
                stale = (pd.Timestamp.now(tz="Asia/Shanghai").normalize().tz_localize(None) - pd.Timestamp(asof)).days
                if stale > config.PREDICTION_MAX_STALE_DAYS:
                    q.issues.append("行情数据陈旧：data_asof=%s，距今 %d 天 > 上限 %d 天"
                                    % (asof, stale, config.PREDICTION_MAX_STALE_DAYS))
            except Exception:
                pass
        else:
            q.warnings.append("无法确认数据新鲜度(data_asof 缺失)")

    # 极端收益提示（疑似未复权除权跳变）
    if not df[_OHLC].isna().any().any():
        ret = df["close"].pct_change()
        extreme = int((ret.abs() > 0.25).sum())
        if extreme:
            q.warnings.append("检测到 |日收益|>25%% 的极端跳变 %d 处（警惕复权口径）" % extreme)

    # 去除残留 NaN OHLC 行后统计
    df = df.dropna(subset=_OHLC).reset_index(drop=True)
    q.n_days = int(len(df))
    if q.n_days:
        q.date_min = _to_date_str(df["date"].iloc[0])
        q.date_max = _to_date_str(df["date"].iloc[-1])

    if q.n_days < config.PREDICTION_MIN_HISTORY:
        q.issues.append("历史样本不足：%d < 下限 %d" % (q.n_days, config.PREDICTION_MIN_HISTORY))

    if q.issues:
        q.ok = False
        q.reason = "；".join(q.issues)
    else:
        q.ok = True
    return df, q
