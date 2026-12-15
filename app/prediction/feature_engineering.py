"""预测特征工程（严格无未来信息泄漏）。

所有特征只使用「当前及以前」的数据（因果滚动）；标签使用 t+1 的未来价格，
仅在训练/回测时构造，预测时不使用。
复用现有 indicators 之外，这里补齐预测专用特征（波动/量能/价格结构）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# R5-P2-02：特征 schema 版本（改特征公式/列语义时递增，纳入模型指纹）
FEATURE_SCHEMA_VERSION = "v2"

FEATURE_COLUMNS = [
    "ret1", "logret", "ma5", "ma10", "ma20", "ma60", "ema12", "ema26",
    "rsi14", "macd_dif", "macd_dea", "macd_hist", "kdj_k", "kdj_d", "kdj_j",
    "boll_width", "atr14", "vol20", "vol_ratio", "amount_chg",
    "upper_shadow", "lower_shadow", "body", "gap", "pct_chg",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).rolling(n).mean()
    dn = (-delta.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - pc).abs(),
        (df["low"] - pc).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def build_features(df: pd.DataFrame, include_math=None) -> pd.DataFrame:
    """构造特征矩阵，index 与 df 对齐（升序）。全部因果，无未来泄漏。"""
    d = df.copy().reset_index(drop=True)
    o, h, l, c, v = (d["open"], d["high"], d["low"], d["close"], d["volume"])
    f = pd.DataFrame(index=d.index)

    f["ret1"] = c.pct_change()
    f["logret"] = np.log(c / c.shift(1))
    for n in (5, 10, 20, 60):
        f["ma%d" % n] = c.rolling(n).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    f["ema12"] = ema12
    f["ema26"] = ema26
    f["rsi14"] = _rsi(c, 14)
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    f["macd_dif"] = dif
    f["macd_dea"] = dea
    f["macd_hist"] = 2 * (dif - dea)
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    rsv = (c - low14) / (high14 - low14).replace(0, np.nan) * 100
    k = rsv.ewm(com=2, adjust=False).mean()
    dd = k.ewm(com=2, adjust=False).mean()
    f["kdj_k"] = k
    f["kdj_d"] = dd
    f["kdj_j"] = 3 * k - 2 * dd
    mid = c.rolling(20).mean()
    std = c.rolling(20).std()
    f["boll_width"] = (4 * std) / mid.replace(0, np.nan)
    f["atr14"] = _atr(d, 14)
    f["vol20"] = f["logret"].rolling(20).std()
    f["vol_ratio"] = v / v.rolling(5).mean().replace(0, np.nan)
    if "amount" in d.columns:
        f["amount_chg"] = pd.to_numeric(d["amount"], errors="coerce").pct_change()
    else:
        f["amount_chg"] = np.nan
    prev_close = c.shift(1)
    f["upper_shadow"] = (h - np.maximum(o, c)) / c.replace(0, np.nan)
    f["lower_shadow"] = (np.minimum(o, c) - l) / c.replace(0, np.nan)
    f["body"] = (c - o) / o.replace(0, np.nan)
    f["gap"] = (o - prev_close) / prev_close.replace(0, np.nan)
    f["pct_chg"] = pd.to_numeric(d.get("pct_chg", pd.Series(np.nan, index=d.index)),
                                 errors="coerce")
    # P2-01：可选注入「因果滚动数学特征」(ARIMA/GARCH/EGARCH/HMM)，默认关闭
    if include_math is None:
        try:
            from . import config as _pcfg
            include_math = bool(getattr(_pcfg, "PREDICTION_USE_MATH_FEATURES", False))
        except Exception:
            include_math = False
    if include_math:
        try:
            from .models import math_features as _mf
            _step, _win = 20, 250
            try:
                from . import config as _pcfg2
                _step = int(getattr(_pcfg2, "PREDICTION_MATH_STEP", 20))
                _win = int(getattr(_pcfg2, "PREDICTION_MATH_WINDOW", 250))
            except Exception:
                pass
            _mathdf = _mf.build_math_features(df, step=_step, window=_win)
            return pd.concat([f[FEATURE_COLUMNS], _mathdf], axis=1)
        except Exception:
            pass
    return f[FEATURE_COLUMNS]


def build_labels(df: pd.DataFrame) -> pd.DataFrame:
    """训练/回测标签：t+1 的 log(high/close), log(low/close), log(close/close)。

    与 build_features 同 index；最后一行标签为 NaN（无次日）。
    仅用于训练/评估，预测时不使用（避免未来泄漏）。
    """
    d = df.reset_index(drop=True)
    c = d["close"]
    y = pd.DataFrame(index=d.index)
    y["y_high"] = np.log(d["high"].shift(-1) / c)
    y["y_low"] = np.log(d["low"].shift(-1) / c)
    y["y_close"] = np.log(d["close"].shift(-1) / c)
    return y



def feature_columns(include_math=None):
    """返回当前特征列（开启数学特征时追加 MATH_FEATURE_COLUMNS）。"""
    cols = list(FEATURE_COLUMNS)
    if include_math is None:
        try:
            from . import config as _pcfg
            include_math = bool(getattr(_pcfg, "PREDICTION_USE_MATH_FEATURES", False))
        except Exception:
            include_math = False
    if include_math:
        try:
            from .models import math_features as _mf
            cols += list(_mf.MATH_FEATURE_COLUMNS)
        except Exception:
            pass
    return cols
