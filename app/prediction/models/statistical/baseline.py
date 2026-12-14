"""统计基准模型（第一版，纯 numpy/pandas，自包含）。

- statistical_mc：经验 OHLC 联合分布 bootstrap（Monte Carlo），产出 high/low/close 分位数
  与上涨/下跌/横盘概率。使用经验（非正态固定波动率）分布，保留日内高低的联合关系。
- atr_baseline：close=今收，high/low=今收±ATR14（简单波动基准）。
- naive：昨收不变。

附加：价格一致性（LOW<=CLOSE<=HIGH）与涨跌停修正；保留修正前/后两份结果。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ... import config
from ...schemas import PriceTarget

_QLEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)


def price_limit(code: str) -> float:
    c = str(code)
    if c.startswith(("300", "301", "688", "689")):
        return 0.20          # 创业板 / 科创板
    if c.startswith(("8", "4", "920")):
        return 0.30          # 北交所
    return 0.10              # 主板（ST 未知时按主板处理）


def _atr14(df: pd.DataFrame) -> float:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(14).mean().iloc[-1]
    return float(v) if pd.notna(v) else float((df["high"] - df["low"]).tail(14).mean())


def _quantile_targets(sims: dict, current_close: float, limit: float) -> dict:
    """对每个目标的模拟分布取分位数，并做涨跌停截断 + 一致性修正。"""
    lo_b, hi_b = current_close * (1 - limit), current_close * (1 + limit)
    raw = {}
    for tgt in ("high", "low", "close"):
        arr = np.clip(sims[tgt], lo_b, hi_b)
        q = {p: float(np.quantile(arr, p)) for p in _QLEVELS}
        raw[tgt] = q
    # 一致性修正：每分位 low<=close<=high
    fixed = {tgt: dict(raw[tgt]) for tgt in raw}
    for p in _QLEVELS:
        hi, cl, lo = fixed["high"][p], fixed["close"][p], fixed["low"][p]
        cl2 = min(max(cl, lo), hi)
        hi2 = max(hi, cl2)
        lo2 = min(lo, cl2)
        fixed["high"][p], fixed["close"][p], fixed["low"][p] = hi2, cl2, lo2
    out = {}
    for tgt in ("high", "low", "close"):
        q = fixed[tgt]
        out[tgt] = {
            "p10": round(q[0.10], 3), "p25": round(q[0.25], 3), "p50": round(q[0.50], 3),
            "p75": round(q[0.75], 3), "p90": round(q[0.90], 3),
            "interval_80": [round(q[0.10], 3), round(q[0.90], 3)],
            "interval_50": [round(q[0.25], 3), round(q[0.75], 3)],
        }
    raw_out = {}
    for tgt in ("high", "low", "close"):
        q = raw[tgt]
        raw_out[tgt] = {k: round(q[p], 3) for k, p in
                        zip(("p10", "p25", "p50", "p75", "p90"), _QLEVELS)}
    return out, raw_out


def predict_statistical(df: pd.DataFrame, code: str, mc_sims: int | None = None,
                        flat_th: float | None = None) -> dict:
    """基于最近一根 K 线预测下一交易日的 high/low/close 分布与方向概率。"""
    mc_sims = int(mc_sims or config.PREDICTION_MC_SIMS)
    flat_th = config.PREDICTION_FLAT_THRESHOLD if flat_th is None else flat_th
    d = df.reset_index(drop=True)
    if len(d) < 60:
        raise ValueError("样本不足(<60)无法预测")

    current_close = float(d["close"].iloc[-1])
    atr = _atr14(d)
    limit = price_limit(code)

    # 历史经验 OHLC 相对前收的比值（联合分布，保留日内高低关系）
    c_prev = d["close"].shift(1)
    r_high = (d["high"] / c_prev - 1).dropna().to_numpy()
    r_low = (d["low"] / c_prev - 1).dropna().to_numpy()
    r_close = (d["close"] / c_prev - 1).dropna().to_numpy()
    n = len(r_close)
    if config.PREDICTION_MC_WINDOW and config.PREDICTION_MC_WINDOW < n:
        r_high, r_low, r_close = r_high[-config.PREDICTION_MC_WINDOW:], \
            r_low[-config.PREDICTION_MC_WINDOW:], r_close[-config.PREDICTION_MC_WINDOW:]
        n = len(r_close)
    if n < 30:
        raise ValueError("可用于 MonteCarlo 的历史样本不足(<30)")

    rng = np.random.default_rng(20261214)
    idx = rng.integers(0, n, size=mc_sims)
    sims = {
        "high": current_close * (1 + r_high[idx]),
        "low": current_close * (1 + r_low[idx]),
        "close": current_close * (1 + r_close[idx]),
    }
    # 数值保护：极端经验比值截断
    for tgt in sims:
        sims[tgt] = np.clip(sims[tgt], current_close * 0.5, current_close * 1.5)

    targets, raw_targets = _quantile_targets(sims, current_close, limit)

    # 方向概率
    ret = sims["close"] / current_close - 1
    up = float(np.mean(ret > flat_th))
    down = float(np.mean(ret < -flat_th))
    flat = max(0.0, 1.0 - up - down)

    # 简单基线（点估计）
    a_hi = min(current_close + atr, current_close * (1 + limit))
    a_lo = max(current_close - atr, current_close * (1 - limit))
    baselines = {
        "atr_baseline": {"high": round(a_hi, 3), "low": round(a_lo, 3),
                         "close": round(current_close, 3),
                         "atr14": round(atr, 4)},
        "naive": {"high": round(current_close, 3), "low": round(current_close, 3),
                  "close": round(current_close, 3)},
    }

    consistency = {
        "price_limit": limit,
        "applied_limit_band": [round(current_close * (1 - limit), 3),
                               round(current_close * (1 + limit), 3)],
        "corrected": True,
        "note": "分位数已做涨跌停截断与 LOW<=CLOSE<=HIGH 一致性修正；raw 为修正前",
        "raw_quantiles": raw_targets,
    }
    meta = {
        "mc_sims": mc_sims,
        "sample_days": int(len(d)),
        "mc_pool": int(n),
        "current_close": round(current_close, 3),
    }
    return {
        "current_close": round(current_close, 3),
        "targets": targets,
        "probabilities": {"up": round(up, 4), "down": round(down, 4), "flat": round(flat, 4)},
        "baselines": baselines,
        "consistency": consistency,
        "meta": meta,
    }
