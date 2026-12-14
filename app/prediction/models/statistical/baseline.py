"""统计基准模型（statistical_mc / atr_baseline / naive）。

- statistical_mc：经验 OHLC 联合分布 bootstrap。P1-04：先对每条模拟路径施加当日涨跌停约束，
  再从同一份「受约束样本」同时计算 high/low/close 分位与涨/跌/横概率（区间与概率同源）。
- atr_baseline / naive：简单基准，同样受涨跌停约束。
- P1-03：涨跌停规则来自 trading_rules.get_rule(code)（按板块/状态），不再仅硬编码代码前缀。
保留 raw（约束前）分位与受约束分位，便于审计。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ... import config, trading_rules

_QLEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
_QKEYS = ("p10", "p25", "p50", "p75", "p90")


def price_limit(code: str) -> float:
    """向后兼容：返回该代码所属板块的涨跌幅上限（不含 ST/IPO 等状态）。"""
    return trading_rules.board_limit(code)[0]


def _atr14(df: pd.DataFrame) -> float:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(14).mean().iloc[-1]
    return float(v) if pd.notna(v) else float((df["high"] - df["low"]).tail(14).mean())


def _quantile_targets(sims: dict, current_close: float, rule) -> tuple:
    """对（已受约束的）模拟分布取分位数 -> price 目标 + 一致性；另返回 raw(约束前无关) 分位。"""
    lo = current_close * (1.0 - rule.limit_down_pct) if rule.applies_limit else None
    hi = current_close * (1.0 + rule.limit_up_pct) if rule.applies_limit else None
    raw = {}
    for tgt in ("high", "low", "close"):
        arr = np.asarray(sims[tgt], dtype=float)
        if lo is not None and hi is not None:
            arr = np.clip(arr, lo, hi)
        raw[tgt] = {p: float(np.quantile(arr, p)) for p in _QLEVELS}
    fixed = {tgt: dict(raw[tgt]) for tgt in raw}
    for p in _QLEVELS:
        h, c, l = fixed["high"][p], fixed["close"][p], fixed["low"][p]
        c2 = min(max(c, l), h)
        h2 = max(h, c2)
        l2 = min(l, c2)
        fixed["high"][p], fixed["close"][p], fixed["low"][p] = h2, c2, l2
    out = {}
    for tgt in ("high", "low", "close"):
        q = fixed[tgt]
        out[tgt] = {
            "p10": round(q[0.10], 3), "p25": round(q[0.25], 3), "p50": round(q[0.50], 3),
            "p75": round(q[0.75], 3), "p90": round(q[0.90], 3),
            "interval_80": [round(q[0.10], 3), round(q[0.90], 3)],
            "interval_50": [round(q[0.25], 3), round(q[0.75], 3)],
        }
    return out


def predict_statistical(df: pd.DataFrame, code: str, mc_sims: int | None = None,
                        flat_th: float | None = None, rule=None) -> dict:
    """基于最近一根 K 线预测下一交易日的 high/low/close 分布与方向概率。"""
    mc_sims = int(mc_sims or config.PREDICTION_MC_SIMS)
    flat_th = config.PREDICTION_FLAT_THRESHOLD if flat_th is None else flat_th
    d = df.reset_index(drop=True)
    if len(d) < 60:
        raise ValueError("样本不足(<60)无法预测")

    current_close = float(d["close"].iloc[-1])
    atr = _atr14(d)
    if rule is None:
        rule = trading_rules.get_rule(code, reference_price=current_close)
    limit = rule.limit_up_pct if rule.applies_limit else 0.0

    # 历史经验 OHLC 相对前收的比值（联合分布，保留日内高低关系）
    c_prev = d["close"].shift(1)
    r_high = (d["high"] / c_prev - 1).dropna().to_numpy()
    r_low = (d["low"] / c_prev - 1).dropna().to_numpy()
    r_close = (d["close"] / c_prev - 1).dropna().to_numpy()
    n = len(r_close)
    if config.PREDICTION_MC_WINDOW and config.PREDICTION_MC_WINDOW < n:
        r_high = r_high[-config.PREDICTION_MC_WINDOW:]
        r_low = r_low[-config.PREDICTION_MC_WINDOW:]
        r_close = r_close[-config.PREDICTION_MC_WINDOW:]
        n = len(r_close)
    if n < 30:
        raise ValueError("可用于 MonteCarlo 的历史样本不足(<30)")

    rng = np.random.default_rng(20261214)
    idx = rng.integers(0, n, size=mc_sims)
    raw_sims = {
        "high": current_close * (1 + r_high[idx]),
        "low": current_close * (1 + r_low[idx]),
        "close": current_close * (1 + r_close[idx]),
    }
    # 数值保护：极端经验比值截断
    for tgt in raw_sims:
        raw_sims[tgt] = np.clip(raw_sims[tgt], current_close * 0.5, current_close * 1.5)

    # P1-04：对每条路径施加当日涨跌停约束 -> 受约束样本；分位与概率均来自它
    sims = {k: v.copy() for k, v in raw_sims.items()}
    if rule.applies_limit:
        lo_b = current_close * (1 - rule.limit_down_pct)
        hi_b = current_close * (1 + rule.limit_up_pct)
        for tgt in sims:
            sims[tgt] = np.clip(sims[tgt], lo_b, hi_b)

    targets = _quantile_targets(sims, current_close, rule)

    # 方向概率：从受约束的收盘模拟样本计算（与价格区间同源）
    ret = sims["close"] / current_close - 1
    up = float(np.mean(ret > flat_th))
    down = float(np.mean(ret < -flat_th))
    flat = max(0.0, 1.0 - up - down)

    # 简单基线（受约束）
    if rule.applies_limit:
        a_hi = min(current_close + atr, current_close * (1 + limit))
        a_lo = max(current_close - atr, current_close * (1 - limit))
    else:
        a_hi, a_lo = current_close + atr, current_close - atr
    baselines = {
        "atr_baseline": {"high": round(a_hi, 3), "low": round(a_lo, 3),
                         "close": round(current_close, 3), "atr14": round(atr, 4)},
        "naive": {"high": round(current_close, 3), "low": round(current_close, 3),
                  "close": round(current_close, 3)},
    }

    # 审计：约束前 raw 分位
    raw_targets = {}
    for tgt in raw_sims:
        arr = np.asarray(raw_sims[tgt], dtype=float)
        raw_targets[tgt] = {k: round(float(np.quantile(arr, p)), 3)
                            for p, k in zip(_QLEVELS, _QKEYS)}

    consistency = {
        "price_limit": limit,
        "rule_id": rule.rule_id,
        "applies_limit": rule.applies_limit,
        "applied_limit_band": ([round(current_close * (1 - rule.limit_down_pct), 3),
                                round(current_close * (1 + rule.limit_up_pct), 3)]
                               if rule.applies_limit else None),
        "corrected": True,
        "probabilities_from_constrained_sample": True,
        "note": "分位与方向概率均来自施加涨跌停约束后的同一份模拟样本；raw 为约束前分位",
        "raw_quantiles": raw_targets,
    }
    meta = {
        "mc_sims": mc_sims,
        "sample_days": int(len(d)),
        "mc_pool": int(n),
        "current_close": round(current_close, 3),
        "rule_id": rule.rule_id,
    }
    # P2-02：暴露受约束 Monte Carlo 样本（≤2000 条），供融合做样本级分布混合
    _samp_cap = 2000
    _rng = np.random.default_rng(7101)
    samples = {}
    for _t in ("high", "low", "close"):
        _arr = np.asarray(sims[_t], dtype=float)
        if _arr.size > _samp_cap:
            _arr = _arr[_rng.integers(0, _arr.size, _samp_cap)]
        samples[_t] = [round(float(x), 3) for x in _arr]
    return {
        "current_close": round(current_close, 3),
        "targets": targets,
        "probabilities": {"up": round(up, 4), "down": round(down, 4), "flat": round(flat, 4)},
        "baselines": baselines,
        "consistency": consistency,
        "meta": meta,
        "samples": samples,
    }
