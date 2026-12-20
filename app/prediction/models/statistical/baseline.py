"""统计基准模型（statistical_mc / atr_baseline / naive）。

- statistical_mc：经验 OHLC 联合分布 bootstrap。P1-04：先对每条模拟路径施加当日涨跌停约束，
  再从同一份「受约束样本」同时计算 high/low/close 分位与涨/跌/横概率（区间与概率同源）。
- atr_baseline / naive：简单基准，同样受涨跌停约束。
- P1-03：涨跌停规则来自 trading_rules.get_rule(code)（按板块/状态），不再仅硬编码代码前缀。
保留 raw（约束前）分位与受约束分位，便于审计。

增量15 P0（多周期修复）：
- ``predict_statistical(..., horizon_days=1)``：horizon_days=1 为原有「下一交易日」单步预测（向后兼容）；
  horizon_days>1 采用**多步路径模拟**（逐日按当日前收涨跌停约束、保留日内 high/low/close 联合关系与路径依赖），
  分别给出 **终点 high/low/close 的 P10..P90 分布** 与 **持有期路径最高价/最低价的统计分布**（path_max_high/path_min_low）。
  不同 horizon 使用各自 horizon_days、独立随机种子与算法版本，避免「把 T+1 分布复制成 T+3/T+5」。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ... import config, trading_rules

_QLEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
_QKEYS = ("p10", "p25", "p50", "p75", "p90")
MC_ALGO_VERSION = "mc_path_v2"
MC_ALGO_VERSION_SINGLE = "mc_single_v1"
MC_SEED_BASE = 20261214


def code_hash() -> str:
    """仅计算 **baseline.py 文件自身** 的 SHA-256 并截断为 16 位十六进制，代表该统计算法源文件的代码版本
    （用于算法身份绑定，增量15.2.1）。

    注意：这只是 baseline.py 单文件哈希，**不代表**整个 Python 运行时或全部依赖代码的完整哈希。
    读取失败返回空字符串 ""（fail-closed：下游将判定 code_hash 缺失并 BLOCKED，绝不返回伪造/默认有效哈希）。
    """
    import hashlib as _hl, os as _os
    try:
        return _hl.sha256(open(_os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    except Exception:
        return ""


def price_limit(code: str) -> float:
    """向后兼容：返回该代码所属板块的涨跌幅上限（不含 ST/IPO 等状态）。"""
    return trading_rules.board_limit(code)[0]


def _atr14(df: pd.DataFrame) -> float:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(14).mean().iloc[-1]
    return float(v) if pd.notna(v) else float((df["high"] - df["low"]).tail(14).mean())


def _qdict(arr, lo=None, hi=None) -> dict:
    """数组 -> {p10..p90, interval_80, interval_50}（可选涨跌停裁剪）。"""
    a = np.asarray(arr, dtype=float)
    if lo is not None and hi is not None:
        a = np.clip(a, lo, hi)
    q = {k: round(float(np.quantile(a, p)), 3) for p, k in zip(_QLEVELS, _QKEYS)}
    q["interval_80"] = [q["p10"], q["p90"]]
    q["interval_50"] = [q["p25"], q["p75"]]
    return q


def _quantile_targets(sims: dict, current_close: float, rule, clip: bool | None = None) -> tuple:
    """对（已受约束的）模拟分布取分位数 -> price 目标 + 一致性。

    clip=None: 适用涨跌停时按**起始收盘价单日**边界裁剪（T+1 单步语义，向后兼容）。
    clip=False: **不裁剪**（多周期已逐日约束，终点/路径不得再按起始日单日边界裁剪 —— 增量15.1 P0-01）。
    clip=True: 强制裁剪。
    """
    _do_clip = rule.applies_limit if clip is None else bool(clip)
    lo = current_close * (1.0 - rule.limit_down_pct) if _do_clip else None
    hi = current_close * (1.0 + rule.limit_up_pct) if _do_clip else None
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


def _empirical_ratios(d):
    """历史每日 OHLC 相对前收的经验比值（联合分布，保留日内高低关系）。"""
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
    return r_high, r_low, r_close, n


def _predict_multi_horizon(d, code, h, mc_sims, flat_th, rule, current_close, atr, r_high, r_low, r_close, n):
    """多步路径模拟：逐日按当日前收涨跌停约束，返回终点 OHLC 分位 + 持有期路径极值分布。"""
    seed = MC_SEED_BASE + int(h) * 1000003
    rng = np.random.default_rng(seed)
    ldn = rule.limit_down_pct if rule.applies_limit else 0.10
    lup = rule.limit_up_pct if rule.applies_limit else 0.10
    term_high = np.empty(mc_sims); term_low = np.empty(mc_sims); term_close = np.empty(mc_sims)
    path_max = np.empty(mc_sims); path_min = np.empty(mc_sims)
    for i in range(mc_sims):
        px = current_close
        _pmax = px; _pmin = px
        th = tl = tc = px
        for _day in range(int(h)):
            j = int(rng.integers(0, n))
            dhi = px * (1 + r_high[j]); dlo = px * (1 + r_low[j]); dcl = px * (1 + r_close[j])
            if rule.applies_limit:
                up = px * (1 + lup); dn = px * (1 - ldn)
                dhi = min(max(dhi, dn), up); dcl = min(max(dcl, dn), up); dlo = min(max(dlo, dn), up)
            # 交易日 OHLC 关系一致性
            dcl = min(max(dcl, dlo), dhi); dhi = max(dhi, dcl); dlo = min(dlo, dcl)
            if dhi > _pmax: _pmax = dhi
            if dlo < _pmin: _pmin = dlo
            th, tl, tc = dhi, dlo, dcl   # 终点 = 最后一日
            px = dcl
        term_high[i] = th; term_low[i] = tl; term_close[i] = tc
        path_max[i] = _pmax; path_min[i] = _pmin

    # P0-01（增量15.1）：多周期已逐日按当日前收涨跌停约束；终点与路径极值**不得**再按起始日单日边界裁剪，
    # 否则会把多日复利累计变化错误压回一日涨跌停区间（历史 bug）。
    endpoint = _quantile_targets({"high": term_high, "low": term_low, "close": term_close},
                                 current_close, rule, clip=False)
    path = {"path_max_high": _qdict(path_max), "path_min_low": _qdict(path_min)}

    # 方向概率：终点收益（阈值随周期按 sqrt(h) 放大，近似持有期横盘带）
    flat_th_h = float(flat_th) * math.sqrt(int(h))
    ret = term_close / current_close - 1.0
    up = float(np.mean(ret > flat_th_h)); down = float(np.mean(ret < -flat_th_h))
    flat = max(0.0, 1.0 - up - down)

    # ATR/naive 基准按 sqrt(h) 缩放（多日波动）
    k = math.sqrt(int(h))
    a_hi = min(current_close + atr * k, current_close * (1 + (rule.limit_up_pct if rule.applies_limit else 0.10)))
    a_lo = max(current_close - atr * k, current_close * (1 - (rule.limit_down_pct if rule.applies_limit else 0.10)))
    baselines = {
        "atr_baseline": {"high": round(a_hi, 3), "low": round(a_lo, 3),
                         "close": round(current_close, 3), "atr14": round(atr, 4), "scale_sqrt_h": round(k, 4)},
        "naive": {"high": round(current_close, 3), "low": round(current_close, 3),
                  "close": round(current_close, 3)},
    }
    meta = {
        "algorithm_version": MC_ALGO_VERSION,
        "horizon_days": int(h),
        "seed": int(seed),
        "mc_sims": int(mc_sims),
        "mc_pool": int(n),
        "current_close": round(current_close, 3),
        "rule_id": rule.rule_id,
        "flat_threshold_used": round(flat_th_h, 5),
        "method": "multi_step_daily_path_bootstrap",
    }
    consistency = {
        "price_limit": rule.limit_up_pct if rule.applies_limit else None,
        "rule_id": rule.rule_id, "applies_limit": rule.applies_limit,
        "horizon_days": int(h), "algorithm_version": MC_ALGO_VERSION, "seed": int(seed),
        "note": "多步路径模拟：终点 high/low/close 分位来自最后一日OHLC；path_max_high/path_min_low 为持有期路径极值分布（不混用）。",
    }
    _mh_mae = abs(float(np.mean(path_min / current_close - 1.0)))
    _mh_mfe = max(0.0, float(np.mean(path_max / current_close - 1.0)))
    return {
        "current_close": round(current_close, 3),
        "horizon_days": int(h),
        "method": "multi_step_daily_path_bootstrap",
        "algorithm_version": MC_ALGO_VERSION,
        "targets": endpoint,
        "path": path,
        "probabilities": {"up": round(up, 4), "down": round(down, 4), "flat": round(flat, 4)},
        "baselines": baselines,
        "consistency": consistency,
        "meta": meta,
        "mae": round(_mh_mae, 6),
        "mfe": round(_mh_mfe, 6),
    }


def predict_statistical(df: pd.DataFrame, code: str, mc_sims: int | None = None,
                        flat_th: float | None = None, rule=None, horizon_days: int = 1) -> dict:
    """基于最近一根 K 线预测持有 horizon_days 个交易日的 high/low/close 分布与方向概率。

    horizon_days=1 → 原「下一交易日」单步预测（向后兼容，返回 targets/probabilities/baselines/consistency/meta/samples）。
    horizon_days>1 → 多步路径模拟（返回 targets=终点分位, path=路径极值分布, 附 algorithm_version/seed/horizon_days）。
    """
    mc_sims = int(mc_sims or config.PREDICTION_MC_SIMS)
    flat_th = config.PREDICTION_FLAT_THRESHOLD if flat_th is None else flat_th
    horizon_days = max(1, int(horizon_days or 1))
    d = df.reset_index(drop=True)
    if len(d) < 60:
        raise ValueError("样本不足(<60)无法预测")

    current_close = float(d["close"].iloc[-1])
    atr = _atr14(d)
    if rule is None:
        rule = trading_rules.get_rule(code, reference_price=current_close)
    limit = rule.limit_up_pct if rule.applies_limit else 0.0

    r_high, r_low, r_close, n = _empirical_ratios(d)
    if n < 30:
        raise ValueError("可用于 MonteCarlo 的历史样本不足(<30)")

    # ===== 多周期（T+N, N>1）：多步路径模拟 =====
    if horizon_days > 1:
        return _predict_multi_horizon(d, code, horizon_days, mc_sims, flat_th, rule,
                                      current_close, atr, r_high, r_low, r_close, n)

    # ===== 单步（T+1）：原有逻辑（向后兼容）=====
    rng = np.random.default_rng(MC_SEED_BASE)
    idx = rng.integers(0, n, size=mc_sims)
    raw_sims = {
        "high": current_close * (1 + r_high[idx]),
        "low": current_close * (1 + r_low[idx]),
        "close": current_close * (1 + r_close[idx]),
    }
    for tgt in raw_sims:
        raw_sims[tgt] = np.clip(raw_sims[tgt], current_close * 0.5, current_close * 1.5)

    sims = {k: v.copy() for k, v in raw_sims.items()}
    if rule.applies_limit:
        lo_b = current_close * (1 - rule.limit_down_pct)
        hi_b = current_close * (1 + rule.limit_up_pct)
        for tgt in sims:
            sims[tgt] = np.clip(sims[tgt], lo_b, hi_b)

    targets = _quantile_targets(sims, current_close, rule)

    ret = sims["close"] / current_close - 1
    up = float(np.mean(ret > flat_th)); down = float(np.mean(ret < -flat_th))
    flat = max(0.0, 1.0 - up - down)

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
        "algorithm_version": MC_ALGO_VERSION_SINGLE,
        "method": "single_day_mc",
        "horizon_days": 1,
        "seed": MC_SEED_BASE,
        "mc_sims": mc_sims,
        "sample_days": int(len(d)),
        "mc_pool": int(n),
        "current_close": round(current_close, 3),
        "rule_id": rule.rule_id,
    }
    _samp_cap = 2000
    _rng = np.random.default_rng(7101)
    samples = {}
    for _t in ("high", "low", "close"):
        _arr = np.asarray(sims[_t], dtype=float)
        if _arr.size > _samp_cap:
            _arr = _arr[_rng.integers(0, _arr.size, _samp_cap)]
        samples[_t] = [round(float(x), 3) for x in _arr]
    _t1_path = {"path_max_high": _qdict(sims["high"]), "path_min_low": _qdict(sims["low"])}
    _t1_mae = abs(float(np.mean(sims["low"] / current_close - 1.0)))
    _t1_mfe = max(0.0, float(np.mean(sims["high"] / current_close - 1.0)))
    return {
        "current_close": round(current_close, 3),
        "horizon_days": 1,
        "method": "single_day_mc",
        "algorithm_version": MC_ALGO_VERSION_SINGLE,
        "targets": targets,
        "path": _t1_path,
        "probabilities": {"up": round(up, 4), "down": round(down, 4), "flat": round(flat, 4)},
        "baselines": baselines,
        "consistency": consistency,
        "meta": meta,
        "samples": samples,
        "mae": round(_t1_mae, 6),
        "mfe": round(_t1_mfe, 6),
    }
