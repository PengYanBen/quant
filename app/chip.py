"""筹码分布 (Chip / Position Cost Distribution, CYQ).

Computes, over a rolling window of N trading days, the distribution of cost basis:
for each price level, the fraction of the float (流通盘) held at that cost.
Algorithm (triangular distribution per bar, the common professional approximation):
  * for each bar, spread its turnover volume over [low, high] as a triangle peaking at avg price
  * decay older bars by a turnover-weighting ("换手衰减") so recent trading dominates
  * normalise to sum 1 -> represents position cost distribution
Output: list of {price, ratio, percent} plus derived stats:
 获利比例, 平均成本, 90%成本区间, 70%成本区间, 集中度.
"""
import numpy as np
import pandas as pd


def _triangle_weights(low, high, avg, bins):
    """Return array length bins of triangular distribution over [low,high] peaking at avg."""
    if high <= low:
        w = np.zeros(bins)
        idx = min(bins - 1, max(0, int((avg - low) / 1e-9)))
        w[int(np.searchsorted(bins_range_placeholder, avg)) if False else bins // 2] = 1
        return w
    peak_pos = (avg - low) / (high - low)
    x = np.linspace(0, 1, bins)
    w = np.where(x <= peak_pos,
                 x / peak_pos if peak_pos > 0 else np.zeros(bins),
                 (1 - x) / (1 - peak_pos) if peak_pos < 1 else np.zeros(bins))
    return w


def compute(df: pd.DataFrame, days: int = 210, bins: int = 120) -> dict:
    df = df.reset_index(drop=True).tail(days).copy()
    if df.empty:
        return {"levels": [], "stats": {}}
    for _c in ["open", "high", "low", "close", "volume"]:
        if _c in df.columns:
            df[_c] = pd.to_numeric(df[_c], errors="coerce")
    lo = float(df["low"].min()); hi = float(df["high"].max())
    if hi <= lo:
        hi = lo + 0.01
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    dist = np.zeros(bins)

    # turnover decay factor per bar (recent bars weighted more).
    # use provided turnover (%) if present else estimate from volume.
    if "turnover" in df.columns:
        turn = pd.to_numeric(df["turnover"], errors="coerce").to_numpy(dtype=float)
    else:
        turn = np.full(len(df), 1.0)
    turn = np.where(np.isfinite(turn), turn, 1.0)
    turn = np.clip(turn, 0.05, 100) / 100.0

    # iterate oldest->newest; each bar's chips *decay* by turnover of subsequent trading
    total_weight = np.zeros(bins)
    for i in range(len(df)):
        low, high, avg = df["low"].iloc[i], df["high"].iloc[i], (df["high"].iloc[i] + df["low"].iloc[i] + df["close"].iloc[i]) / 3
        peak_pos = 0.5 if high <= low else (avg - low) / (high - low)
        peak_pos = min(max(peak_pos, 1e-6), 1 - 1e-6)
        x = np.linspace(0, 1, bins)
        w = np.where(x <= peak_pos, x / peak_pos, (1 - x) / (1 - peak_pos))
        # restrict to bar's own price range
        mask = (centers >= low) & (centers <= high)
        bar_dist = np.zeros(bins)
        if mask.sum() >= 2:
            bar_dist[mask] = w[: mask.sum()] if len(w[:mask.sum()]) == mask.sum() else 1.0
        else:
            # put all at nearest center
            j = int(np.argmin(np.abs(centers - avg)))
            bar_dist[j] = 1.0
        # weight by this bar's turnover volume
        bar_dist = bar_dist * max(turn[i], 0.005)
        # decay existing chips by (1 - turnover)
        total_weight *= (1 - min(turn[i], 0.95))
        total_weight += bar_dist

    if total_weight.sum() <= 0:
        total_weight = np.ones(bins)
    total_weight = total_weight / total_weight.sum()

    last_close = float(df["close"].iloc[-1])
    # stats
    cum = np.cumsum(total_weight)
    def price_at(p):
        idx = int(np.searchsorted(cum, p))
        return float(centers[min(idx, bins - 1)])
    avg_cost = float((centers * total_weight).sum())
    profit_ratio = float(total_weight[centers <= last_close].sum())
    c90 = [price_at(0.05), price_at(0.95)]
    c70 = [price_at(0.15), price_at(0.85)]
    concentration = (c90[1] - c90[0]) / (c90[1] + c90[0]) * 100 if (c90[1] + c90[0]) else 0

    # return only meaningful levels (ratio>0.0002) to keep payload small
    levels = [{"price": round(float(centers[i]), 3), "ratio": round(float(total_weight[i]), 6),
               "percent": round(float(total_weight[i] * 100), 4)}
              for i in range(bins) if total_weight[i] > 0.0002]

    return {
        "levels": levels,
        "stats": {
            "last_close": round(last_close, 3),
            "avg_cost": round(avg_cost, 3),
            "profit_ratio": round(profit_ratio * 100, 2),        # 获利比例 %
            "cost_90": [round(c90[0], 3), round(c90[1], 3)],      # 90%成本区间
            "cost_70": [round(c70[0], 3), round(c70[1], 3)],      # 70%成本区间
            "concentration": round(concentration, 2),            # 集中度
            "days": days,
        },
    }
