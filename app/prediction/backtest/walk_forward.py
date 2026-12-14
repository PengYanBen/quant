"""独立 Walk-Forward 回测（统计基准）。不复用 strategies.py 的选股信号回测。

每个历史预测日 t：仅用 df[:t+1]（当时可见数据）预测 t+1 的 high/low/close，
与真实值比较，累计误差；严格时间隔离，无未来泄漏。
评价：MAE / RMSE / 方向准确率 / 80%区间覆盖率。
"""
from __future__ import annotations

import numpy as np

from .. import config
from .. import repository, data_adapter
from ..models.statistical.baseline import predict_statistical


def _agg(errors, hits=None):
    a = np.asarray(errors, dtype=float)
    if a.size == 0:
        return {"n": 0, "mae": None, "rmse": None,
                "dir_acc": None, "coverage80": None}
    out = {"n": int(a.size), "mae": round(float(np.mean(np.abs(a))), 5),
           "rmse": round(float(np.sqrt(np.mean(a ** 2))), 5)}
    return out


def _finalize(records: dict) -> dict:
    metrics = {}
    for model, r in records.items():
        m = {}
        for tgt in ("high", "low", "close"):
            m[tgt] = _agg(r[tgt])
        if r.get("dir"):
            dirs = r["dir"]
            correct = sum(1 for p, a in dirs if p == a and p != 0)
            total = sum(1 for p, a in dirs if p != 0)
            m["dir_acc"] = round(correct / total, 4) if total else None
        if r.get("cov80"):
            m["coverage80_close"] = round(float(np.mean(r["cov80"])), 4)
        metrics[model] = m
    return metrics


def run_backtest(code: str, days=None, mc_sims=2000):
    """对单只股票执行 Walk-Forward 回测，写 backtests 表并返回 metrics。"""
    code = str(code).strip()
    days = int(days or config.PREDICTION_BACKTEST_DAYS)
    bid = repository.new_id("bt")
    df, q = data_adapter.load_history(code)
    if not q.ok:
        metrics = {"error": q.reason or "数据不可用", "data_quality": q.to_dict()}
        repository.save_backtest(bid, code, "error", {"days": days}, metrics, q.reason)
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    d = df.reset_index(drop=True)
    n = len(d)
    start = max(80, n - days - 1)
    if start >= n - 1:
        metrics = {"error": "样本不足以回测"}
        repository.save_backtest(bid, code, "error", {"days": days}, metrics, "样本不足")
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    records = {m: {"high": [], "low": [], "close": [], "dir": [], "cov80": []}
               for m in ("statistical_mc", "atr_baseline", "naive")}

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]),
               "low": float(d["low"].iloc[t + 1]),
               "close": float(d["close"].iloc[t + 1])}
        try:
            r = predict_statistical(sub, code, mc_sims=mc_sims)
        except Exception:
            continue
        # statistical_mc：用中位数(P50)点估计
        for tgt in ("high", "low", "close"):
            records["statistical_mc"][tgt].append(r["targets"][tgt]["p50"] - act[tgt])
        pc = r["targets"]["close"]["p50"]
        records["statistical_mc"]["dir"].append(
            (1 if pc > cur else (-1 if pc < cur else 0),
             1 if act["close"] > cur else (-1 if act["close"] < cur else 0)))
        lo, hi = r["targets"]["close"]["interval_80"]
        records["statistical_mc"]["cov80"].append(1 if lo <= act["close"] <= hi else 0)
        # atr baseline
        ab = r["baselines"]["atr_baseline"]
        for tgt in ("high", "low", "close"):
            records["atr_baseline"][tgt].append(ab[tgt] - act[tgt])
        # naive
        nv = r["baselines"]["naive"]
        for tgt in ("high", "low", "close"):
            records["naive"][tgt].append(nv[tgt] - act[tgt])

    metrics = _finalize(records)
    metrics["_meta"] = {"test_days": int(n - 1 - start), "mc_sims": mc_sims}
    repository.save_backtest(bid, code, "done", {"days": days, "mc_sims": mc_sims}, metrics)
    return {"id": bid, "code": code, "status": "done", "metrics": metrics}
