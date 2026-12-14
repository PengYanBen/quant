"""多模型样本外 walk-forward 对比（迭代3）。

在同一窗口上让 statistical_mc / atr_baseline / naive / lightgbm / xgboost / ensemble
head-to-head，用统一指标（MAE、Pinball）比较，并用**数据**裁定融合是否优于最佳独立模型。
铁律：不预设融合更优——只有在该窗口样本外 MAE 上确实更优才标 fusion_better=True；
否则明确写"保留独立模型，不标记融合更优"。
"""
from __future__ import annotations

import numpy as np

from .. import config, data_adapter, repository
from ..models.statistical.baseline import predict_statistical
from ..models.machine_learning import gbdt
from ..models.ensemble.ensemble import build_ensemble

_Q = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")
_MODELS = ["statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble"]
_QMODELS = ("statistical_mc", "lightgbm", "xgboost", "ensemble")


def _mae(pairs):
    if not pairs:
        return None
    return round(float(np.mean([abs(p - a) for p, a in pairs])), 5)


def _pinball(records):
    if not records:
        return None
    pin = []
    for actual, qd in records:
        for q, k in zip(_Q, _QK):
            py = qd[k]
            d = actual - py
            pin.append(q * d if d >= 0 else (1 - q) * (-d))
    return round(float(np.mean(pin)), 5)


def run_compare(code: str, days=30, mc_sims=1000):
    code = str(code).strip()
    days = int(days or 30)
    bid = repository.new_id("cmp")
    df, q = data_adapter.load_history(code)
    if not q.ok:
        m = {"error": q.reason or "数据不可用", "data_quality": q.to_dict()}
        repository.save_backtest(bid, code, "error", {"days": days, "mode": "compare"}, m, q.reason)
        return {"id": bid, "code": code, "status": "error", "metrics": m}

    d = df.reset_index(drop=True)
    n = len(d)
    start = max(80, n - days - 1)
    if start >= n - 1:
        m = {"error": "样本不足以对比"}
        repository.save_backtest(bid, code, "error", {"days": days, "mode": "compare"}, m, "样本不足")
        return {"id": bid, "code": code, "status": "error", "metrics": m}

    point = {m: {t: [] for t in ("high", "low", "close")} for m in _MODELS}
    quant = {m: {t: [] for t in ("high", "low", "close")} for m in _QMODELS}

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        act = {"high": float(d["high"].iloc[t + 1]),
               "low": float(d["low"].iloc[t + 1]),
               "close": float(d["close"].iloc[t + 1])}
        try:
            r = predict_statistical(sub, code, mc_sims=mc_sims)
        except Exception:
            continue
        for tgt in ("high", "low", "close"):
            point["statistical_mc"][tgt].append((r["targets"][tgt]["p50"], act[tgt]))
            quant["statistical_mc"][tgt].append((act[tgt], r["targets"][tgt]))
        ab = r["baselines"]["atr_baseline"]
        nv = r["baselines"]["naive"]
        for tgt in ("high", "low", "close"):
            point["atr_baseline"][tgt].append((ab[tgt], act[tgt]))
            point["naive"][tgt].append((nv[tgt], act[tgt]))
        try:
            lg = gbdt.run_lightgbm(sub)
            xgb = gbdt.run_xgboost(sub)
        except Exception:
            lg, xgb = {"available": False}, {"available": False}
        ens = build_ensemble({"statistical_mc": {"available": True, "targets": r["targets"]},
                              "lightgbm": lg, "xgboost": xgb})
        for mk, res in (("lightgbm", lg), ("xgboost", xgb), ("ensemble", ens)):
            if res.get("available") and res.get("targets"):
                for tgt in ("high", "low", "close"):
                    point[mk][tgt].append((res["targets"][tgt]["p50"], act[tgt]))
                    quant[mk][tgt].append((act[tgt], res["targets"][tgt]))

    metrics = {}
    for m in _MODELS:
        mm = {}
        for tgt in ("high", "low", "close"):
            mm[tgt] = {"mae": _mae(point[m][tgt]), "n": len(point[m][tgt])}
            if m in _QMODELS:
                mm[tgt]["pinball"] = _pinball(quant[m][tgt])
        metrics[m] = mm

    # 数据裁定：各目标 close/high/low 上 MAE 排序 + 融合是否优于最佳独立模型
    verdict = {}
    for tgt in ("high", "low", "close"):
        scores = {m: metrics[m][tgt]["mae"] for m in _MODELS
                  if metrics[m][tgt]["mae"] is not None}
        if not scores:
            continue
        best = min(scores, key=scores.get)
        indep = {m: v for m, v in scores.items() if m != "ensemble"}
        best_indep = min(indep, key=indep.get) if indep else None
        v = {"metric": "mae", "scores": scores, "best_model": best, "best_independent": best_indep}
        if "ensemble" in scores and best_indep and indep[best_indep] > 0:
            if scores["ensemble"] < indep[best_indep] - 1e-9:
                v["fusion_better"] = True
                v["conclusion"] = "该窗口样本外 MAE：融合优于最佳独立模型(有样本外证据)"
            else:
                v["fusion_better"] = False
                v["conclusion"] = "该窗口样本外 MAE：融合未优于最佳独立模型 → 保留独立模型，不标记融合更优"
        else:
            v["fusion_better"] = None
            v["conclusion"] = "融合或独立模型数据不足，未做更优判定"
        verdict[tgt] = v

    metrics["_window"] = {"test_days": int(n - 1 - start), "mc_sims": mc_sims,
                          "models": _MODELS}
    metrics["_verdict"] = verdict
    repository.save_backtest(bid, code, "done",
                             {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": "done", "metrics": metrics}
