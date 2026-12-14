"""多模型样本外 walk-forward 对比（P1-06 / P1-08）。

在同一窗口让 statistical_mc / atr_baseline / naive / lightgbm / xgboost / ensemble
head-to-head，用统一指标（MAE、Pinball）比较。

P1-06：记录各模型逐日成功/失败与覆盖率；主对比使用「各模型共同成功日期集合」，避免不同
       模型有效样本不同导致的不公平比较。
P1-08：融合优劣的判定改为与「预指定独立基准(PREDICTION_REFERENCE_MODEL，默认 statistical_mc)」
       对比（不在测试集上挑最佳独立模型 → 规避选择偏差）；best_model/best_independent 仅作描述性
       排名并在结论中标注选择偏差，不作统计证据。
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

    planned = n - 1 - start
    # 每个模型/目标: {日期: (pred, actual)}；分位模型另存 {日期: (actual, qdict)}
    point = {mk: {t: {} for t in ("high", "low", "close")} for mk in _MODELS}
    quant = {mk: {t: {} for t in ("high", "low", "close")} for mk in _QMODELS}

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        dstr = str(d["date"].iloc[t + 1])
        act = {"high": float(d["high"].iloc[t + 1]),
               "low": float(d["low"].iloc[t + 1]),
               "close": float(d["close"].iloc[t + 1])}
        r = None
        try:
            r = predict_statistical(sub, code, mc_sims=mc_sims)
        except Exception:
            r = None
        if r is not None:
            for tgt in ("high", "low", "close"):
                point["statistical_mc"][tgt][dstr] = (r["targets"][tgt]["p50"], act[tgt])
                quant["statistical_mc"][tgt][dstr] = (act[tgt], r["targets"][tgt])
            ab = r["baselines"]["atr_baseline"]
            nv = r["baselines"]["naive"]
            for tgt in ("high", "low", "close"):
                point["atr_baseline"][tgt][dstr] = (ab[tgt], act[tgt])
                point["naive"][tgt][dstr] = (nv[tgt], act[tgt])

        try:
            lg = gbdt.run_lightgbm(sub)
            xgb = gbdt.run_xgboost(sub)
        except Exception:
            lg, xgb = {"available": False}, {"available": False}
        ens = build_ensemble({
            "statistical_mc": ({"available": True, "targets": r["targets"]} if r else {"available": False}),
            "lightgbm": lg, "xgboost": xgb,
        })
        for mk, res in (("lightgbm", lg), ("xgboost", xgb), ("ensemble", ens)):
            if isinstance(res, dict) and res.get("available") and res.get("targets"):
                for tgt in ("high", "low", "close"):
                    point[mk][tgt][dstr] = (res["targets"][tgt]["p50"], act[tgt])
                    if mk in _QMODELS:
                        quant[mk][tgt][dstr] = (act[tgt], res["targets"][tgt])

    # 活跃模型 = 至少产出过 close 预测的模型
    active = [mk for mk in _MODELS if point[mk]["close"]]

    def common_dates(tgt):
        sets = [set(point[mk][tgt].keys()) for mk in active if point[mk][tgt]]
        if not sets:
            return set()
        return set.intersection(*sets)

    # 各模型自身指标 + 覆盖率
    metrics = {}
    for mk in _MODELS:
        mm = {}
        for tgt in ("high", "low", "close"):
            pairs = list(point[mk][tgt].values())
            mae = _mae(pairs)
            acts = [a for _, a in pairs]
            denom = (sum(abs(a) for a in acts) / len(acts)) if acts else None
            nmae = round(mae / denom, 5) if (mae is not None and denom) else None
            mm[tgt] = {"mae": mae, "nmae": nmae, "n": len(pairs),
                       "coverage": round(len(pairs) / planned, 4) if planned else 0.0}
            if mk in _QMODELS:
                mm[tgt]["pinball"] = _pinball(list(quant[mk][tgt].values()))
        metrics[mk] = mm

    # 主对比：共同日期集合上的 MAE
    ref = config.PREDICTION_REFERENCE_MODEL
    verdict = {}
    for tgt in ("high", "low", "close"):
        cd = common_dates(tgt)
        if len(cd) == 0:
            verdict[tgt] = {"metric": "mae", "n_common": 0,
                            "conclusion": "无共同有效交易日，无法比较"}
            continue
        scores = {mk: _mae([point[mk][tgt][dt] for dt in cd])
                  for mk in active if point[mk][tgt]}
        scores = {k: v for k, v in scores.items() if v is not None}
        if not scores:
            verdict[tgt] = {"metric": "mae", "n_common": len(cd), "conclusion": "无有效分数"}
            continue
        rank = sorted(scores.items(), key=lambda kv: kv[1])
        best_model = rank[0][0]
        indep = {k: v for k, v in scores.items() if k != "ensemble"}
        best_indep = min(indep, key=indep.get) if indep else None
        v = {"metric": "mae", "n_common": len(cd), "scores": scores,
             "best_model": best_model, "best_independent": best_indep,
             "reference_independent": ref,
             "selection_bias_note": "best_model/best_independent 为测试窗口上的描述性排名，"
                                    "直接据此选型存在选择偏差，不作统计结论"}
        if "ensemble" in scores and ref in scores:
            eb = scores["ensemble"] < scores[ref] - 1e-9
            v["fusion_better"] = bool(eb)
            v["reference_mae"] = scores[ref]
            v["ensemble_mae"] = scores["ensemble"]
            if eb:
                v["conclusion"] = ("相对预指定独立基准 %s(MAE %.4f)，融合在共同 %d 日上更优(%.4f)；"
                                   "单窗口样本外，需更长样本/区间估计确认。" %
                                   (ref, scores[ref], len(cd), scores["ensemble"]))
            else:
                v["conclusion"] = ("相对预指定独立基准 %s(MAE %.4f)，融合未更优(%.4f) → "
                                   "保留独立模型，不标记融合更优。" %
                                   (ref, scores[ref], scores["ensemble"]))
        else:
            v["fusion_better"] = None
            v["conclusion"] = "融合或预指定基准在共同日期上数据不足，未做更优判定"
        verdict[tgt] = v

    common_counts = {tgt: len(common_dates(tgt)) for tgt in ("high", "low", "close")}
    metrics["_window"] = {
        "planned_days": int(planned), "models": _MODELS, "active_models": active,
        "common_dates": common_counts, "reference_model": ref, "mc_sims": mc_sims,
    }
    metrics["_verdict"] = verdict
    max_common = max(common_counts.values()) if common_counts else 0
    status = "incomplete" if max_common < config.PREDICTION_MIN_BACKTEST_VALID else "done"
    repository.save_backtest(bid, code, status,
                             {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": status, "metrics": metrics}
