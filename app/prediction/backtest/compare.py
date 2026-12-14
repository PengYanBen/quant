"""Multi-Model Compare Engine"""
from __future__ import annotations
import numpy as np
from .. import config, repository, data_adapter, trading_rules, security_status
from ..models import runner

_MODELS = ("statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble")
_TARGETS = ("high", "low", "close")

def run_compare(code: str, days=None, mc_sims=2000):
    code = str(code).strip()
    days = int(days or config.PREDICTION_BACKTEST_DAYS)
    bid = repository.new_id("cmp")
    df, q = data_adapter.load_history(code)
    if not q.ok:
        metrics = {"error": q.reason or "No data", "data_quality": q.to_dict()}
        repository.save_backtest(bid, code, "error", {"days": days, "mode": "compare"}, metrics, q.reason)
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    d = df.reset_index(drop=True)
    n = len(d)
    start = max(80, n - days - 1)
    if start >= n - 1:
        metrics = {"error": "Insufficient samples"}
        repository.save_backtest(bid, code, "error", {"days": days, "mode": "compare"}, metrics, "Insufficient samples")
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    planned = n - 1 - start
    status_uncertain_days = 0
    history_runs = []

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]), "low": float(d["low"].iloc[t + 1]), "close": float(d["close"].iloc[t + 1])}
        _dstr = str(d["date"].iloc[t + 1])
        _status = security_status.get_status(code, trade_date=_dstr)
        _rule = trading_rules.get_rule(code, trade_date=_dstr, reference_price=cur, status=_status)
        if getattr(_rule, "status_uncertain", False):
            status_uncertain_days += 1
        try:
            r = runner.predict_equity_bundle(sub, code, mc_sims=mc_sims, rule=_rule)
            history_runs.append({"date": _dstr, "actual": act, "predictions": r})
        except Exception:
            continue

    point = {m: {"high": [], "low": [], "close": []} for m in _MODELS}
    active = set()
    for item in history_runs:
        act = item["actual"]
        preds = item["predictions"]
        for m in _MODELS:
            m_data = preds["models"].get(m)
            if m_data and m_data.get("available"):
                active.add(m)
                for tgt in _TARGETS:
                    p50 = m_data.get(tgt, {}).get("p50")
                    if p50 is not None:
                        point[m][tgt].append((item["date"], p50, act[tgt]))

    def common_dates(tgt):
        s = None
        for m in active:
            dates = {dt for dt, _, _ in point[m][tgt]}
            s = dates if s is None else s.intersection(dates)
        return s or set()

    metrics = {}
    verdict = {}
    ref = "statistical_mc"

    for tgt in _TARGETS:
        cd = common_dates(tgt)
        scores = {}
        for mk in active:
            pairs = [(p, a) for dt, p, a in point[mk][tgt] if dt in cd]
            if len(pairs) >= 5:
                scores[mk] = round(float(np.mean([abs(p - a) for p, a in pairs])), 5)
        scores = {k: v for k, v in scores.items() if v is not None}
        if not scores:
            verdict[tgt] = {"metric": "mae", "n_common": len(cd), "conclusion": "No valid scores"}
            continue
        rank = sorted(scores.items(), key=lambda kv: kv[1])
        best_model = rank[0][0]
        indep = {k: v for k, v in scores.items() if k != "ensemble"}
        best_indep = min(indep, key=indep.get) if indep else None
        v = {"metric": "mae", "n_common": len(cd), "scores": scores,
             "best_model": best_model, "best_independent": best_indep,
             "reference_independent": ref,
             "selection_bias_note": "Bias descriptive window note"}
        if "ensemble" in scores and ref in scores:
            eb = scores["ensemble"] < scores[ref] - 1e-9
            v["fusion_better"] = bool(eb)
            v["reference_mae"] = scores[ref]
            v["ensemble_mae"] = scores["ensemble"]
            v["conclusion"] = "fusion result evaluated"
        else:
            v["fusion_better"] = None
            v["conclusion"] = "Incomplete evaluations"
        verdict[tgt] = v

    common_counts = {tgt: len(common_dates(tgt)) for tgt in _TARGETS}
    per_target_status = {tgt: ("done" if common_counts.get(tgt, 0) >= config.PREDICTION_MIN_BACKTEST_VALID else "incomplete") for tgt in _TARGETS}
    overall = "done"
    
    result_quality = "complete"
    if any(s == "incomplete" for s in per_target_status.values()):
        result_quality = "incomplete"
    elif status_uncertain_days > 0:
        result_quality = "provisional"

    metrics["_window"] = {
        "planned_days": int(planned),
        "models": _MODELS,
        "active_models": list(active),
        "common_dates": common_counts,
        "reference_model": ref,
        "mc_sims": mc_sims,
        "per_target_status": per_target_status,
        "rule_id_last": _rule.rule_id if '_rule' in locals() else None,
        "status_rule": "evaluated multi targets",
        "rule_status_uncertain_days": int(status_uncertain_days),
        "rule_status_incomplete": bool(status_uncertain_days > 0),
        "rule_status_note": "Uncertain rules note",
        "result_quality": result_quality,
    }
    metrics["_verdict"] = verdict
    repository.save_backtest(bid, code, overall, {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": overall, "metrics": metrics}
