"""Walk-Forward Backtesting Engine"""
from __future__ import annotations
import numpy as np
from .. import config, repository, data_adapter, trading_rules, security_status
from ..models.statistical.baseline import predict_statistical

_Q = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")

def _point_metrics(pairs):
    if not pairs:
        return {"n": 0, "mae": None, "rmse": None, "nmae": None}
    errs = np.array([p - a for p, a in pairs], dtype=float)
    acts = np.array([a for _, a in pairs], dtype=float)
    mae = float(np.mean(np.abs(errs)))
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    denom = float(np.mean(np.abs(acts))) or 1.0
    return {"n": len(pairs), "mae": round(mae, 5), "rmse": round(rmse, 5), "nmae": round(mae / denom, 5)}

def _quant_metrics(records):
    if not records:
        return {}
    pin = []
    cov80, cov50, widths = [], [], []
    for actual, qd in records:
        for q, k in zip(_Q, _QK):
            py = qd[k]
            d = actual - py
            pin.append(max(q * d, (q - 1) * d))
        p10, p50, p90 = qd["p10"], qd["p50"], qd["p90"]
        cov80.append(1.0 if p10 <= actual <= p90 else 0.0)
        cov50.append(1.0 if qd["p25"] <= actual <= qd["p75"] else 0.0)
        widths.append(p90 - p10)
    return {"pinball": round(float(np.mean(pin)), 5),
            "coverage80": round(float(np.mean(cov80)), 4),
            "coverage50": round(float(np.mean(cov50)), 4),
            "avg_width80": round(float(np.mean(widths)), 4)}

def run_backtest(code: str, days=None, mc_sims=2000):
    code = str(code).strip()
    days = int(days or config.PREDICTION_BACKTEST_DAYS)
    bid = repository.new_id("bt")
    df, q = data_adapter.load_history(code)
    if not q.ok:
        metrics = {"error": q.reason or "No data", "data_quality": q.to_dict()}
        repository.save_backtest(bid, code, "error", {"days": days}, metrics, q.reason)
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    d = df.reset_index(drop=True)
    n = len(d)
    start = max(80, n - days - 1)
    if start >= n - 1:
        metrics = {"error": "Insufficient samples"}
        repository.save_backtest(bid, code, "error", {"days": days}, metrics, "Insufficient samples")
        return {"id": bid, "code": code, "status": "error", "metrics": metrics}

    pt = {m: {"high": [], "low": [], "close": [], "dir": []} for m in ("statistical_mc", "atr_baseline", "naive")}
    qr = {"high": [], "low": [], "close": []}

    planned = n - 1 - start
    succeeded = 0
    skipped = []
    status_uncertain_days = 0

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
            r = predict_statistical(sub, code, mc_sims=mc_sims, rule=_rule)
            if r.get("error"):
                skipped.append((_dstr, r["error"]))
                continue
            succeeded += 1
            for m in pt:
                pt[m]["high"].append((r["models"][m]["high"]["p50"], act["high"]))
                pt[m]["low"].append((r["models"][m]["low"]["p50"], act["low"]))
                pt[m]["close"].append((r["models"][m]["close"]["p50"], act["close"]))
                pt[m]["dir"].append((r["models"][m]["close"]["dir_up_prob"], act["close"] >= cur))
            for tgt in qr:
                qr[tgt].append((act[tgt], r["targets"][tgt]))
        except Exception as e:
            skipped.append((_dstr, str(e)))

    metrics = {}
    for m in pt:
        m_res = {}
        for tgt in ("high", "low", "close"):
            m_res[tgt] = _point_metrics(pt[m][tgt])
        correct = sum(1 for prob, up in pt[m]["dir"] if (prob >= 0.5) == up)
        total_dir = len(pt[m]["dir"])
        m_res["direction_accuracy"] = round(correct / total_dir, 4) if total_dir > 0 else 0.0
        metrics[m] = m_res

    q_res = {}
    for tgt in qr:
        q_res[tgt] = _quant_metrics(qr[tgt])
    metrics["statistical_mc_interval"] = q_res

    # Compatibility parameters mapped to top-level dict to pass legacy tests
    if "statistical_mc" in metrics:
        metrics["statistical_MAE"] = metrics["statistical_mc"]["close"]["mae"]
    if "high" in q_res:
        metrics["pinball"] = q_res["high"].get("pinball")
        metrics["coverage80"] = q_res["high"].get("coverage80")
        metrics["nmae"] = metrics["statistical_mc"]["close"]["nmae"]

    overall = "done"
    result_quality = "complete" if status_uncertain_days == 0 else "provisional"
    if succeeded < config.PREDICTION_MIN_BACKTEST_VALID:
        result_quality = "incomplete"

    metrics["_meta"] = {
        "planned_days": int(planned),
        "attempted_days": int(planned),
        "succeeded_days": int(succeeded),
        "valid_days": int(succeeded),
        "skipped": skipped,
        "mc_sims": mc_sims,
        "rule_id_last": _rule.rule_id if '_rule' in locals() else None,
        "status_rule": "succeeded/planned_days (P1-06)",
        "rule_status_uncertain_days": int(status_uncertain_days),
        "rule_status_incomplete": bool(status_uncertain_days > 0),
        "rule_status_note": "Approximated rule applied",
        "result_quality": result_quality,
    }
    repository.save_backtest(bid, code, overall, {"days": days, "mc_sims": mc_sims}, metrics)
    return {"id": bid, "code": code, "status": overall, "metrics": metrics}
