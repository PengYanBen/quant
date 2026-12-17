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

def _predict_day(d, t: int, code: str, mc_sims: int = 2000):
    """P0-01：单日 Walk-Forward 预测——只使用预测时点 t 已可获得的信息。

    - 输入行情只到 d.iloc[:t+1]（t 及之前），绝不读取 t+1 及以后的行；
    - 证券状态 / 交易规则一律以预测时点 t 为 as-of 日期取得，禁止把 t+1 的
      未来状态（ST/IPO/退市）或历史制度版本反向注入到 t 时点预测；
    - 返回 (result, audit)，audit 显式区分 prediction_time / execution_time / label_available_time。
    """
    sub = d.iloc[:t + 1]
    cur = float(d["close"].iloc[t])
    predict_time = str(d["date"].iloc[t])
    execution_time = str(d["date"].iloc[t + 1]) if (t + 1) < len(d) else None
    status = security_status.get_status(code, trade_date=predict_time)
    rule = trading_rules.get_rule(code, trade_date=predict_time, reference_price=cur, status=status)
    r = predict_statistical(sub, code, mc_sims=mc_sims, rule=rule)
    execution_date = execution_time
    audit = {
        # P0-01-A：三阶段时间语义，严格区分，不得混用
        "prediction_time": predict_time,
        "prediction_cutoff": predict_time,        # as-of 预测时点（仅用 <= 此日信息）
        "execution_date": execution_date,         # 目标执行日 = t+1（执行/成交用，非标签可用时间）
        "execution_time": execution_date,         # 兼容别名
        "label_date": execution_date,             # 标签对应交易日
        "label_available_at": None,               # P0-01-A：无供应商发布时间/可核验采集证据 → UNKNOWN，不得用交易日冒充
        "label_observed_at": None,                # 系统实际观测到标签时间：回测原始 df 无证据 → UNKNOWN
        "label_availability_status": "UNKNOWN",
        "label_available_time": None,             # 旧字段保留但不等于执行日
        "rule_trade_date": rule.trade_date,
        "rule_id": rule.rule_id,
        "status_source_trade_date": predict_time,
        "status_uncertain": bool(getattr(rule, "status_uncertain", False)),
        "status_unknown_fields": getattr(rule, "status_unknown_fields", ""),
        # P0-01-B：明确未来数据用途（替代易混淆的 future_rows_read）
        "prediction_input_max_date": predict_time,
        "future_features_used_for_prediction": False,
        "future_security_status_used_for_prediction": False,
        "future_rule_used_for_prediction": False,
        "future_label_used_for_evaluation": True,
    }
    return r, audit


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
    unknown_fields_seen = set()
    asof_audit = []

    for t in range(start, n - 1):
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]), "low": float(d["low"].iloc[t + 1]), "close": float(d["close"].iloc[t + 1])}
        _dstr = str(d["date"].iloc[t + 1])
        try:
            # P0-01：预测只用 as-of 预测时点 t 的信息（见 _predict_day），不使用 t+1 未来状态/规则
            r, _audit = _predict_day(d, t, code, mc_sims=mc_sims)
            if _audit["status_uncertain"]:
                status_uncertain_days += 1
                _uf = (_audit["status_unknown_fields"] or "").split(",")
                unknown_fields_seen.update(x for x in _uf if x)
            asof_audit.append(_audit)
            if r.get("error"):
                skipped.append((_dstr, r["error"]))
                continue
            _tg = r.get("targets") or {}
            _p50 = {t: (_tg.get(t) or {}).get("p50") for t in ("high", "low", "close")}
            _up = (r.get("probabilities") or {}).get("up", 0.5)
            _base = r.get("baselines") or {}
            # statistical_mc：来自受约束模拟分布分位与方向概率
            if all(_p50[t] is not None for t in ("high", "low", "close")):
                pt["statistical_mc"]["high"].append((_p50["high"], act["high"]))
                pt["statistical_mc"]["low"].append((_p50["low"], act["low"]))
                pt["statistical_mc"]["close"].append((_p50["close"], act["close"]))
                pt["statistical_mc"]["dir"].append((_up, act["close"] >= cur))
            # atr_baseline / naive：来自 baselines 点预测（无方向概率）
            for _m in ("atr_baseline", "naive"):
                _bm = _base.get(_m) or {}
                if all(_bm.get(t) is not None for t in ("high", "low", "close")):
                    pt[_m]["high"].append((float(_bm["high"]), act["high"]))
                    pt[_m]["low"].append((float(_bm["low"]), act["low"]))
                    pt[_m]["close"].append((float(_bm["close"]), act["close"]))
                    pt[_m]["dir"].append((0.5, act["close"] >= cur))
            succeeded += 1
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
    # 把各目标的区间指标(pinball/coverage/width)并入 statistical_mc[target]，便于按目标统一读取
    for _t in q_res:
        if _t in metrics.get("statistical_mc", {}):
            metrics["statistical_mc"][_t].update(q_res[_t])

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
        "rule_id_last": (asof_audit[-1]["rule_id"] if asof_audit else None),
        "status_rule": "succeeded/planned_days (P1-06)",
        "rule_status_uncertain_days": int(status_uncertain_days),
        "rule_status_incomplete": bool(status_uncertain_days > 0),
        "rule_status_unknown_fields": sorted(unknown_fields_seen),
        "rule_status_note": (("规则近似：%d/%d 日证券状态(ST/IPO/退市)未知，按板块规则近似，"
                              "不可作为完整交易制度验证" % (status_uncertain_days, planned))
                             if status_uncertain_days > 0 else "全部交易日证券状态已知"),
        "result_quality": result_quality,
        "pit_audit": {
            "prediction_basis": "as_of_prediction_time",
            "rule_trade_date_policy": "prediction_time(t)",
            "audited_days": len(asof_audit),
            "first": (asof_audit[0] if asof_audit else None),
            "last": (asof_audit[-1] if asof_audit else None),
            # P0-01-B：拆分明细（不再用易混淆的 future_rows_read 作唯一结论）
            "prediction_input_max_date_policy": "t (prediction_time)",
            "future_features_used_for_prediction": False,
            "future_security_status_used_for_prediction": False,
            "future_rule_used_for_prediction": False,
            "future_label_used_for_evaluation": True,
            "label_available_at_policy": "UNKNOWN unless trusted vendor publish / verified local capture evidence exists",
        },
    }
    metrics["_meta"]["execution_status"] = overall
    repository.save_backtest(bid, code, overall, {"days": days, "mc_sims": mc_sims}, metrics)
    return {"id": bid, "code": code, "status": overall,
            "execution_status": overall, "result_quality": result_quality, "metrics": metrics}
