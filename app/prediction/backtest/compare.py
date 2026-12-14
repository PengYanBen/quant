"""Multi-Model Compare Engine"""
from __future__ import annotations
import numpy as np
from .. import config, repository, data_adapter, trading_rules, security_status
from ..models import runner

_MODELS = ("statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble")
_TARGETS = ("high", "low", "close")

def run_compare(code: str, days=None, mc_sims=2000, refit_interval=None):
    """多模型样本外对比。

    P2-06：refit_interval 控制 ML 重训频率。
      - 1（默认）= daily_refit：每个预测日重训（当前行为，最严谨但最慢）
      - >1 = rolling_refit：每 N 个预测日重训一次，中间日复用缓存模型（提速 N 倍）
    输出中标注 strategy（daily_refit / rolling_refit）、train_count、trained_until。
    """
    code = str(code).strip()
    days = int(days or config.PREDICTION_BACKTEST_DAYS)
    if refit_interval is None:
        refit_interval = getattr(config, "PREDICTION_COMPARE_REFIT_INTERVAL", 1)
    refit_interval = max(1, int(refit_interval))
    strategy = "daily_refit" if refit_interval == 1 else "rolling_refit"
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
    unknown_fields_seen = set()
    history_runs = []
    skipped_days = []

    # P2-06：rolling_refit 状态
    ml_models_cache = None     # {kind: models} 缓存
    trained_until = -1         # 缓存模型训练截止行索引
    train_count = 0            # 实际训练次数

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]), "low": float(d["low"].iloc[t + 1]), "close": float(d["close"].iloc[t + 1])}
        _dstr = str(d["date"].iloc[t + 1])
        _status = security_status.get_status(code, trade_date=_dstr)
        _rule = trading_rules.get_rule(code, trade_date=_dstr, reference_price=cur, status=_status)
        if getattr(_rule, "status_uncertain", False):
            status_uncertain_days += 1
            _uf = (getattr(_rule, "status_unknown_fields", "") or "").split(",")
            unknown_fields_seen.update(x for x in _uf if x)

        # P2-06：rolling_refit —— 判断是否需要重训
        need_train = (ml_models_cache is None) or (t - trained_until >= refit_interval)
        # 训练责任只属于 Compare：重训日前先训练一次，再把同一批模型用于当天和缓存。
        if need_train:
            try:
                from ..models.machine_learning import gbdt as _gbdt
                new_cache = {}
                for _kind in ("lightgbm", "xgboost"):
                    _m = _gbdt.fit_models(sub, _kind)
                    if _m is not None:
                        new_cache[_kind] = _m
                if new_cache:
                    ml_models_cache = new_cache
                    trained_until = t
                    train_count += 1
                elif ml_models_cache is None:
                    ml_models_cache = {}
            except Exception as e:
                if ml_models_cache is None:
                    ml_models_cache = {}

        ml_models_arg = ml_models_cache if ml_models_cache is not None else {}
        try:
            r, _cur_close = runner.predict_equity_bundle(
                sub, code, mc_sims=mc_sims, rule=_rule, ml_models=ml_models_arg)
            history_runs.append({"date": _dstr, "actual": act, "predictions": r})
        except Exception as e:
            skipped_days.append({
                "date": _dstr,
                "category": "prediction_error",
                "affected_models": _MODELS,
                "summary": "%s: %s" % (type(e).__name__, str(e)[:300]),
            })
            continue

    point = {m: {"high": [], "low": [], "close": []} for m in _MODELS}
    active = set()
    for item in history_runs:
        act = item["actual"]
        preds = item["predictions"]          # runner.predict_equity_bundle 返回的 out(dict)
        baselines = ((preds.get("statistical_mc") or {}).get("baselines") or {})
        for m in _MODELS:
            p50s = {}
            if m in ("atr_baseline", "naive"):
                # 这两个是 statistical_mc 内部基线（点预测标量），不是独立分位模型
                bm = baselines.get(m) or {}
                for tgt in _TARGETS:
                    v = bm.get(tgt)
                    if v is not None:
                        p50s[tgt] = float(v)
                if p50s:
                    active.add(m)
            else:
                m_data = preds.get(m)
                if m_data and m_data.get("available") and m_data.get("targets"):
                    active.add(m)
                    for tgt in _TARGETS:
                        p50 = (m_data.get("targets", {}).get(tgt) or {}).get("p50")
                        if p50 is not None:
                            p50s[tgt] = float(p50)
            for tgt, p50 in p50s.items():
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
    succeeded_days = len(history_runs)
    success_rate = succeeded_days / planned if planned else 0.0
    per_target_status = {tgt: ("done" if common_counts.get(tgt, 0) >= config.PREDICTION_MIN_BACKTEST_VALID else "incomplete") for tgt in _TARGETS}
    overall = "done"
    
    result_quality = "complete"
    if any(s == "incomplete" for s in per_target_status.values()):
        result_quality = "incomplete"
    elif success_rate < 0.80:
        result_quality = "incomplete"
    elif status_uncertain_days > 0:
        result_quality = "provisional"

    metrics["_window"] = {
        "planned_days": int(planned),
        "attempted_days": int(planned),
        "succeeded_days": int(succeeded_days),
        "skipped_days": skipped_days,
        "skipped_count": int(len(skipped_days)),
        "success_rate": round(success_rate, 4),
        "common_coverage": {
            tgt: round(common_counts.get(tgt, 0) / planned, 4) if planned else 0.0
            for tgt in _TARGETS
        },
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
        "rule_status_unknown_fields": sorted(unknown_fields_seen),
        "rule_status_note": (("规则近似：%d/%d 日证券状态(ST/IPO/退市)未知，按板块规则近似，"
                              "不可作为完整交易制度验证" % (status_uncertain_days, planned))
                             if status_uncertain_days > 0 else "全部交易日证券状态已知"),
        "result_quality": result_quality,
        # P2-06：rolling_refit 策略标注
        "ml_strategy": strategy,
        "ml_refit_interval": refit_interval,
        "ml_train_count": train_count,
        "ml_trained_until_idx": trained_until if trained_until >= 0 else None,
    }
    metrics["_verdict"] = verdict
    metrics["_window"]["execution_status"] = overall
    repository.save_backtest(bid, code, overall, {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": overall,
            "execution_status": overall, "result_quality": result_quality, "metrics": metrics}
