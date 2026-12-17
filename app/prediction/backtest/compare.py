"""Multi-Model Compare Engine"""
from __future__ import annotations
import numpy as np
from .. import config, repository, data_adapter, trading_rules, security_status
from ..models import runner

_MODELS = ("statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble")
_TARGETS = ("high", "low", "close")

# 增量10 Task I：区分回测证据级别。本 compare 引擎基于 build_dataset_from_frame（fixture 数据、purpose=backtest），
# 属于「fixture_backtest」，只能验证工程流程；真正的「strict_pit_backtest」须使用 strict store 的真实快照+Vendor Vintage，
# 二者不得混淆，fixture 回测通过≠真实历史回测通过。
BACKTEST_MODE = "fixture_backtest"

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
        return {"id": bid, "code": code, "status": "error", "backtest_mode": BACKTEST_MODE, "metrics": metrics}

    d = df.reset_index(drop=True)
    n = len(d)
    start = max(80, n - days - 1)
    if start >= n - 1:
        metrics = {"error": "Insufficient samples"}
        repository.save_backtest(bid, code, "error", {"days": days, "mode": "compare"}, metrics, "Insufficient samples")
        return {"id": bid, "code": code, "status": "error", "backtest_mode": BACKTEST_MODE, "metrics": metrics}

    planned = n - 1 - start
    status_uncertain_days = 0
    unknown_fields_seen = set()
    history_runs = []
    skipped_days = []

    # P2-06 / R5-P2-03：rolling_refit 状态（含模型级训练状态，失败透明化）
    ml_models_cache = {}       # {kind: models} 缓存
    trained_until = -1         # 缓存模型训练截止行索引
    train_count = 0            # 实际训练批次次数
    _ml_kinds = ("lightgbm", "xgboost")
    model_train_state = {k: {"train_status": "not_trained", "trained_until": None,
                             "stale_days": 0, "last_error": None,
                             # P0-01-C：训练追溯元数据（必须截止到训练/预测时点，不得写成 t+1）
                             "training_cutoff": None, "training_sample_max_date": None,
                             "training_dataset_fingerprint": None, "model_artifact_id": None,
                             "model_version": None, "feature_version": None,
                             "artifact_purpose": "backtest"} for k in _ml_kinds}
    model_train_counts = {k: 0 for k in _ml_kinds}
    last_ok_idx = {k: -1 for k in _ml_kinds}
    model_folds = {k: [] for k in _ml_kinds}   # 增量7：每 Fold 独立多目标 Strict 数据集训练记录
    _cmp_n_est = int(getattr(config, "PREDICTION_COMPARE_ML_N_EST", 40))

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]), "low": float(d["low"].iloc[t + 1]), "close": float(d["close"].iloc[t + 1])}
        _pstr = str(d["date"].iloc[t])          # P0-01：as-of 预测时点日期
        _dstr = str(d["date"].iloc[t + 1])      # 执行/标签日期（仅用于报告，不参与预测）
        _status = security_status.get_status(code, trade_date=_pstr)
        _rule = trading_rules.get_rule(code, trade_date=_pstr, reference_price=cur, status=_status)
        if getattr(_rule, "status_uncertain", False):
            status_uncertain_days += 1
            _uf = (getattr(_rule, "status_unknown_fields", "") or "").split(",")
            unknown_fields_seen.update(x for x in _uf if x)

        # P2-06/R5-P2-03：rolling_refit —— 判断是否需要重训
        need_train = (trained_until < 0) or (t - trained_until >= refit_interval)
        # 训练责任只属于 Compare：重训日前先训练一次，再把同一批模型用于当天和缓存。
        if need_train:
            from ..models.machine_learning import gbdt as _gbdt
            from .. import strict_pit_gate as _gate
            _any_new = False
            for _kind in _ml_kinds:
                _prev = (ml_models_cache or {}).get(_kind)
                try:
                    # 兼容：先走原 fit_models（生产环境对原始 DataFrame 会立即被 Strict Gate 拒绝，
                    # 不会真正训练；测试可 monkeypatch 之验证状态机）。被拒后回退多目标逐 Fold 训练。
                    _m = _gbdt.fit_models(sub, _kind)
                    _err = "fit_returned_none"
                except _gate.StrictPITGateError:
                    # 增量7：回退逐 Fold 多目标数据集 + 训练截止时间，训练真实 15 分位模型（无未来泄漏）
                    try:
                        from ..models import multitarget as _mt
                        _fold_cut = pd.to_datetime(d["date"].iloc[t]).strftime("%Y-%m-%d")
                        _ds = _mt.build_dataset_from_frame(sub, symbol=code, training_cutoff=_fold_cut,
                                                           fixture_mode=True, min_samples=40)
                        _models, _mani = _mt.train_and_persist_artifact(_ds, code, _kind, n_estimators=_cmp_n_est, purpose="backtest")
                        _m = _models
                        _err = "fit_returned_none"
                        model_folds[_kind].append({
                            "fold_id": "%s@%s" % (code, _fold_cut),
                            "training_cutoff": _fold_cut,
                            "matrix_fingerprint": _ds.get("matrix_fingerprint"),
                            "training_sample_count": _ds.get("n_train"),
                            "excluded_sample_count": 0,
                            "strict_gate_status": "frame_fixture_causal_cutoff",
                            "strict_pit_passed": False,
                            "artifact_purpose": "backtest",
                            "model_artifact_id": (_mani or {}).get("artifact_id"),
                        })
                    except Exception as _e2:
                        _m = None
                        _err = "%s: %s" % (type(_e2).__name__, str(_e2)[:160])
                except Exception as _e:
                    _m = None
                    _err = "%s: %s" % (type(_e).__name__, str(_e)[:160])
                if _m is not None:
                    ml_models_cache[_kind] = _m
                    last_ok_idx[_kind] = t
                    # P0-01-C：训练截止 = 预测时点 _pstr（不是执行日 _dstr）；追溯元数据一致截止到 t
                    _last_fold = (model_folds[_kind][-1] if model_folds[_kind] else {})
                    model_train_state[_kind].update(
                        train_status="success", trained_until=_pstr, stale_days=0, last_error=None,
                        training_cutoff=_pstr, training_sample_max_date=str(d["date"].iloc[t]),
                        training_dataset_fingerprint=_last_fold.get("matrix_fingerprint"),
                        model_artifact_id=_last_fold.get("model_artifact_id"),
                        feature_version=(_last_fold.get("feature_version") or None),
                        artifact_purpose="backtest")
                    model_train_counts[_kind] += 1
                    _any_new = True
                else:
                    # 训练失败：不得静默复用旧模型；有旧模型则标记 stale 并记录原因，无则 unavailable
                    if _prev is not None:
                        _sd = (t - last_ok_idx[_kind]) if last_ok_idx[_kind] >= 0 else None
                        model_train_state[_kind].update(train_status="stale", stale_days=_sd, last_error=_err)
                    else:
                        model_train_state[_kind].update(train_status="unavailable", last_error=_err)
            if _any_new:
                trained_until = t
                train_count += 1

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

    # R5-P2-03：模型级健康度 -> result_quality（模型缺失/训练失败不能无条件 complete）
    _statuses = [st["train_status"] for st in model_train_state.values()]
    _n_kinds = max(1, len(_ml_kinds))
    _n_unavailable = sum(1 for s in _statuses if s == "unavailable")
    _n_stale = sum(1 for s in _statuses if s == "stale")
    if _n_unavailable >= _n_kinds:
        model_quality = "degraded"          # 所有 ML 模型均不可用
    elif _n_unavailable > 0 or _n_stale > 0:
        model_quality = "partial"           # 部分模型缺失或正在使用过期模型
    else:
        model_quality = "complete"

    result_quality = "complete"
    if any(s == "incomplete" for s in per_target_status.values()):
        result_quality = "incomplete"
    elif success_rate < 0.80:
        result_quality = "incomplete"
    elif model_quality == "degraded":
        result_quality = "degraded"
    elif model_quality == "partial":
        result_quality = "partial"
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
        "ml_train_count_semantics": "训练批次数（每批训练 lightgbm+xgboost 两模型）",
        "ml_trained_until_idx": trained_until if trained_until >= 0 else None,
        # R5-P2-03：模型级训练状态/陈旧度/失败原因透明化
        "model_train_state": model_train_state,
        "model_train_counts": model_train_counts,
        "model_folds": model_folds,
        "model_quality": model_quality,
        "pit_audit": {
            "prediction_basis": "as_of_prediction_time",
            "rule_trade_date_policy": "prediction_time(t)",
            # P0-01-B：拆分明细
            "future_features_used_for_prediction": False,
            "future_security_status_used_for_prediction": False,
            "future_rule_used_for_prediction": False,
            "future_label_used_for_evaluation": True,
            "training_cutoff_policy": "training_cutoff == prediction_time(t), never t+1",
            "label_available_at_policy": "UNKNOWN unless trusted vendor publish / verified local capture evidence exists",
        },
    }
    metrics["_verdict"] = verdict
    metrics["_window"]["execution_status"] = overall
    repository.save_backtest(bid, code, overall, {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": overall, "backtest_mode": BACKTEST_MODE,
            "execution_status": overall, "result_quality": result_quality, "metrics": metrics}
