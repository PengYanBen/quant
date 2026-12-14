"""多模型样本外 walk-forward 对比（P1-03 / P1-06 / P1-08 / P2-05）。

让 statistical_mc / atr_baseline / naive / lightgbm / xgboost / ensemble head-to-head，统一指标比较。

P1-03：不再直接调用 gbdt/ensemble 绕过约束；每个历史预测日统经 runner.predict_equity_bundle：
       statistical、LightGBM、XGBoost、ensemble 全部走 finalize_targets 施加同一涨跌停约束，
       使 Compare 反映线上 runner 的真实输出质量，各模型在相同交易制度下公平比较。
P1-02：每个预测日按 trade_date 取历史制度版本规则（security_status 快照取一次，历史不查网络）。
P1-06：记录各模型逐日成功/失败与覆盖率；主对比用「共同成功日期集合」。
P1-08：融合优劣以「预指定独立基准(PREDICTION_REFERENCE_MODEL)」为对照，规避在测试集挑最佳。
P2-05：incomplete 判定对 high/low/close 三目标分别判定，整体取 min（任一目标样本不足即 incomplete）。
"""
from __future__ import annotations

import numpy as np

from .. import config, data_adapter, repository, trading_rules, security_status
from ..models.runner import predict_equity_bundle

_Q = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")
_MODELS = ["statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble"]
_QMODELS = ("statistical_mc", "lightgbm", "xgboost", "ensemble")
_TARGETS = ("high", "low", "close")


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
    point = {mk: {t: {} for t in _TARGETS} for mk in _MODELS}
    quant = {mk: {t: {} for t in _TARGETS} for mk in _QMODELS}

    # P1-02：逐预测日读取状态（历史无权威逐日源->未知，如实标注，不充当"确定"）
    status_uncertain_days = 0

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        dstr = str(d["date"].iloc[t + 1])
        cur_t = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]),
               "low": float(d["low"].iloc[t + 1]),
               "close": float(d["close"].iloc[t + 1])}
        # P1-02/P1-03：按预测日取当时制度规则，再走统一后处理（统计+ML+融合同一约束）
        _status = security_status.get_status(code, trade_date=dstr)
        rule = trading_rules.get_rule(code, trade_date=dstr, reference_price=cur_t, status=_status)
        if getattr(rule, "status_uncertain", False):
            status_uncertain_days += 1
        try:
            bundle, _ = predict_equity_bundle(sub, code, rule, mc_sims=mc_sims)
        except Exception:
            bundle = {}

        r = bundle.get("statistical_mc") if (bundle.get("statistical_mc") or {}).get("available") else None
        if r is not None:
            for tgt in _TARGETS:
                point["statistical_mc"][tgt][dstr] = (r["targets"][tgt]["p50"], act[tgt])
                quant["statistical_mc"][tgt][dstr] = (act[tgt], r["targets"][tgt])
            ab = r["baselines"]["atr_baseline"]
            nv = r["baselines"]["naive"]
            for tgt in _TARGETS:
                point["atr_baseline"][tgt][dstr] = (ab[tgt], act[tgt])
                point["naive"][tgt][dstr] = (nv[tgt], act[tgt])

        for mk in ("lightgbm", "xgboost", "ensemble"):
            res = bundle.get(mk) or {"available": False}
            if res.get("available") and res.get("targets"):
                for tgt in _TARGETS:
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
        for tgt in _TARGETS:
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
    for tgt in _TARGETS:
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
                                   (ref, scores[ref], len(cd), scores["ensemble"]))
        else:
            v["fusion_better"] = None
            v["conclusion"] = "融合或预指定基准在共同日期上数据不足，未做更优判定"
        verdict[tgt] = v

    common_counts = {tgt: len(common_dates(tgt)) for tgt in _TARGETS}
    # P2-05：逐目标判定，整体取 min（任一目标样本不足即整体 incomplete）
    per_target_status = {tgt: ("done" if common_counts.get(tgt, 0) >= config.PREDICTION_MIN_BACKTEST_VALID
                               else "incomplete") for tgt in _TARGETS}
    overall = "done" if all(s == "done" for s in per_target_status.values()) else "incomplete"
    metrics["_window"] = {
        "planned_days": int(planned), "models": _MODELS, "active_models": active,
        "common_dates": common_counts, "reference_model": ref, "mc_sims": mc_sims,
        "per_target_status": per_target_status, "rule_id_last": rule.rule_id if 'rule' in dir() else None,
        "status_rule": "对 high/low/close 分别判定，整体取 min（P2-05）",
        "rule_status_uncertain_days": int(status_uncertain_days),
        "rule_status_incomplete": bool(status_uncertain_days > 0),
        "rule_status_note": "历史ST/IPO/退市状态无权威逐日源，规则为板块近似(qfq)口径，含未知状态日 %d；结果仅供参考，非完整交易规则校验" % status_uncertain_days,
    }
    metrics["_verdict"] = verdict
    repository.save_backtest(bid, code, overall,
                             {"days": days, "mc_sims": mc_sims, "mode": "compare"}, metrics)
    return {"id": bid, "code": code, "status": overall, "metrics": metrics}
