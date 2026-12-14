"""独立 Walk-Forward 回测（统计基准）。不复用 strategies.py 的选股信号回测。

每个历史预测日 t：仅用 df[:t+1]（当时可见数据）预测 t+1 的 high/low/close，
与真实值比较；严格时间隔离，无未来泄漏。

P1-06：显式记录 attempted/succeeded/skipped（失败日期+原因），
       _meta 区分「计划测试日」与「有效预测数」；有效样本不足则 status=incomplete。
指标：点估计(P50) MAE/RMSE/NMAE/方向准确率；区间 Pinball/覆盖率/宽度。
"""
from __future__ import annotations

import numpy as np

from .. import config, repository, data_adapter, trading_rules, security_status
from ..calibration import conformal
from ..models.statistical.baseline import predict_statistical

_Q = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")


def _point_metrics(pairs):
    """pairs: list of (pred_p50, actual)。"""
    if not pairs:
        return {"n": 0, "mae": None, "rmse": None, "nmae": None}
    errs = np.array([p - a for p, a in pairs], dtype=float)
    acts = np.array([a for _, a in pairs], dtype=float)
    mae = float(np.mean(np.abs(errs)))
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    denom = float(np.mean(np.abs(acts))) or 1.0
    return {"n": len(pairs), "mae": round(mae, 5), "rmse": round(rmse, 5),
            "nmae": round(mae / denom, 5)}


def _quant_metrics(records):
    """records: list of (actual, {p10..p90})。返回 pinball/覆盖率/宽度。"""
    if not records:
        return {}
    pin = []
    cov80, cov50, widths = [], [], []
    for actual, qd in records:
        for q, k in zip(_Q, _QK):
            py = qd[k]
            d = actual - py
            pin.append(q * d if d >= 0 else (1 - q) * (-d))
        cov80.append(1 if qd["p10"] <= actual <= qd["p90"] else 0)
        cov50.append(1 if qd["p25"] <= actual <= qd["p75"] else 0)
        widths.append(qd["p90"] - qd["p10"])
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

    pt = {m: {"high": [], "low": [], "close": [], "dir": []}
          for m in ("statistical_mc", "atr_baseline", "naive")}
    qr = {"high": [], "low": [], "close": []}   # mc 分位记录

    planned = n - 1 - start
    succeeded = 0
    skipped = []
    status_uncertain_days = 0

    for t in range(start, n - 1):
        sub = d.iloc[:t + 1]
        cur = float(d["close"].iloc[t])
        act = {"high": float(d["high"].iloc[t + 1]),
               "low": float(d["low"].iloc[t + 1]),
               "close": float(d["close"].iloc[t + 1])}
        _dstr = str(d["date"].iloc[t + 1])
        # P1-02：按每个预测日 trade_date 读取状态（历史无权威逐日源->未知，如实标注，不充当"确定"）
        _status = security_status.get_status(code, trade_date=_dstr)
        _rule = trading_rules.get_rule(code, trade_date=_dstr, reference_price=cur, status=_status)
        if getattr(_rule, "status_uncertain", False):
            status_uncertain_days += 1
        try:
            r = predict_statistical(sub, code, mc_sims=mc_sims, rule=_rule)
        except Exception as e:  # noqa  (P1-06：不再静默 continue，记录失败)
            skipped.append({"date": str(d["date"].iloc[t + 1]),
                            "reason": "%s: %s" % (type(e).__name__, e)})
            continue
        succeeded += 1
        for tgt in ("high", "low", "close"):
            pt["statistical_mc"][tgt].append((r["targets"][tgt]["p50"], act[tgt]))
            qr[tgt].append((act[tgt], r["targets"][tgt]))
        pc = r["targets"]["close"]["p50"]
        pt["statistical_mc"]["dir"].append(
            (1 if pc > cur else (-1 if pc < cur else 0),
             1 if act["close"] > cur else (-1 if act["close"] < cur else 0)))
        ab = r["baselines"]["atr_baseline"]
        nv = r["baselines"]["naive"]
        for tgt in ("high", "low", "close"):
            pt["atr_baseline"][tgt].append((ab[tgt], act[tgt]))
            pt["naive"][tgt].append((nv[tgt], act[tgt]))

    metrics = {}
    for m in pt:
        mm = {}
        for tgt in ("high", "low", "close"):
            mm[tgt] = _point_metrics(pt[m][tgt])
        if pt[m]["dir"]:
            dirs = pt[m]["dir"]
            corr = sum(1 for p, a in dirs if p == a and p != 0)
            tot = sum(1 for p, a in dirs if p != 0)
            mm["dir_acc"] = round(corr / tot, 4) if tot else None
        metrics[m] = mm
    for tgt in ("high", "low", "close"):
        metrics["statistical_mc"][tgt].update(_quant_metrics(qr[tgt]))

    # P2-09：共形区间校准（按时间拆分校准/评估窗口），报告名义 vs 校准后覆盖率/区间宽度/校准样本数
    _cal = {}
    for tgt in ("high", "low", "close"):
        recs = qr[tgt]
        if len(recs) < config.PREDICTION_CALIBRATION_MIN_SAMPLES * 2:
            _cal[tgt] = {"status": "insufficient", "n": len(recs)}
            continue
        ncal = max(config.PREDICTION_CALIBRATION_MIN_SAMPLES, int(len(recs) * 0.4))
        calib = [(a, qd["p10"], qd["p90"]) for a, qd in recs[:ncal]]
        evalset = [(a, qd["p10"], qd["p90"]) for a, qd in recs[ncal:]]
        qhat = conformal.conformal_qhat(calib, alpha=config.PREDICTION_CALIBRATION_ALPHA)
        if qhat is None:
            _cal[tgt] = {"status": "no_qhat", "n": len(recs)}
            continue
        rep_c = conformal.calibrate_coverage(evalset, qhat)
        if rep_c:
            block = {"level": "80", "qhat": round(qhat, 4), "n_calib": ncal,
                     "n_eval": rep_c["n"],
                     "nominal_coverage": rep_c["nominal_coverage"],
                     "calibrated_coverage": rep_c["calibrated_coverage"],
                     "nominal_width": rep_c["nominal_width"],
                     "calibrated_width": rep_c["calibrated_width"]}
            metrics["statistical_mc"][tgt]["calibration"] = block
            repository.upsert_calibration(code, tgt, "80", float(qhat), int(ncal))
            _cal[tgt] = block
    metrics["_calibration"] = _cal

    coverage = round(succeeded / planned, 4) if planned else 0.0
    incomplete = succeeded < config.PREDICTION_MIN_BACKTEST_VALID
    metrics["_meta"] = {
        "planned_days": int(planned), "valid_days": int(succeeded),
        "coverage": coverage, "mc_sims": mc_sims,
        "skipped_count": len(skipped), "skipped": skipped[:50],
        "incomplete": bool(incomplete),
        "rule_status_uncertain_days": int(status_uncertain_days),
        "rule_status_incomplete": bool(status_uncertain_days > 0),
        "rule_status_note": "历史ST/IPO/退市状态无权威逐日源，规则为板块近似(qfq)口径，含未知状态日 %d/%d；结果仅供参考，非完整交易规则校验" % (status_uncertain_days, succeeded),
    }
    status = "incomplete" if incomplete else "done"
    repository.save_backtest(bid, code, status, {"days": days, "mc_sims": mc_sims}, metrics)
    return {"id": bid, "code": code, "status": status, "metrics": metrics}
