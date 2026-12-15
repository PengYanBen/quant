"""多周期历史时点预测引擎（Multi-Horizon Point-in-Time）。

核心概念
--------
- 六周期独立标签：label_return = close[t+N] / close[t] - 1（收盘到收盘，N=trading_days）。
- 标签成熟：样本在第 i 根的 T+N 标签于 target_date(i)=next_trading_day(date[i], N) 收盘后才可用。
  只有 target_date(i) <= base_date 的样本，才允许进入模式 B（严格历史）在该基准日的训练/统计。
- 模式 A（current_model_replay）：用「当前」经验分布（全量已成熟样本，可能含基准日之后的数据）
  从 base_close 外推。**非严格历史回测**（模型/分布本身含未来信息），is_strict_backtest=False。
- 模式 B（strict_point_in_time）：只用 label 在 base_date 之前已成熟的样本；特征与数据严格截断到 base_date。
  is_strict_backtest 仅在数据时点与成熟度约束全部满足时为 True，否则如实标记受限。

诚实边界（详见 docs/POINT_IN_TIME_DATA_POLICY.md）
------------------------------------------------
- 本实现仅依赖「前复权日线（price-only）」；价格类统计模型可满足 PIT 约束。
- 基本面 / 新闻 / 行业成分 / ST 历史 / 指数成分等无历史版本，故严格历史模拟目前只对价格类模型成立；
  引入这些特征需外部 PIT 数据源（当前系统标记为 data_vintage_status=price_only_qfq）。
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import pandas as pd

from . import config, data_adapter, mh_repository, horizons as horizons_mod
from . import trading_calendar as tcal

QL = (0.10, 0.25, 0.50, 0.75, 0.90)
_QKEYS = ("p10", "p25", "p50", "p75", "p90")

MODE_A = "current_model_replay"   # 当前模型回看
MODE_B = "strict_point_in_time"   # 严格历史模拟
_MODE_ALIASES = {
    "mode_a": MODE_A, "a": MODE_A, "current_replay": MODE_A, "current_model_replay": MODE_A,
    "current model replay": MODE_A, "当前模型回看": MODE_A, "回看": MODE_A,
    "mode_b": MODE_B, "b": MODE_B, "strict": MODE_B, "strict_pit": MODE_B,
    "strict_point_in_time": MODE_B, "严格历史模拟": MODE_B, "严格": MODE_B,
}


def normalize_mode(mode) -> str:
    m = str(mode or MODE_A).strip().lower()
    if m in _MODE_ALIASES:
        return _MODE_ALIASES[m]
    if str(mode) in _MODE_ALIASES:
        return _MODE_ALIASES[str(mode)]
    raise ValueError("未知预测模式: %s（可选 current_model_replay / strict_point_in_time）" % mode)


def _clip(x, lo=0.0, hi=1.0):
    try:
        return float(min(hi, max(lo, x)))
    except Exception:
        return lo


def _d(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


# ---------------------------------------------------------------
# 数据/日期解析
# ---------------------------------------------------------------
def resolve_base_index(df: pd.DataFrame, base_date=None):
    """返回 (base_index, base_date_str)。base_date 为 None 时取最后一根（最近交易日）。"""
    if df is None or len(df) == 0:
        raise ValueError("无可用行情数据")
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    if base_date is None or str(base_date).strip() == "":
        return len(df) - 1, dates[-1]
    bd = _d(base_date)
    if bd > dates[-1]:
        raise ValueError("基准日期 %s 晚于已有行情最新日期 %s，不能用未来日期做历史预测" % (bd, dates[-1]))
    if bd not in dates:
        # 非该股交易日或数据缺失
        raise ValueError("基准日期 %s 不在可用交易日范围内（%s ~ %s）" % (bd, dates[0], dates[-1]))
    return dates.index(bd), bd


def _forward_samples(df: pd.DataFrame, N: int, upto_index: int):
    """构造 base 索引 i∈[0, upto_index-N] 的 N 日前向样本。

    返回 dict: base_idx(list), rets, mfes(最大有利变动), maes(最大不利变动), base_dates(list)
    - ret = close[i+N]/close[i] - 1
    - mfe = max(high[i+1..i+N])/close[i] - 1
    - mae = min(low[i+1..i+N])/close[i] - 1
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    max_i = int(upto_index) - int(N)
    rets, mfes, maes, base_idx, base_dates = [], [], [], [], []
    for i in range(0, max_i + 1):
        bc = close[i]
        if bc <= 0 or not np.isfinite(bc):
            continue
        tc = close[i + N]
        if not np.isfinite(tc):
            continue
        rets.append(tc / bc - 1.0)
        hi = float(np.nanmax(high[i + 1:i + N + 1]))
        lo = float(np.nanmin(low[i + 1:i + N + 1]))
        mfes.append(hi / bc - 1.0)
        maes.append(lo / bc - 1.0)
        base_idx.append(i)
        base_dates.append(dates[i])
    return {"base_idx": base_idx,
            "rets": np.asarray(rets, dtype=float),
            "mfes": np.asarray(mfes, dtype=float),
            "maes": np.asarray(maes, dtype=float),
            "base_dates": base_dates}


def _conformal_interval(rets: np.ndarray, alpha: float = 0.20):
    """split-conformal：train(前70%) 定名义[p10,p90]，holdout(后30%) 估非一致性，扩 qhat。

    返回 dict 或 None（样本不足 <40）。真实统计，非臆造。
    """
    n = len(rets)
    if n < 40:
        return None
    split = int(n * 0.7)
    train, hold = rets[:split], rets[split:]
    if len(train) < 20 or len(hold) < 8:
        return None
    p10 = float(np.quantile(train, 0.10)); p90 = float(np.quantile(train, 0.90))
    scores = np.array([max(p10 - r, r - p90) for r in hold], dtype=float)
    level = min(1.0, math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    qhat = float(max(0.0, np.quantile(scores, level)))
    cal_p10 = p10 - qhat; cal_p90 = p90 + qhat
    cov = float(np.mean([(cal_p10 <= r <= cal_p90) for r in hold]))
    return {"train_p10": round(p10, 4), "train_p90": round(p90, 4), "qhat": round(qhat, 4),
            "cal_p10": round(cal_p10, 4), "cal_p90": round(cal_p90, 4),
            "holdout_coverage": round(cov, 4), "n_calib": int(len(scores)), "alpha": alpha}


def _confidence(sample_count, min_samples, p10, p90, flat_th):
    """启发式置信度 ∈[0,1]（非校准概率）。综合样本充足度与区间相对离散度。"""
    width = float(p90 - p10)
    disp = width / max(1e-6, 6.0 * flat_th)
    tight = _clip(1.0 - disp)
    sample_score = _clip(sample_count / max(1.0, min_samples * 1.5))
    return round(_clip(0.5 * tight + 0.5 * sample_score), 3)


# ---------------------------------------------------------------
# 单周期预测
# ---------------------------------------------------------------
def compute_horizon_prediction(df, code, name, base_index, hcfg, mode, dq):
    N = int(hcfg["trading_days"])
    hid = hcfg["horizon_id"]
    flat_th = float(hcfg["flat_threshold"])
    min_samples = int(hcfg["minimum_training_samples"])
    base_date = _d(df["date"].iloc[base_index])
    base_close = float(df["close"].iloc[base_index])
    target_date = tcal.next_trading_day(base_date, N)

    # 可用样本截止索引：模式 B 严格到 base（label 已成熟）；模式 A 用全量（含未来）
    if mode == MODE_B:
        upto = base_index
    else:
        upto = len(df) - 1
    samp = _forward_samples(df, N, upto)
    rets = samp["rets"]
    sample_count = int(len(rets))

    res = {
        "horizon": hid, "trading_days": N, "base_date": base_date, "target_date": target_date,
        "current_close": round(base_close, 3), "name": name, "code": str(code),
        "model_name": "horizon_statistical", "model_version": str(config.PREDICTION_MODEL_VERSION),
        "prediction_mode": mode,
        "is_strict_backtest": bool(mode == MODE_B),
        "sample_count": sample_count, "minimum_training_samples": min_samples,
        "flat_threshold": flat_th,
        "training_cutoff_date": (samp["base_dates"][-1] if samp["base_dates"] else None),
        "feature_cutoff_date": base_date,
        "data_vintage_status": ("price_only_qfq" if str(getattr(dq, "adjust", "")).lower() == "qfq"
                                else "unverified"),
        "data_quality": (dq.to_dict() if hasattr(dq, "to_dict") else {"ok": bool(getattr(dq, "ok", False))}),
        "error": None,
    }

    # 未来泄漏守卫文案
    if mode == MODE_B:
        res["future_leakage_guard"] = "only_matured_samples<=base_date;features_truncated_to_base"
    else:
        res["future_leakage_guard"] = "current_model_distribution_includes_post_base_data(非严格)"

    if sample_count < min_samples:
        res.update({
            "model_status": "insufficient_training_data",
            "expected_return": None, "predicted_target_price": None,
            "ret_lower": None, "ret_upper": None, "price_lower": None, "price_upper": None,
            "prob_up": None, "prob_down": None, "prob_flat": None,
            "confidence_score": None, "expected_mfe": None, "expected_mae": None,
            "risk_reward_ratio": None,
            "calibration_status": "not_calibrated", "calibration_applied": False,
            "calibration_error": None,
            "error": "insufficient_training_data: 已成熟样本 %d < 下限 %d" % (sample_count, min_samples),
        })
        # 严格模式下样本不足 -> 不能声称严格回测
        res["is_strict_backtest"] = False
        return res

    p10, p25, p50, p75, p90 = (float(np.quantile(rets, q)) for q in QL)
    expected_return = p50
    ret_lower, ret_upper = p10, p90
    price_lower = base_close * (1 + ret_lower)
    price_upper = base_close * (1 + ret_upper)
    target_price = base_close * (1 + expected_return)

    prob_up = float(np.mean(rets > flat_th))
    prob_down = float(np.mean(rets < -flat_th))
    prob_flat = max(0.0, 1.0 - prob_up - prob_down)

    expected_mfe = float(np.mean(samp["mfes"])) if len(samp["mfes"]) else None
    expected_mae = float(np.mean(samp["maes"])) if len(samp["maes"]) else None
    risk_reward = (round(expected_mfe / abs(expected_mae), 3)
                   if (expected_mfe is not None and expected_mae not in (None, 0)) else None)

    confidence = _confidence(sample_count, min_samples, p10, p90, flat_th)

    # 校准（split-conformal）；失败则 fail-closed -> 保留名义区间并标注
    cal = _conformal_interval(rets, alpha=float(hcfg.get("calibration_config", {}).get("alpha", 0.20)))
    if cal is not None:
        ret_lower, ret_upper = cal["cal_p10"], cal["cal_p90"]
        price_lower = base_close * (1 + ret_lower)
        price_upper = base_close * (1 + ret_upper)
        calib_status, calib_applied, calib_error = "split_conformal", True, None
    else:
        calib_status, calib_applied, calib_error = "nominal_p10_p90_insufficient_for_conformal", False, \
            "calibration_skipped: matured_samples<40"

    res.update({
        "model_status": "ok",
        "expected_return": round(expected_return, 5),
        "predicted_target_price": round(target_price, 3),
        "ret_lower": round(ret_lower, 5), "ret_upper": round(ret_upper, 5),
        "price_lower": round(price_lower, 3), "price_upper": round(price_upper, 3),
        "prob_up": round(prob_up, 4), "prob_down": round(prob_down, 4), "prob_flat": round(prob_flat, 4),
        "confidence_score": confidence,
        "expected_mfe": (round(expected_mfe, 5) if expected_mfe is not None else None),
        "expected_mae": (round(expected_mae, 5) if expected_mae is not None else None),
        "risk_reward_ratio": risk_reward,
        "calibration_status": calib_status, "calibration_applied": calib_applied,
        "calibration_error": calib_error, "calibration_detail": cal,
    })
    return res


# ---------------------------------------------------------------
# 多周期跑批
# ---------------------------------------------------------------
def _run_key(base_date, mode, horizon_ids, codes):
    payload = {"base_date": base_date, "mode": mode,
               "horizons": sorted(horizon_ids), "codes": sorted(codes)}
    import json
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_multi_horizon(codes, base_date=None, horizon_ids=None, mode=MODE_A, history_days=None):
    """对一批股票在 base_date（默认最近交易日）上运行多周期预测，落库并返回结果。"""
    mode = normalize_mode(mode)
    hcfgs = horizons_mod.resolve_horizons(horizon_ids)
    hid_list = [h["horizon_id"] for h in hcfgs]
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    if not codes:
        raise ValueError("symbols 不能为空")

    rkey = _run_key(base_date, mode, hid_list, codes)
    existing = mh_repository.find_run(rkey)
    if existing and existing.get("status") == "done":
        # 幂等：同一请求已完成，直接返回已有快照
        preds = mh_repository.list_mh_predictions(page=1, page_size=500)
        return {"run_id": existing["run_id"], "reused": True, "mode": mode,
                "base_date": base_date, "horizons": hid_list, "results": [], "note": "reused_completed_run"}

    run_id = mh_repository.new_id("mhrun")
    mh_repository.save_run({
        "run_id": run_id, "run_key": rkey, "base_date": base_date, "prediction_mode": mode,
        "horizons": hid_list, "symbols": codes, "status": "running",
        "is_strict_backtest": (mode == MODE_B), "started_at": time.time(),
    })

    results = []
    errors = []
    try:
        for code in codes:
            entry = {"code": code, "name": None, "base_date": None, "mode": mode, "horizons": {}, "error": None}
            df, dq = data_adapter.load_history(code, days=history_days)
            if not getattr(dq, "ok", False):
                entry["error"] = "data_quality: %s" % (getattr(dq, "reason", "不可用"))
                errors.append({"code": code, "error": entry["error"]})
                results.append(entry)
                continue
            try:
                base_index, actual_base = resolve_base_index(df, base_date)
            except Exception as e:
                entry["error"] = str(e); errors.append({"code": code, "error": str(e)})
                results.append(entry); continue
            entry["base_date"] = actual_base
            # 名称
            try:
                from .. import services
                entry["name"] = services.stock_name(code)
            except Exception:
                entry["name"] = code
            for hcfg in hcfgs:
                try:
                    r = compute_horizon_prediction(df, code, entry["name"], base_index, hcfg, mode, dq)
                except Exception as e:  # 单周期失败不影响其它周期
                    r = {"horizon": hcfg["horizon_id"], "trading_days": hcfg["trading_days"],
                         "base_date": actual_base, "model_status": "error",
                         "error": "%s: %s" % (type(e).__name__, e), "is_strict_backtest": False,
                         "prediction_mode": mode, "calibration_applied": False}
                entry["horizons"][hcfg["horizon_id"]] = r
                # 落库快照（幂等：symbol+base+horizon+mode 唯一）
                try:
                    mh_repository.save_prediction({
                        "run_id": run_id, "symbol": code, "name": entry["name"],
                        "base_date": r.get("base_date"), "horizon": r.get("horizon"),
                        "trading_days": r.get("trading_days"), "target_date": r.get("target_date"),
                        "model_name": r.get("model_name"), "model_version": r.get("model_version"),
                        "expected_return": r.get("expected_return"),
                        "predicted_target_price": r.get("predicted_target_price"),
                        "ret_lower": r.get("ret_lower"), "ret_upper": r.get("ret_upper"),
                        "price_lower": r.get("price_lower"), "price_upper": r.get("price_upper"),
                        "prob_up": r.get("prob_up"), "prob_down": r.get("prob_down"),
                        "prob_flat": r.get("prob_flat"), "confidence_score": r.get("confidence_score"),
                        "expected_mfe": r.get("expected_mfe"), "expected_mae": r.get("expected_mae"),
                        "risk_reward_ratio": r.get("risk_reward_ratio"),
                        "model_status": r.get("model_status"),
                        "calibration_status": r.get("calibration_status"),
                        "calibration_applied": r.get("calibration_applied"),
                        "is_strict_backtest": r.get("is_strict_backtest"),
                        "prediction_mode": mode, "data_vintage_status": r.get("data_vintage_status"),
                        "training_cutoff_date": r.get("training_cutoff_date"),
                        "payload": r,
                    })
                except Exception as _save_err:  # 不静默：记录到 entry，避免"看似成功却未落库"
                    entry.setdefault("save_errors", []).append(
                        "%s/%s: %s" % (code, hcfg["horizon_id"], type(_save_err).__name__))
            results.append(entry)
        mh_repository.finish_run(run_id, "done", completed_at=time.time(),
                                 data_cutoff=(results[0]["base_date"] if results else None))
    except Exception as e:
        mh_repository.finish_run(run_id, "error", completed_at=time.time(), error_message=str(e)[:300])
        raise

    all_strict = all(
        h.get("is_strict_backtest") for entry in results for h in entry.get("horizons", {}).values()
        if h.get("model_status") in ("ok", "insufficient_training_data")
    ) if mode == MODE_B else False
    return {"run_id": run_id, "reused": False, "mode": mode, "base_date": base_date or (results[0]["base_date"] if results else None),
            "horizons": hid_list, "is_strict_backtest": bool(all_strict and mode == MODE_B),
            "results": results, "errors": errors}


# ---------------------------------------------------------------
# 兑现 / 评估
# ---------------------------------------------------------------
def _dir_correct(pred_ret, actual_ret, flat_th):
    pred_flat = abs(pred_ret) <= flat_th if pred_ret is not None else True
    act_flat = abs(actual_ret) <= flat_th
    if act_flat:
        return None  # 实际横盘不计方向
    if pred_ret is None:
        return None
    return (pred_ret > 0) == (actual_ret > 0)


def settle_pending(codes=None, limit=200):
    """结算已到期多周期预测（幂等）。返回 {settled, pending, skipped:[{...}]} 统计。"""
    pending = mh_repository.list_pending_predictions(limit=limit)
    settled = 0
    skipped = []
    cache = {}
    today = pd.Timestamp.today().normalize()
    for p in pending:
        code = p["symbol"]; target_date = p["target_date"]
        if codes and code not in codes:
            continue
        if not target_date:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "no_target_date"}); continue
        # 目标日未到（按今天判断，避免把未来行情当已兑现）
        if pd.Timestamp(target_date) > today:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "not_due"}); continue
        if code not in cache:
            try:
                cache[code] = data_adapter.load_history(code, check_fresh=False)
            except Exception as e:
                cache[code] = (None, None)
        df, dq = cache[code]
        if df is None or len(df) == 0:
            mh_repository.save_outcome({"prediction_id": p["prediction_id"], "symbol": code,
                "horizon": p["horizon"], "base_date": p["base_date"], "target_date": target_date,
                "outcome_status": "no_data", "data_source": None})
            skipped.append({"prediction_id": p["prediction_id"], "reason": "no_data"}); continue
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
        if p["base_date"] not in dates or target_date not in dates:
            mh_repository.save_outcome({"prediction_id": p["prediction_id"], "symbol": code,
                "horizon": p["horizon"], "base_date": p["base_date"], "target_date": target_date,
                "outcome_status": "missing_bar", "data_source": (getattr(dq, "source", None))})
            skipped.append({"prediction_id": p["prediction_id"], "reason": "missing_bar"}); continue
        bi = dates.index(p["base_date"]); ti = dates.index(target_date)
        if ti <= bi:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "bad_window"}); continue
        base_close = float(df["close"].iloc[bi]); act_close = float(df["close"].iloc[ti])
        actual_return = act_close / base_close - 1.0
        hi = float(df["high"].iloc[bi + 1:ti + 1].max()); lo = float(df["low"].iloc[bi + 1:ti + 1].min())
        actual_mfe = hi / base_close - 1.0; actual_mae = lo / base_close - 1.0
        hcfg = horizons_mod.get_horizon(p["horizon"]) or {}
        flat_th = float(hcfg.get("flat_threshold", 0.005))
        pred_ret = p["expected_return"]
        pred_err = (abs(pred_ret - actual_return) if pred_ret is not None else None)
        dc = _dir_correct(pred_ret, actual_return, flat_th)
        mh_repository.save_outcome({
            "prediction_id": p["prediction_id"], "run_id": p["run_id"], "symbol": code,
            "horizon": p["horizon"], "base_date": p["base_date"], "target_date": target_date,
            "actual_target_date": target_date, "actual_close": round(act_close, 3),
            "actual_return": round(actual_return, 5), "pred_return": pred_ret,
            "pred_error": (round(pred_err, 5) if pred_err is not None else None),
            "direction_correct": dc, "actual_mfe": round(actual_mfe, 5), "actual_mae": round(actual_mae, 5),
            "outcome_status": "settled", "data_source": getattr(dq, "source", None),
            "settled_at": time.time()})
        settled += 1
    return {"settled": settled, "pending_seen": len(pending), "skipped": skipped}


def evaluate_multi_horizon(horizon=None, mode=None, start_date=None, end_date=None):
    """按周期统计已兑现预测的表现。区分方向准确率与收益表现。"""
    if horizon:
        horizon = str(horizon).replace(" ", "+").upper()
    rows = mh_repository.list_outcomes(horizon=horizon, status="settled",
                                       start_date=start_date, end_date=end_date, limit=2000)
    by_h = {}
    for r in rows:
        by_h.setdefault(r["horizon"], []).append(r)
    out = {}
    for hid, rs in by_h.items():
        errs = [r["pred_error"] for r in rs if r["pred_error"] is not None]
        rets = [r["actual_return"] for r in rs if r["actual_return"] is not None]
        dirs = [r["direction_correct"] for r in rs if r["direction_correct"] is not None]
        preds = [r["pred_return"] for r in rs if r["pred_return"] is not None]
        wins = [1 if (r["actual_return"] or 0) > 0 else 0 for r in rs if r["actual_return"] is not None]
        brier = None
        # Brier(方向)：用 prob_up（未存则跳过）
        out[hid] = {
            "n": len(rs),
            "direction_samples": len(dirs),
            "direction_accuracy": round(sum(1 for d in dirs if d) / len(dirs), 4) if dirs else None,
            "mae": round(float(np.mean(errs)), 5) if errs else None,
            "rmse": round(float(np.sqrt(np.mean(np.square(errs)))), 5) if errs else None,
            "avg_actual_return": round(float(np.mean(rets)), 5) if rets else None,
            "avg_pred_return": round(float(np.mean(preds)), 5) if preds else None,
            "win_rate_actual_pos": round(sum(wins) / len(wins), 4) if wins else None,
            "brier_direction": brier,
        }
    return {"ok": True, "by_horizon": out, "total_outcomes": len(rows)}


def available_dates_for(code="600000", start_date=None, end_date=None, history_days=None):
    df, dq = data_adapter.load_history(code, days=history_days, check_fresh=False)
    if not getattr(dq, "ok", False):
        return {"ok": False, "error": getattr(dq, "reason", "数据不可用"), "dates": []}
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    if start_date:
        dates = [d for d in dates if d >= _d(start_date)]
    if end_date:
        dates = [d for d in dates if d <= _d(end_date)]
    return {"ok": True, "code": str(code), "count": len(dates),
            "min_date": (dates[0] if dates else None), "max_date": (dates[-1] if dates else None),
            "dates": dates, "calendar_source": tcal.calendar_source(),
            "latest": (dates[-1] if dates else None)}
