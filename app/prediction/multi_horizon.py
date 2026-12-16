"""多周期历史时点预测引擎（Multi-Horizon Point-in-Time）。

审查整改要点（多周期 round）：
- P1-02：前向标签按【交易所交易日历】目标日与个股 K 线按日期 join，而非“个股第 N 根 K 线”；
  目标日缺 K 线（停牌/缺行）→ 该样本标记 unavailable（跳过并计数），保证“预测目标日/标签成熟日/兑现日”三者同一定义。
- P1-03：把统计基线如实命名 `historical_return_baseline`，并附 `interpretation`（prob_up=历史样本上涨频率，非条件概率；confidence=统计稳定度启发式）。
- P1-04：新增 `validate_pit_eligibility()`，严格标记综合检查模式/数据质量/复权/日历权威性与覆盖/样本成熟度；
  空结果或任一不满足 → is_strict_backtest=False，并返回 `strict_eligibility_reasons`。
- P1-05：幂等复用分支用 `get_predictions_by_run_id` 重建完整 results；run_key 使用解析后的实际基准日。
- P1-06：结算区分可重试/终态，临时缺数据不永久排除；结算前校验 dq.ok。
- P1-07：评估按 prediction_mode 强制分组隔离 A/B，并从已存 prob_up 计算 Brier。
- P2-04：Conformal 改为 train/calib/test 三段，calib 定 qhat、test 做独立样本外覆盖率（OOS）。
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from . import config, data_adapter, mh_repository, horizons as horizons_mod
from . import trading_calendar as tcal

QL = (0.10, 0.25, 0.50, 0.75, 0.90)

MODE_A = "current_model_replay"
MODE_B = "strict_point_in_time"
_MODE_ALIASES = {
    "mode_a": MODE_A, "a": MODE_A, "current_replay": MODE_A, "current_model_replay": MODE_A,
    "current model replay": MODE_A, "当前模型回看": MODE_A, "回看": MODE_A,
    "mode_b": MODE_B, "b": MODE_B, "strict": MODE_B, "strict_pit": MODE_B,
    "strict_point_in_time": MODE_B, "严格历史模拟": MODE_B, "严格": MODE_B,
}
_INTERPRETATION = {
    "expected_return": "历史样本 N 日收益中位数 P50（基线，非当前状态条件预测）",
    "prob_up": "历史样本上涨频率（无条件，非当前状态条件概率）",
    "prob_down": "历史样本下跌频率（无条件）",
    "prob_flat": "历史样本横盘频率（无条件）",
    "confidence_score": "统计稳定度启发式（非经校准的预测置信度）",
    "expected_mfe": "历史 N 日窗口内最大有利变动均值（基线）",
    "expected_mae": "历史 N 日窗口内最大不利变动均值（基线）",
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


def _data_fingerprint(dq, df):
    meta = getattr(dq, "data_asof", None) or (str(df["date"].iloc[-1]) if len(df) else "")
    payload = {"asof": str(meta), "source": str(getattr(dq, "source", "")),
               "adjust": str(getattr(dq, "adjust", "")), "n": int(len(df)),
               "model_version": str(config.PREDICTION_MODEL_VERSION)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------
# 数据/日期解析
# ---------------------------------------------------------------
def resolve_base_index(df, base_date=None):
    if df is None or len(df) == 0:
        raise ValueError("无可用行情数据")
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    if base_date is None or str(base_date).strip() == "":
        return len(df) - 1, dates[-1]
    bd = _d(base_date)
    if bd > dates[-1]:
        raise ValueError("基准日期 %s 晚于已有行情最新日期 %s，不能用未来日期做历史预测" % (bd, dates[-1]))
    if bd not in dates:
        raise ValueError("基准日期 %s 不在可用交易日范围内（%s ~ %s）" % (bd, dates[0], dates[-1]))
    return dates.index(bd), bd


def _forward_samples(df, N, upto_index):
    """P1-02：按交易日历计算每个 base 的 target_date，按日期 join 个股 K 线。

    返回 dict: base_idx, rets, mfes, maes, base_dates, n_unavailable。
    目标日缺 K 线（停牌/缺行）或标签在 upto 前未成熟 -> 该样本跳过并计入 n_unavailable。
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    up = int(upto_index)
    rets, mfes, maes, base_idx, base_dates = [], [], [], [], []
    n_unavail = 0
    for i in range(0, up + 1):
        bc = close[i]
        if bc <= 0 or not np.isfinite(bc):
            continue
        tdate = tcal.next_trading_day(dates[i], N)
        if tdate is None:
            n_unavail += 1; continue
        ti = date_to_idx.get(tdate)
        if ti is None or ti > up:      # 目标日无 K 线（停牌/缺行）或标签未成熟
            n_unavail += 1; continue
        tc = close[ti]
        if not np.isfinite(tc):
            n_unavail += 1; continue
        rets.append(tc / bc - 1.0)
        hi = float(np.nanmax(high[i + 1:ti + 1]))
        lo = float(np.nanmin(low[i + 1:ti + 1]))
        mfes.append(hi / bc - 1.0)
        maes.append(lo / bc - 1.0)
        base_idx.append(i)
        base_dates.append(dates[i])
    return {"base_idx": base_idx, "rets": np.asarray(rets, dtype=float),
            "mfes": np.asarray(mfes, dtype=float), "maes": np.asarray(maes, dtype=float),
            "base_dates": base_dates, "n_unavailable": int(n_unavail)}


def _conformal_interval(rets, alpha=0.20):
    """P2-04：train/calib/test 三段；train 定名义[p10,p90]，calib 定 qhat，test 做独立样本外覆盖率。"""
    n = len(rets)
    if n < 60:
        return None
    a = int(n * 0.5); b = int(n * 0.75)
    train, calib, test = rets[:a], rets[a:b], rets[b:]
    if len(train) < 20 or len(calib) < 10 or len(test) < 8:
        return None
    p10 = float(np.quantile(train, 0.10)); p90 = float(np.quantile(train, 0.90))
    scores = np.array([max(p10 - r, r - p90) for r in calib], dtype=float)
    level = min(1.0, math.ceil((len(scores) + 1) * (1 - alpha)) / len(scores))
    qhat = float(max(0.0, np.quantile(scores, level)))
    cal_p10 = p10 - qhat; cal_p90 = p90 + qhat
    calib_cov = float(np.mean([(cal_p10 <= r <= cal_p90) for r in calib]))
    oos_cov = float(np.mean([(cal_p10 <= r <= cal_p90) for r in test]))
    return {"train_p10": round(p10, 4), "train_p90": round(p90, 4), "qhat": round(qhat, 4),
            "cal_p10": round(cal_p10, 4), "cal_p90": round(cal_p90, 4),
            "calib_coverage": round(calib_cov, 4), "oos_coverage": round(oos_cov, 4),
            "n_calib": int(len(scores)), "n_test": int(len(test)),
            "alpha": alpha, "oos_validated": True}


def _confidence(sample_count, min_samples, p10, p90, flat_th):
    width = float(p90 - p10)
    disp = width / max(1e-6, 6.0 * flat_th)
    tight = _clip(1.0 - disp)
    sample_score = _clip(sample_count / max(1.0, min_samples * 1.5))
    return round(_clip(0.5 * tight + 0.5 * sample_score), 3)


def validate_pit_eligibility(mode, dq, sample_count, min_samples, target_date):
    """P1-04：严格 PIT 资格综合判定。返回 (ok, reasons[])。"""
    reasons = []
    if mode != MODE_B:
        reasons.append("not_strict_mode")
    if not getattr(dq, "ok", False):
        reasons.append("data_quality_not_ok")
    if str(getattr(dq, "adjust", "")).lower() != "qfq":
        reasons.append("adjust_not_qfq")
    if not tcal.is_authoritative():
        reasons.append("calendar_not_authoritative")
    if not tcal.coverage_covers(target_date):
        reasons.append("calendar_coverage_insufficient")
    if sample_count < int(min_samples):
        reasons.append("insufficient_matured_samples")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------
# 单周期预测
# ---------------------------------------------------------------
def _strict_vintage_evidence(dq, cutoff=None):
    """P0-02：真实历史 Vintage 证据是否齐全。历史日期截断 != 真实 Vintage PIT。

    必须能证明：不可变行情快照 ID、完整内容 Hash、fetched_at<=cutoff、复权因子版本、
    供应商 Vintage ID/发布时间、日历版本。当前 data_adapter.load_history 仅返回"当前前复权行情"，
    不含不可变历史快照/Vintage → 一律 blocked（is_strict_backtest=False）。
    """
    reasons = []
    for a in ("data_snapshot_id", "content_hash", "fetched_at", "adjust_factor_version", "calendar_version_id"):
        if getattr(dq, a, None) in (None, ""):
            reasons.append("missing_%s" % a)
    if reasons:
        return False, ["historical_vintage_evidence_missing"] + reasons
    # P0-02：字段齐全时进一步做「内容级」校验，防止补几个非空字符串就冒充真实 Vintage。
    import re as _re
    ch = str(getattr(dq, "content_hash", "") or "")
    if not _re.fullmatch(r"[0-9a-fA-F]{64}", ch):
        reasons.append("content_hash_not_sha256_64hex")
    fa = str(getattr(dq, "fetched_at", "") or "")
    try:
        _fdt = pd.Timestamp(fa)
    except Exception:
        _fdt = None
    if _fdt is None:
        reasons.append("fetched_at_unparseable")
    if _fdt is not None and cutoff is not None:
        # P0-02：严格比较，预测时点取交易日收盘 15:00（不放大到次日）；解析/比较失败必须 BLOCKED
        try:
            _cut_dt = pd.Timestamp(str(cutoff)) + pd.Timedelta(hours=15)
            if _fdt > _cut_dt:
                reasons.append("fetched_after_pit_cutoff(fetched=%s > cutoff=%s)" % (fa, cutoff))
        except Exception as _ce:
            reasons.append("cutoff_compare_failed(%s)" % type(_ce).__name__)
    vid = getattr(dq, "data_vintage_id", None)
    vpub = getattr(dq, "vendor_published_at", None)
    if vid in (None, ""):
        reasons.append("missing_data_vintage_id")
    if vpub in (None, ""):
        reasons.append("missing_vendor_published_at")
    else:
        try:
            _vdt = pd.Timestamp(vpub)
        except Exception:
            _vdt = None
        if _vdt is None:
            reasons.append("vendor_published_at_unparseable")
        elif _fdt is not None and _vdt > _fdt:
            reasons.append("vendor_published_after_fetched")
    if reasons:
        return False, ["historical_vintage_evidence_missing"] + reasons
    return True, []


def compute_horizon_prediction(df, code, name, base_index, hcfg, mode, dq):
    N = int(hcfg["trading_days"])
    hid = hcfg["horizon_id"]
    flat_th = float(hcfg["flat_threshold"])
    min_samples = int(hcfg["minimum_training_samples"])
    base_date = _d(df["date"].iloc[base_index])
    base_close = float(df["close"].iloc[base_index])
    target_date = tcal.next_trading_day(base_date, N)

    upto = base_index if mode == MODE_B else len(df) - 1
    samp = _forward_samples(df, N, upto)
    rets = samp["rets"]
    sample_count = int(len(rets))

    res = {
        "horizon": hid, "trading_days": N, "base_date": base_date, "target_date": target_date,
        "current_close": round(base_close, 3), "name": name, "code": str(code),
        "model_name": "historical_return_baseline",
        "model_version": str(config.PREDICTION_MODEL_VERSION),
        "prediction_mode": mode,
        "sample_count": sample_count, "unavailable_samples": samp["n_unavailable"],
        "minimum_training_samples": min_samples, "flat_threshold": flat_th,
        "training_cutoff_date": (samp["base_dates"][-1] if samp["base_dates"] else None),
        "feature_cutoff_date": base_date, "calibration_cutoff_date": base_date,
        "calendar_source": tcal.calendar_source(),
        "data_vintage_status": ("price_only_qfq" if str(getattr(dq, "adjust", "")).lower() == "qfq"
                                else "unverified"),
        "data_fingerprint": _data_fingerprint(dq, df),
        "data_quality": (dq.to_dict() if hasattr(dq, "to_dict") else {"ok": bool(getattr(dq, "ok", False))}),
        "interpretation": dict(_INTERPRETATION),
        "error": None,
    }
    if mode == MODE_B:
        res["future_leakage_guard"] = "only_matured_samples<=base_date;features_truncated_to_base;date_join_by_calendar"
    else:
        res["future_leakage_guard"] = "current_model_distribution_includes_post_base_data(非严格)"

    _vint_ok, _vint_reasons = _strict_vintage_evidence(dq, cutoff=base_date)
    if sample_count < min_samples:
        elig_ok, elig_reasons = validate_pit_eligibility(mode, dq, sample_count, min_samples, target_date)
        res.update({
            "model_status": "insufficient_training_data",
            "is_strict_backtest": False, "strict_status": "blocked",
            "strict_blocked_reasons": (elig_reasons or _vint_reasons), "strict_eligibility_reasons": elig_reasons,
            "expected_return": None, "predicted_target_price": None,
            "ret_lower": None, "ret_upper": None, "price_lower": None, "price_upper": None,
            "prob_up": None, "prob_down": None, "prob_flat": None,
            "confidence_score": None, "expected_mfe": None, "expected_mae": None,
            "risk_reward_ratio": None, "calibration_status": "not_calibrated",
            "calibration_applied": False, "calibration_error": None,
            "error": "insufficient_training_data: 已成熟样本 %d < 下限 %d（停牌/目标日缺 K 线剔除 %d）"
                     % (sample_count, min_samples, samp["n_unavailable"]),
        })
        return res

    p10, p25, p50, p75, p90 = (float(np.quantile(rets, q)) for q in QL)
    expected_return = p50
    ret_lower, ret_upper = p10, p90
    target_price = base_close * (1 + expected_return)
    prob_up = float(np.mean(rets > flat_th))
    prob_down = float(np.mean(rets < -flat_th))
    prob_flat = max(0.0, 1.0 - prob_up - prob_down)
    expected_mfe = float(np.mean(samp["mfes"])) if len(samp["mfes"]) else None
    expected_mae = float(np.mean(samp["maes"])) if len(samp["maes"]) else None
    risk_reward = (round(expected_mfe / abs(expected_mae), 3)
                   if (expected_mfe is not None and expected_mae not in (None, 0)) else None)
    confidence = _confidence(sample_count, min_samples, p10, p90, flat_th)

    cal = _conformal_interval(rets, alpha=float(hcfg.get("calibration_config", {}).get("alpha", 0.20)))
    if cal is not None:
        ret_lower, ret_upper = cal["cal_p10"], cal["cal_p90"]
        calib_status = "split_conformal_oos_validated"
        calib_applied, calib_error = True, None
    else:
        calib_status = "nominal_p10_p90_insufficient_for_conformal"
        calib_applied, calib_error = False, "calibration_skipped: matured_samples<60"

    elig_ok, elig_reasons = validate_pit_eligibility(mode, dq, sample_count, min_samples, target_date)
    res.update({
        "model_status": "ok",
        "is_strict_backtest": bool(elig_ok and _vint_ok),
        "strict_status": ("ok" if (elig_ok and _vint_ok) else "blocked"),
        "strict_blocked_reasons": ([] if (elig_ok and _vint_ok) else (list(elig_reasons) + ([] if _vint_ok else list(_vint_reasons)))),
        "strict_eligibility_reasons": elig_reasons,
        "expected_return": round(expected_return, 5),
        "predicted_target_price": round(target_price, 3),
        "ret_lower": round(ret_lower, 5), "ret_upper": round(ret_upper, 5),
        "price_lower": round(base_close * (1 + ret_lower), 3),
        "price_upper": round(base_close * (1 + ret_upper), 3),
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
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _canonical_base(codes, base_date, history_days):
    if base_date:
        return _d(base_date)
    try:
        df, _ = data_adapter.load_history(codes[0], days=history_days, check_fresh=False)
        if df is not None and len(df):
            return _d(df["date"].iloc[-1])
    except Exception:
        pass
    return None


def _rebuild_results(stored, mode):
    """P1-05：把已存快照按股票聚合成首次调用的响应结构。"""
    by_symbol = {}
    for row in stored:
        sym = row["symbol"]
        e = by_symbol.get(sym)
        if e is None:
            e = {"code": sym, "name": row.get("name"), "base_date": row.get("base_date"),
                 "mode": mode, "horizons": {}, "error": None}
            by_symbol[sym] = e
        e["horizons"][row["horizon"]] = row.get("payload") or {}
    return list(by_symbol.values())


def run_multi_horizon(codes, base_date=None, horizon_ids=None, mode=MODE_A, history_days=None, progress_cb=None):
    mode = normalize_mode(mode)
    hcfgs = horizons_mod.resolve_horizons(horizon_ids)
    hid_list = [h["horizon_id"] for h in hcfgs]
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    if not codes:
        raise ValueError("symbols 不能为空")

    # P2-05：后台任务进度（总单元数 = 股票数 × 周期数）。progress_cb 为空时零影响，保持同步调用原行为。
    total_units = max(1, len(codes) * len(hid_list))
    t_start = time.time()

    def _emit(stage, completed, **extra):
        if not progress_cb:
            return
        try:
            done = int(completed)
            d = {"stage": stage, "completed": done, "total": int(total_units),
                 "percent": int(round(100.0 * done / total_units)),
                 "total_stocks": len(codes), "elapsed": round(time.time() - t_start, 2)}
            d.update(extra)
            progress_cb(d)
        except Exception:
            pass

    canonical_base = _canonical_base(codes, base_date, history_days)
    rkey = _run_key(canonical_base, mode, hid_list, codes)
    existing = mh_repository.find_run(rkey)
    if existing and existing.get("status") == "done":
        stored = mh_repository.get_predictions_by_run_id(existing["run_id"])
        results = _rebuild_results(stored, mode)
        _emit("done", total_units, reused=True, done_stocks=len(codes))
        return {"run_id": existing["run_id"], "reused": True, "mode": mode,
                "base_date": canonical_base, "horizons": hid_list,
                "is_strict_backtest": _overall_strict(results, mode),
                "results": results, "note": "reused_completed_run"}

    run_id = mh_repository.new_id("mhrun")
    mh_repository.save_run({
        "run_id": run_id, "run_key": rkey, "base_date": canonical_base, "prediction_mode": mode,
        "horizons": hid_list, "symbols": codes, "status": "running",
        "is_strict_backtest": False, "started_at": time.time(),
    })
    _emit("starting", 0, current_stock=None, current_horizon=None, done_stocks=0)

    results, errors = [], []
    completed = 0
    try:
        for ci, code in enumerate(codes):
            entry = {"code": code, "name": None, "base_date": None, "mode": mode, "horizons": {}, "error": None}
            _emit("loading", completed, current_stock=code, current_horizon=None, done_stocks=ci)
            df, dq = data_adapter.load_history(code, days=history_days)
            if not getattr(dq, "ok", False):
                entry["error"] = "data_quality: %s" % (getattr(dq, "reason", "不可用"))
                errors.append({"code": code, "error": entry["error"]})
                results.append(entry)
                completed += len(hid_list)
                _emit("computing", completed, current_stock=code, done_stocks=ci + 1, errors=len(errors))
                continue
            try:
                base_index, actual_base = resolve_base_index(df, base_date)
            except Exception as e:
                entry["error"] = str(e); errors.append({"code": code, "error": str(e)})
                results.append(entry)
                completed += len(hid_list)
                _emit("computing", completed, current_stock=code, done_stocks=ci + 1, errors=len(errors))
                continue
            entry["base_date"] = actual_base
            try:
                from .. import services
                entry["name"] = services.stock_name(code)
            except Exception:
                entry["name"] = code
            for hcfg in hcfgs:
                _emit("computing", completed, current_stock=code,
                      current_horizon=hcfg["horizon_id"], done_stocks=ci, errors=len(errors))
                try:
                    r = compute_horizon_prediction(df, code, entry["name"], base_index, hcfg, mode, dq)
                except Exception as e:
                    r = {"horizon": hcfg["horizon_id"], "trading_days": hcfg["trading_days"],
                         "base_date": actual_base, "model_status": "error",
                         "error": "%s: %s" % (type(e).__name__, e), "is_strict_backtest": False,
                         "prediction_mode": mode, "calibration_applied": False}
                entry["horizons"][hcfg["horizon_id"]] = r
                try:
                    mh_repository.save_prediction({
                        "run_id": run_id, "symbol": code, "name": entry["name"],
                        "base_date": r.get("base_date"), "horizon": r.get("horizon"),
                        "trading_days": r.get("trading_days"), "target_date": r.get("target_date"),
                        "model_name": r.get("model_name"), "model_version": r.get("model_version"),
                        "data_fingerprint": r.get("data_fingerprint"),
                        "expected_return": r.get("expected_return"),
                        "predicted_target_price": r.get("predicted_target_price"),
                        "ret_lower": r.get("ret_lower"), "ret_upper": r.get("ret_upper"),
                        "price_lower": r.get("price_lower"), "price_upper": r.get("price_upper"),
                        "prob_up": r.get("prob_up"), "prob_down": r.get("prob_down"),
                        "prob_flat": r.get("prob_flat"), "confidence_score": r.get("confidence_score"),
                        "expected_mfe": r.get("expected_mfe"), "expected_mae": r.get("expected_mae"),
                        "risk_reward_ratio": r.get("risk_reward_ratio"), "model_status": r.get("model_status"),
                        "calibration_status": r.get("calibration_status"),
                        "calibration_applied": r.get("calibration_applied"),
                        "is_strict_backtest": r.get("is_strict_backtest"), "prediction_mode": mode,
                        "data_vintage_status": r.get("data_vintage_status"),
                        "training_cutoff_date": r.get("training_cutoff_date"), "payload": r,
                    })
                except Exception as _save_err:
                    entry.setdefault("save_errors", []).append(
                        "%s/%s: %s" % (code, hcfg["horizon_id"], type(_save_err).__name__))
                completed += 1
                _emit("computing", completed, current_stock=code,
                      current_horizon=hcfg["horizon_id"], done_stocks=ci + 1, errors=len(errors))
            results.append(entry)
        strict_all = _overall_strict(results, mode)
        mh_repository.finish_run(run_id, "done", completed_at=time.time(),
                                 data_cutoff=(results[0]["base_date"] if results else None),
                                 is_strict_backtest=strict_all)
        _emit("done", total_units, done_stocks=len(codes), errors=len(errors))
    except Exception as e:
        mh_repository.finish_run(run_id, "error", completed_at=time.time(), error_message=str(e)[:300])
        _emit("error", completed, error=str(e)[:200])
        raise

    return {"run_id": run_id, "reused": False, "mode": mode,
            "base_date": canonical_base or (results[0]["base_date"] if results else None),
            "horizons": hid_list, "is_strict_backtest": _overall_strict(results, mode),
            "results": results, "errors": errors}


def _overall_strict(results, mode):
    """P1-04：只有存在有效 ok 结果，且每个 ok 结果都通过严格门禁，才返回 True；空结果=False。"""
    if mode != MODE_B:
        return False
    ok_units = [h for entry in results for h in entry.get("horizons", {}).values()
                if h.get("model_status") == "ok"]
    if not ok_units:
        return False
    return all(bool(h.get("is_strict_backtest")) for h in ok_units)


# ---------------------------------------------------------------
# 兑现 / 评估
# ---------------------------------------------------------------
def _dir_correct(pred_ret, actual_ret, flat_th):
    act_flat = abs(actual_ret) <= flat_th
    if act_flat or pred_ret is None:
        return None
    return (pred_ret > 0) == (actual_ret > 0)


def settle_pending(codes=None, limit=200):
    """P1-06：结算；临时缺数据写“可重试”状态（不落终态），后续可再次结算；结算前校验 dq.ok。"""
    pending = mh_repository.list_pending_predictions(limit=limit)
    settled, skipped, cache = 0, [], {}
    today = pd.Timestamp.now(tz="Asia/Shanghai").normalize().tz_localize(None)
    for p in pending:
        code = p["symbol"]; target_date = p["target_date"]
        if codes and code not in codes:
            continue
        base_meta = {"prediction_mode": p.get("prediction_mode"),
                     "is_strict_backtest": p.get("is_strict_backtest"),
                     "model_name": p.get("model_name"), "model_version": p.get("model_version"),
                     "prob_up": p.get("prob_up"), "prob_down": p.get("prob_down"),
                     "prob_flat": p.get("prob_flat")}
        if not target_date:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "no_target_date"}); continue
        if pd.Timestamp(target_date) > today:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "not_due"}); continue
        if code not in cache:
            try:
                cache[code] = data_adapter.load_history(code, check_fresh=False)
            except Exception:
                cache[code] = (None, None)
        df, dq = cache[code]
        if df is None or len(df) == 0 or not getattr(dq, "ok", False):
            mh_repository.save_outcome(dict(base_meta, prediction_id=p["prediction_id"], run_id=p["run_id"],
                symbol=code, horizon=p["horizon"], base_date=p["base_date"], target_date=target_date,
                outcome_status="retryable_no_data", data_source=(getattr(dq, "source", None) if dq else None)))
            skipped.append({"prediction_id": p["prediction_id"], "reason": "retryable_no_data"}); continue
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
        if p["base_date"] not in dates or target_date not in dates:
            mh_repository.save_outcome(dict(base_meta, prediction_id=p["prediction_id"], run_id=p["run_id"],
                symbol=code, horizon=p["horizon"], base_date=p["base_date"], target_date=target_date,
                outcome_status="retryable_missing_bar", data_source=getattr(dq, "source", None)))
            skipped.append({"prediction_id": p["prediction_id"], "reason": "retryable_missing_bar"}); continue
        bi = dates.index(p["base_date"]); ti = dates.index(target_date)
        if ti <= bi:
            skipped.append({"prediction_id": p["prediction_id"], "reason": "bad_window"}); continue
        base_close = float(df["close"].iloc[bi]); act_close = float(df["close"].iloc[ti])
        actual_return = act_close / base_close - 1.0
        hi = float(df["high"].iloc[bi + 1:ti + 1].max()); lo = float(df["low"].iloc[bi + 1:ti + 1].min())
        hcfg = horizons_mod.get_horizon(p["horizon"]) or {}
        flat_th = float(hcfg.get("flat_threshold", 0.005))
        pred_ret = p["expected_return"]
        pred_err = (abs(pred_ret - actual_return) if pred_ret is not None else None)
        dc = _dir_correct(pred_ret, actual_return, flat_th)
        mh_repository.save_outcome(dict(base_meta, prediction_id=p["prediction_id"], run_id=p["run_id"],
            symbol=code, horizon=p["horizon"], base_date=p["base_date"], target_date=target_date,
            actual_target_date=target_date, actual_close=round(act_close, 3),
            actual_return=round(actual_return, 5), pred_return=pred_ret,
            pred_error=(round(pred_err, 5) if pred_err is not None else None),
            direction_correct=dc, actual_mfe=round(hi / base_close - 1.0, 5),
            actual_mae=round(lo / base_close - 1.0, 5), outcome_status="settled",
            data_source=getattr(dq, "source", None), settled_at=time.time()))
        settled += 1
    return {"settled": settled, "pending_seen": len(pending), "skipped": skipped}


def _brier(rows, flat_th):
    pairs = [(r["prob_up"], 1.0 if (r["actual_return"] or 0) > flat_th else 0.0)
             for r in rows if r.get("prob_up") is not None and r.get("actual_return") is not None]
    if not pairs:
        return None, 0
    return round(float(np.mean([(p - y) ** 2 for p, y in pairs])), 5), len(pairs)


def evaluate_multi_horizon(horizon=None, mode=None, start_date=None, end_date=None):
    """P1-07：按 prediction_mode 强制分组隔离 A/B；从已存 prob_up 计算 Brier。"""
    if horizon:
        horizon = str(horizon).replace(" ", "+").upper()
    rows = mh_repository.list_outcomes(horizon=horizon, status="settled", mode=mode,
                                       start_date=start_date, end_date=end_date, limit=2000)
    by_key = {}
    for r in rows:
        by_key.setdefault((r["horizon"], r.get("prediction_mode")), []).append(r)
    out = {}
    for (hid, md), rs in by_key.items():
        errs = [r["pred_error"] for r in rs if r["pred_error"] is not None]
        rets = [r["actual_return"] for r in rs if r["actual_return"] is not None]
        dirs = [r["direction_correct"] for r in rs if r["direction_correct"] is not None]
        preds = [r["pred_return"] for r in rs if r["pred_return"] is not None]
        wins = [1 if (r["actual_return"] or 0) > 0 else 0 for r in rs if r["actual_return"] is not None]
        hcfg = horizons_mod.get_horizon(hid) or {}
        flat_th = float(hcfg.get("flat_threshold", 0.005))
        brier, bn = _brier(rs, flat_th)
        key = "%s::%s" % (hid, md or "unknown")
        out[key] = {
            "horizon": hid, "prediction_mode": md, "n": len(rs),
            "direction_samples": len(dirs),
            "direction_accuracy": round(sum(1 for d in dirs if d) / len(dirs), 4) if dirs else None,
            "mae": round(float(np.mean(errs)), 5) if errs else None,
            "rmse": round(float(np.sqrt(np.mean(np.square(errs)))), 5) if errs else None,
            "avg_actual_return": round(float(np.mean(rets)), 5) if rets else None,
            "avg_pred_return": round(float(np.mean(preds)), 5) if preds else None,
            "win_rate_actual_pos": round(sum(wins) / len(wins), 4) if wins else None,
            "brier_direction": brier, "brier_samples": bn,
        }
    return {"ok": True, "by_horizon_mode": out, "total_outcomes": len(rows), "filter_mode": mode}


def available_dates_for(code="600000", start_date=None, end_date=None, history_days=None):
    df, dq = data_adapter.load_history(code, days=history_days, check_fresh=False)
    if not getattr(dq, "ok", False):
        return {"ok": False, "error": getattr(dq, "reason", "数据不可用"), "dates": [],
                "calendar": tcal.calendar_info()}
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    if start_date:
        dates = [d for d in dates if d >= _d(start_date)]
    if end_date:
        dates = [d for d in dates if d <= _d(end_date)]
    return {"ok": True, "code": str(code), "count": len(dates),
            "min_date": (dates[0] if dates else None), "max_date": (dates[-1] if dates else None),
            "dates": dates, "latest": (dates[-1] if dates else None),
            "calendar": tcal.calendar_info()}
