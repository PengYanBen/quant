"""Increment 17 — LightGBM Quantile 严格 Walk-forward 研究（RESEARCH / HISTORICAL_REPLAY）。

目标：在**真实历史数据**上，用与生产同源的因果特征（feature_engineering.build_features）与
LightGBM 分位回归，做严格时间顺序的 Walk-forward 预测，产出与 core.generate_samples **完全同构**的
样本，从而让 metrics_v2 / core.evaluate_accuracy 在同一评价样本集合上比较
LightGBM vs statistical_mc vs Naive。

严格无未来泄漏（§四）：
  - 预测日 t 的特征只用 <= t 的数据（build_features 因果，已由特征因果性保证）；
  - 训练样本仅取「标签已成熟」的行：i 满足 i + h <= t（i+h 的标签在 t 时点前已可观测）；
  - 扩展窗口（expanding），按固定周期 refit_interval 重训（研究用滚动 refit）；
  - 不做任何随机打乱；训练/预测索引均为时间升序。

研究隔离：样本打 RESEARCH + HISTORICAL_REPLAY 标签；模型为「研究 artifact」（含 artifact_id 指纹），
绝不冒充 production artifact，绝不写正式 predictions/actuals/oos/events。
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .. import feature_engineering as fe
from .. import config as pcfg
from ..models import persistence
from . import core

STRATEGY_VERSION = "inc17_lgbm_v1"
ALGORITHM_VERSION = "lgbm_quantile_v1"
MODEL_FAMILY = "gbdt_quantile"
SCHEMA = "inc17_lightgbm_research_v1"
_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
_QKEYS = ("p10", "p25", "p50", "p75", "p90")


def _make_lgbm_quantile(q: float, n_estimators: int):
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        objective="quantile", alpha=float(q), n_estimators=int(n_estimators),
        num_leaves=15, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, random_state=42, verbosity=-1,
    )


def _horizon_labels(d: pd.DataFrame, h: int):
    """horizon=h 的 log 收益标签（终点收盘 / 持有期最高 / 持有期最低），末 h 行为 NaN。"""
    n = len(d)
    close = d["close"].to_numpy(float)
    high = d["high"].to_numpy(float)
    low = d["low"].to_numpy(float)
    yc = np.full(n, np.nan); yh = np.full(n, np.nan); yl = np.full(n, np.nan)
    for t in range(0, n - h):
        c0 = close[t]
        if c0 <= 0:
            continue
        yc[t] = np.log(close[t + h] / c0)
        yh[t] = np.log(np.max(high[t + 1:t + h + 1]) / c0)
        yl[t] = np.log(np.min(low[t + 1:t + h + 1]) / c0)
    return yc, yh, yl


def _targets_from_logret(cur: float, pred_logret: dict):
    """各分位 log 收益 -> 价格分位，并做单调化(升序) + low<=close<=high 一致性。"""
    prices = {tgt: {q: cur * float(np.exp(pred_logret[tgt][q])) for q in _QUANTILES}
              for tgt in ("high", "low", "close")}
    # 单调化（每个目标内部按分位排序；分位回归可能轻微交叉）
    for tgt in prices:
        vals = sorted(prices[tgt][q] for q in _QUANTILES)
        for q, v in zip(_QUANTILES, vals):
            prices[tgt][q] = v
    # low<=close<=high 一致性（逐分位）
    for q in _QUANTILES:
        lo, cl, hi = prices["low"][q], prices["close"][q], prices["high"][q]
        cl2 = min(max(cl, lo), hi)
        hi2 = max(hi, cl2)
        lo2 = min(lo, cl2)
        prices["low"][q], prices["close"][q], prices["high"][q] = lo2, cl2, hi2
    out = {}
    for tgt in ("high", "low", "close"):
        q = prices[tgt]
        out[tgt] = {
            "p10": round(q[0.10], 3), "p25": round(q[0.25], 3), "p50": round(q[0.50], 3),
            "p75": round(q[0.75], 3), "p90": round(q[0.90], 3),
            "interval_80": [round(q[0.10], 3), round(q[0.90], 3)],
            "interval_50": [round(q[0.25], 3), round(q[0.75], 3)],
        }
    return out


def generate_lightgbm_samples(df: pd.DataFrame, code: str, run_id: str, horizons=(1, 3, 5),
                              pred_start: int | None = None, pred_end: int | None = None,
                              refit_interval: int = 12, min_train: int = 120,
                              n_estimators: int | None = None, data_snapshot_id: str = "",
                              model_version: str | None = None) -> list[dict]:
    """对单只股票生成严格 walk-forward 的 LightGBM 样本（schema 与 core.generate_samples 同构）。"""
    n_estimators = int(n_estimators if n_estimators is not None else getattr(pcfg, "PREDICTION_ML_N_EST", 120))
    model_version = model_version or getattr(pcfg, "PREDICTION_MODEL_VERSION", "v1")
    feature_version = persistence.feature_version()
    flat_th = getattr(pcfg, "PREDICTION_FLAT_THRESHOLD", 0.005)

    d = df.reset_index(drop=True)
    n = len(d)
    feats = fe.build_features(d)
    fcols = fe.feature_columns()
    dates = [str(x)[:10] for x in d["date"]]
    close = d["close"].to_numpy(float)
    high = d["high"].to_numpy(float)
    low = d["low"].to_numpy(float)
    out: list[dict] = []

    for h in horizons:
        yc, yh, yl = _horizon_labels(d, h)
        start = pred_start if pred_start is not None else min_train
        end = pred_end if pred_end is not None else (n - 1 - h)
        start = max(int(start), int(min_train), int(h))
        end = min(int(end), n - 1 - h)
        if start > end:
            continue

        models = None
        train_meta = None
        since_refit = 0
        for t in range(start, end + 1):
            # 需要重训：首次或距上次重训达到固定周期
            if models is None or since_refit >= refit_interval:
                idxs = [i for i in range(int(min_train), t - h + 1)
                        if np.isfinite(yc[i]) and np.isfinite(yh[i]) and np.isfinite(yl[i])]
                if len(idxs) < int(min_train):
                    since_refit += 1
                    continue
                X = feats.iloc[idxs][fcols].to_numpy(float)
                yy = {"close": yc[idxs], "high": yh[idxs], "low": yl[idxs]}
                models = {}
                for tgt in ("close", "high", "low"):
                    models[tgt] = {}
                    for qv in _QUANTILES:
                        m = _make_lgbm_quantile(qv, n_estimators)
                        m.fit(X, yy[tgt])
                        models[tgt][qv] = m
                train_meta = {
                    "training_window_start": dates[int(min_train)],
                    "training_window_start_index": int(min_train),
                    "training_window_end": dates[t - h],
                    "training_window_end_index": int(t - h),
                    "training_sample_count": int(len(idxs)),
                }
                since_refit = 0

            xt = feats.iloc[[t]][fcols].to_numpy(float)
            cur = float(close[t])
            pred_logret = {tgt: {qv: float(models[tgt][qv].predict(xt)[0]) for qv in _QUANTILES}
                           for tgt in ("close", "high", "low")}
            tg = _targets_from_logret(cur, pred_logret)

            ai = t + h
            actual = {"high": round(float(high[ai]), 3), "low": round(float(low[ai]), 3),
                      "close": round(float(close[ai]), 3)}
            actual_path_max = float(np.max(high[t + 1:ai + 1]))
            actual_path_min = float(np.min(low[t + 1:ai + 1]))
            actual_ret = float(close[ai] / cur - 1.0)
            _dir = lambda r: "up" if r > flat_th else ("down" if r < -flat_th else "flat")
            p50_ret = tg["close"]["p50"] / cur - 1.0

            fp = hashlib.sha256(("|".join([
                str(code), str(h), str(feature_version), ALGORITHM_VERSION,
                str(train_meta["training_sample_count"]), str(_QUANTILES),
                str(n_estimators), str(refit_interval), model_version,
            ])).encode()).hexdigest()[:16]

            pred_date = dates[t]
            base = dict(
                run_id=run_id, code=str(code), prediction_date=pred_date, data_cutoff=pred_date,
                prediction_input_max_date=pred_date, horizon=int(h), t_index=int(t),
                execution_date=dates[t + 1] if t + 1 < n else pred_date,
                label_date=dates[ai], label_mature=True, current_close=round(cur, 3),
                actual=actual, actual_path_max=round(actual_path_max, 3),
                actual_path_min=round(actual_path_min, 3), actual_return=round(actual_ret, 6),
                actual_direction=_dir(actual_ret), model_version=model_version,
                data_snapshot_id=data_snapshot_id, rule_id=core.trading_rules.get_rule(
                    str(code), trade_date=pred_date, reference_price=cur).rule_id,
                flat_threshold=flat_th, schema=SCHEMA,
                tags=f"{core.RESEARCH_TAG},{core.HISTORICAL_REPLAY_TAG}",
                pit_policy="as_of_prediction_time(t);train_only_matured(i+h<=t)",
            )
            out.append({
                **base, "model": "lightgbm", "model_family": MODEL_FAMILY,
                "sample_id": core.sample_id(run_id, str(code), "lightgbm", h, pred_date),
                "pred_targets": tg,
                "pred_probs": {"up": 0.0, "down": 0.0, "flat": 1.0},
                "pred_path": {"path_max_high_p50": tg["high"]["p50"],
                              "path_min_low_p50": tg["low"]["p50"]},
                "pred_path_full": {"path_max_high": dict(tg["high"]),
                                   "path_min_low": dict(tg["low"])},
                "algorithm_version": ALGORITHM_VERSION,
                "feature_version": feature_version,
                "strategy_version": STRATEGY_VERSION,
                "artifact_id": "lgbfp_" + fp,
                "training_window_start": train_meta["training_window_start"],
                "training_window_end": train_meta["training_window_end"],
                "training_window_start_index": train_meta["training_window_start_index"],
                "training_window_end_index": train_meta["training_window_end_index"],
                "training_sample_count": train_meta["training_sample_count"],
                "refit_interval": int(refit_interval),
                "pred_direction": _dir(p50_ret),
                "pred_error": None,
            })
            since_refit += 1
    return out
