"""Increment 16 — 历史 Walk-forward 研究核心（RESEARCH / HISTORICAL_REPLAY）。

严格时间顺序的 walk-forward 预测验证：
  - 预测时点 t 只使用 d.iloc[:t+1]（t 及以前），绝不读取 t+1 及以后；
  - 预测 t+h 终点 OHLC 分位与持有期路径极值（复用生产 statistical_mc 多步路径模拟）；
  - 复用与生产完全相同的算法：statistical_mc = baseline.predict_statistical；
    naive = 该结果 baselines['naive']（点预测=前收）。
  - 每个样本记录 run_id / sample_id / 预测日 / 数据截止日 / 持有周期 / 模型版本 / 算法版本 /
    标签日 / 标签成熟标志，并打 RESEARCH + HISTORICAL_REPLAY 标签。

Increment 16.1 增量（向后兼容）：
  - 样本新增 t_index（预测索引，供 16.1 raw 执行按日期对齐）；
  - statistical_mc 样本新增 pred_path_full = {path_max_high, path_min_low} 的完整 P10..P90 分位，
    用于「路径极值」止盈/止损，**不再拿终点 P10/P75 冒充路径触发**。

本模块**不写入** prediction.db 的 predictions/actuals/oos/events，隔离在研究库（见 store.py）。
不得用于 STRICT_PRODUCTION / 正式 OOS / ELIGIBLE。
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Optional

import numpy as np
import pandas as pd

from .. import config, trading_rules, data_adapter
from ..models.statistical.baseline import predict_statistical

RESEARCH_TAG = "RESEARCH"
HISTORICAL_REPLAY_TAG = "HISTORICAL_REPLAY"
RESEARCH_SCHEMA_VERSION = "inc16_research_v1"
MODELS = ("statistical_mc", "naive")
HORIZONS = (1, 3, 5)
# T+1：买入日为预测日次一交易日，最早卖出日=买入日次一交易日，故最短合法持有窗口=买入日+1
T1_RULE = "A股T+1：买入当日不可卖出，最早次日卖出"

_QL = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")


def new_run_id() -> str:
    return "rsrch_" + uuid.uuid4().hex[:16]


def sample_id(run_id: str, code: str, model: str, horizon: int, pred_date: str) -> str:
    raw = f"{run_id}|{code}|{model}|{horizon}|{pred_date}"
    return "rs_" + hashlib.sha256(raw.encode()).hexdigest()[:20]


def load_history(code: str, days: int | None = None):
    """通过 data_adapter 严格门禁读取历史日线（qfq、可信源）。返回 (df, DataQuality)。"""
    return data_adapter.load_history(code, days=days or config.PREDICTION_HISTORY_DAYS)


def available_prediction_indices(n: int, horizon: int, min_train: int) -> tuple[int, int]:
    """返回 (start_t, max_t) 预测索引区间（含端点）。"""
    start_t = int(min_train)
    max_t = n - 1 - max(int(horizon), 2)
    return start_t, max_t


def _dir_of_return(ret: float, flat_th: float) -> str:
    if ret > flat_th:
        return "up"
    if ret < -flat_th:
        return "down"
    return "flat"


def _dir_of_pred(probs: dict) -> str:
    up = float(probs.get("up", 0.0)); dn = float(probs.get("down", 0.0)); fl = float(probs.get("flat", 0.0))
    if up >= dn and up >= fl and up > 0:
        return "up"
    if dn >= up and dn >= fl and dn > 0:
        return "down"
    return "flat"


def _naive_targets(cur: float) -> dict:
    """naive 基线：次日/终点 = 前收（点预测，区间宽度为 0）。"""
    point = {"p10": round(cur, 3), "p25": round(cur, 3), "p50": round(cur, 3),
             "p75": round(cur, 3), "p90": round(cur, 3),
             "interval_80": [round(cur, 3), round(cur, 3)], "interval_50": [round(cur, 3), round(cur, 3)]}
    return {t: dict(point) for t in ("high", "low", "close")}


def generate_samples(df: pd.DataFrame, code: str, run_id: str, horizons=HORIZONS,
                     models=MODELS, mc_sims: int = 800, min_train: int | None = None,
                     pred_start: int | None = None, pred_end: int | None = None,
                     flat_th: float | None = None, data_snapshot_id: str = "",
                     model_version: str = "") -> list[dict]:
    """对单只股票生成严格 walk-forward 研究样本（每 model×horizon×预测日 一条）。"""
    min_train = int(min_train if min_train is not None else config.PREDICTION_MIN_HISTORY)
    flat_th = config.PREDICTION_FLAT_THRESHOLD if flat_th is None else flat_th
    model_version = model_version or config.PREDICTION_MODEL_VERSION
    d = df.reset_index(drop=True)
    n = len(d)
    out: list[dict] = []
    for h in horizons:
        s_t, m_t = available_prediction_indices(n, h, min_train)
        if pred_start is not None:
            s_t = max(s_t, int(pred_start))
        if pred_end is not None:
            m_t = min(m_t, int(pred_end))
        if s_t > m_t:
            continue
        for t in range(s_t, m_t + 1):
            sub = d.iloc[:t + 1]                      # 严格：只用 <= t
            cur = float(d["close"].iloc[t])
            pred_date = str(d["date"].iloc[t])[:10]
            rule = trading_rules.get_rule(code, trade_date=pred_date, reference_price=cur)
            ai = t + h
            actual = {"high": float(d["high"].iloc[ai]), "low": float(d["low"].iloc[ai]),
                      "close": float(d["close"].iloc[ai])}
            path = d.iloc[t + 1:ai + 1]
            actual_path_max = float(path["high"].max())
            actual_path_min = float(path["low"].min())
            actual_ret = actual["close"] / cur - 1.0
            actual_dir = _dir_of_return(actual_ret, flat_th)
            label_date = str(d["date"].iloc[ai])[:10]

            # ---- statistical_mc ----
            try:
                r = predict_statistical(sub, code, mc_sims=mc_sims, rule=rule, horizon_days=h)
                tg = r["targets"]
                mcp = {tgt: {k: tg[tgt][k] for k in _QK} for tgt in ("high", "low", "close")}
                mc_probs = r["probabilities"]
                mc_algo = r.get("algorithm_version", "")
                mc_pred_dir = _dir_of_pred(mc_probs)
                mc_path = {"path_max_high_p50": r["path"]["path_max_high"]["p50"],
                           "path_min_low_p50": r["path"]["path_min_low"]["p50"]}
                # 16.1：完整路径极值分位（止盈/止损依据）
                mc_path_full = {"path_max_high": dict(r["path"]["path_max_high"]),
                                "path_min_low": dict(r["path"]["path_min_low"])}
                mc_err = None
            except Exception as e:  # noqa
                mcp = None; mc_probs = None; mc_algo = ""; mc_pred_dir = None
                mc_path = None; mc_path_full = None; mc_err = f"{type(e).__name__}:{e}"

            nt = _naive_targets(cur)

            base = dict(run_id=run_id, code=code, prediction_date=pred_date, data_cutoff=pred_date,
                        prediction_input_max_date=pred_date, horizon=int(h), t_index=int(t),
                        execution_date=str(d["date"].iloc[t + 1])[:10], label_date=label_date,
                        label_mature=True, current_close=round(cur, 3),
                        actual=actual, actual_path_max=round(actual_path_max, 3),
                        actual_path_min=round(actual_path_min, 3), actual_return=round(actual_ret, 6),
                        actual_direction=actual_dir, model_version=model_version,
                        data_snapshot_id=data_snapshot_id, rule_id=rule.rule_id,
                        flat_threshold=flat_th, schema=RESEARCH_SCHEMA_VERSION,
                        tags=f"{RESEARCH_TAG},{HISTORICAL_REPLAY_TAG}",
                        pit_policy="as_of_prediction_time(t)")

            for model in models:
                if model == "statistical_mc":
                    if mcp is None:
                        out.append({**base, "model": model, "sample_id": sample_id(run_id, code, model, h, pred_date),
                                    "pred_targets": None, "pred_probs": None, "pred_path": None,
                                    "pred_path_full": None, "algorithm_version": "", "pred_direction": None,
                                    "pred_error": mc_err})
                        continue
                    out.append({**base, "model": model, "sample_id": sample_id(run_id, code, model, h, pred_date),
                                "pred_targets": mcp, "pred_probs": mc_probs, "pred_path": mc_path,
                                "pred_path_full": mc_path_full, "algorithm_version": mc_algo,
                                "pred_direction": mc_pred_dir, "pred_error": None})
                elif model == "naive":
                    out.append({**base, "model": model, "sample_id": sample_id(run_id, code, model, h, pred_date),
                                "pred_targets": nt, "pred_probs": {"up": 0.0, "down": 0.0, "flat": 1.0},
                                "pred_path": {"path_max_high_p50": cur, "path_min_low_p50": cur},
                                "pred_path_full": None,
                                "algorithm_version": "naive_v1", "pred_direction": "flat", "pred_error": None})
    return out


# ---------------- 准确性指标 ----------------

def _point_metrics(pairs):
    """pairs: [(pred, actual)] -> mae/rmse/nmae/bias/n"""
    if not pairs:
        return {"n": 0, "mae": None, "rmse": None, "nmae": None, "bias": None}
    errs = np.array([p - a for p, a in pairs], dtype=float)
    acts = np.array([a for _, a in pairs], dtype=float)
    mae = float(np.mean(np.abs(errs)))
    denom = float(np.mean(np.abs(acts))) or 1.0
    return {"n": len(pairs), "mae": round(mae, 5), "rmse": round(float(np.sqrt(np.mean(errs ** 2))), 5),
            "nmae": round(mae / denom, 5), "bias": round(float(np.mean(errs)), 5)}


def _pinball(actual, q, p):
    dd = actual - q
    return max(p * dd, (p - 1) * dd)


def evaluate_accuracy(samples: list[dict]) -> dict:
    """按 (model, horizon) 聚合准确性：价格误差/方向/区间覆盖/路径风险（v1 口径，跨股票池化）。"""
    from collections import defaultdict
    buckets = defaultdict(list)
    for s in samples:
        buckets[(s["model"], s["horizon"])].append(s)

    res = {}
    for (model, h), rows in buckets.items():
        rows = [r for r in rows if r.get("pred_targets")]
        n = len(rows)
        entry = {"n": n}
        if n == 0:
            entry["status"] = "INSUFFICIENT_DATA"
            res[f"{model}|T+{h}"] = entry
            continue
        for tgt in ("close", "high", "low"):
            pairs = [(r["pred_targets"][tgt]["p50"], r["actual"][tgt]) for r in rows]
            entry[tgt] = _point_metrics(pairs)
        correct = sum(1 for r in rows if r.get("pred_direction") == r["actual_direction"])
        entry["direction_accuracy"] = round(correct / n, 4)
        entry["target_intervals"] = {}
        for tgt in ("close", "high", "low"):
            cov80 = []; cov50 = []; widths = []; pin = []
            pin_by_q = {k: [] for k in _QK}
            for r in rows:
                a = r["actual"][tgt]; qd = r["pred_targets"][tgt]
                cov80.append(1.0 if qd["p10"] <= a <= qd["p90"] else 0.0)
                cov50.append(1.0 if qd["p25"] <= a <= qd["p75"] else 0.0)
                widths.append(qd["p90"] - qd["p10"])
                for p, k in zip(_QL, _QK):
                    loss = _pinball(a, qd[k], p)
                    pin.append(loss)
                    pin_by_q[k].append(loss)
            interval = {
                "coverage80": round(float(np.mean(cov80)), 4),
                "coverage50": round(float(np.mean(cov50)), 4),
                "avg_width80": round(float(np.mean(widths)), 4),
                "pinball_mean": round(float(np.mean(pin)), 5),
                "pinball_by_quantile": {k: round(float(np.mean(v)), 5) for k, v in pin_by_q.items()},
            }
            entry["target_intervals"][tgt] = interval
            if tgt == "close":
                entry["coverage80"] = interval["coverage80"]
                entry["coverage50"] = interval["coverage50"]
                entry["avg_width80"] = interval["avg_width80"]
                entry["pinball_mean"] = interval["pinball_mean"]
        pmfe = []; pmae = []; amfe = []; amae = []; dmfe = []; dmae = []
        for r in rows:
            cur = r["current_close"]; pp = r.get("pred_path") or {}
            if not pp:
                continue
            pred_mfe = pp["path_max_high_p50"] / cur - 1.0
            pred_mae = 1.0 - pp["path_min_low_p50"] / cur
            act_mfe = r["actual_path_max"] / cur - 1.0
            act_mae = 1.0 - r["actual_path_min"] / cur
            pmfe.append(pred_mfe); pmae.append(pred_mae); amfe.append(act_mfe); amae.append(act_mae)
            dmfe.append(pred_mfe - act_mfe); dmae.append(pred_mae - act_mae)
        if amfe:
            entry["path"] = {
                "pred_mfe_mean": round(float(np.mean(pmfe)), 5), "actual_mfe_mean": round(float(np.mean(amfe)), 5),
                "mfe_bias": round(float(np.mean(dmfe)), 5),
                "pred_mae_mean": round(float(np.mean(pmae)), 5), "actual_mae_mean": round(float(np.mean(amae)), 5),
                "mae_bias": round(float(np.mean(dmae)), 5),
            }
        res[f"{model}|T+{h}"] = entry
    return res
