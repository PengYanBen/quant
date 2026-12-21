"""Increment 16.1 — 跨股票预测准确性评价（修正价格尺度问题）。

Increment 16 的 evaluate_accuracy() 直接把人名币价格单位 MAE 跨股票池化，受价格尺度影响。
本模块补充：
  - NMAE / MAPE（避免除零）；
  - 收益率预测误差（predicted return vs actual return）；
  - 按股票独立 MAE + 股票等权平均 MAE；
  - 按股票等权平均方向准确率；
  - 区间：Pinball / 覆盖率 / 宽度 / Coverage-Width 综合分；
  - 按股票 Bootstrap 置信区间（注意：同一股票连续窗口重叠，非独立样本，故按「股票」重采样，
    并明确标注样本非独立，不能仅凭样本量宣称统计显著）。

Increment 16.1.1（P1-05）
  - 区间指标（Coverage80/Coverage50/区间宽度/相对价格区间宽度/Pinball）除池化外，**新增股票等权口径**，
    避免不同股票价格绝对区间宽度直接混合解释为模型质量；相对价格宽度 relwidth = width / current_close。
  - 新增**每只股票的区间校准指标**（per_stock 内含 cov80/cov50/width80/relwidth80/pinball）。
  - 新增**按时间区块分组**（早/中/晚三段，按预测日期），各区块给出股票等权区间指标；明确非独立样本警告。
  - 按 T+1/T+3/T+5 分开统计（沿用 (model,horizon) 键）。
仍复用 core.py 的样本结构（含 pred_targets / actual / actual_return / pred_path_full）。
"""
from __future__ import annotations

import numpy as np

_QL = (0.10, 0.25, 0.50, 0.75, 0.90)
_QK = ("p10", "p25", "p50", "p75", "p90")
_EPS = 1e-6


def _pinball(actual, q, p):
    dd = actual - q
    return max(p * dd, (p - 1) * dd)


def _interval_stats(rows):
    """一组样本的 close 区间指标（池化）：覆盖率、绝对宽度、相对价格宽度、Pinball。"""
    if not rows:
        return {"n": 0, "cov80": None, "cov50": None, "width80": None,
                "relwidth80": None, "pinball": None}
    c80 = []; c50 = []; w = []; rw = []; pin = []
    for r in rows:
        a = r["actual"]["close"]; qd = r["pred_targets"]["close"]
        cur = r.get("current_close") or a or 1.0
        c80.append(1.0 if qd["p10"] <= a <= qd["p90"] else 0.0)
        c50.append(1.0 if qd["p25"] <= a <= qd["p75"] else 0.0)
        wv = qd["p90"] - qd["p10"]
        w.append(wv)
        rw.append(wv / cur if cur else 0.0)
        for p, k in zip(_QL, _QK):
            pin.append(_pinball(a, qd[k], p))
    return {"n": len(rows), "cov80": float(np.mean(c80)), "cov50": float(np.mean(c50)),
            "width80": float(np.mean(w)), "relwidth80": float(np.mean(rw)),
            "pinball": float(np.mean(pin))}


def _stock_metrics(rows):
    """单只股票一组样本的 close 指标（含区间校准指标）。"""
    if not rows:
        return None
    errs = np.array([r["pred_targets"]["close"]["p50"] - r["actual"]["close"] for r in rows], float)
    acts = np.array([r["actual"]["close"] for r in rows], float)
    mae = float(np.mean(np.abs(errs)))
    denom = float(np.mean(np.abs(acts))) or 1.0
    mape_terms = [abs(e) / a for e, a in zip(errs, acts) if abs(a) > _EPS]
    mape = float(np.mean(mape_terms)) if mape_terms else None
    rerr = np.array([(r["pred_targets"]["close"]["p50"] / r["current_close"] - 1.0) - r["actual_return"]
                     for r in rows], float)
    dir_hit = sum(1 for r in rows if r.get("pred_direction") == r["actual_direction"])
    iv = _interval_stats(rows)
    return {"n": len(rows), "mae": mae, "nmae": mae / denom, "mape": mape,
            "ret_mae": float(np.mean(np.abs(rerr))),
            "dir_acc": dir_hit / len(rows),
            "cov80": iv["cov80"], "cov50": iv["cov50"], "width80": iv["width80"],
            "relwidth80": iv["relwidth80"], "pinball": iv["pinball"]}


def _ew_over_stocks(by_code):
    """给定 {code: rows}，返回股票等权聚合（每股票先算指标再等权平均）。"""
    per = {c: _stock_metrics(rows) for c, rows in by_code.items() if rows}
    per = {c: m for c, m in per.items() if m}
    if not per:
        return None

    def _m(key):
        vals = [m[key] for m in per.values() if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n_stocks": len(per),
        "n": sum(m["n"] for m in per.values()),
        "mae": _m("mae"), "nmae": _m("nmae"), "mape": _m("mape"),
        "ret_mae": _m("ret_mae"), "dir_acc": _m("dir_acc"),
        "cov80": _m("cov80"), "cov50": _m("cov50"),
        "width80": _m("width80"), "relwidth80": _m("relwidth80"), "pinball": _m("pinball"),
    }


def evaluate_accuracy_v2(samples: list[dict], bootstrap_n: int = 1000, seed: int = 20261221) -> dict:
    """按 (model,horizon) 输出跨股票修正后的准确性 + 不确定性评价（含股票等权区间指标与时间区块）。"""
    from collections import defaultdict
    buckets = defaultdict(lambda: defaultdict(list))   # key -> code -> rows
    for s in samples:
        if not s.get("pred_targets"):
            continue
        buckets[(s["model"], s["horizon"])][s["code"]].append(s)

    res = {}
    for (model, h), by_code in buckets.items():
        all_rows = [r for rows in by_code.values() for r in rows]
        n = len(all_rows)
        entry = {"n": n, "n_stocks": len(by_code)}
        if n == 0:
            entry["status"] = "INSUFFICIENT_DATA"
            res[f"{model}|T+{h}"] = entry
            continue
        per_stock = {code: _stock_metrics(rows) for code, rows in by_code.items()}
        ew = _ew_over_stocks(by_code)
        # 股票等权（点/方向）
        ew_mae = ew["mae"]; ew_nmae = ew["nmae"]; ew_dir = ew["dir_acc"]; ew_retmae = ew["ret_mae"]
        # 池化方向准确率
        pooled_dir = np.mean([1.0 if r.get("pred_direction") == r["actual_direction"] else 0.0 for r in all_rows])
        # 池化区间指标（供对照，注意受价格尺度影响）
        pooled_iv = _interval_stats(all_rows)
        entry.update({
            "stock_equal_weight_mae": round(float(ew_mae), 5),
            "stock_equal_weight_nmae": round(float(ew_nmae), 5),
            "stock_equal_weight_ret_mae": round(float(ew_retmae), 5),
            "stock_equal_weight_mape": round(float(ew["mape"]), 5) if ew["mape"] is not None else None,
            "stock_equal_weight_direction": round(float(ew_dir), 4),
            "pooled_direction": round(float(pooled_dir), 4),
            # ---- 股票等权区间指标（P1-05 新增；避免绝对宽度跨股票混合）----
            "stock_equal_weight_coverage80": round(float(ew["cov80"]), 4) if ew["cov80"] is not None else None,
            "stock_equal_weight_coverage50": round(float(ew["cov50"]), 4) if ew["cov50"] is not None else None,
            "stock_equal_weight_width80": round(float(ew["width80"]), 4) if ew["width80"] is not None else None,
            "stock_equal_weight_relwidth80": round(float(ew["relwidth80"]), 5) if ew["relwidth80"] is not None else None,
            "stock_equal_weight_pinball": round(float(ew["pinball"]), 5) if ew["pinball"] is not None else None,
            # ---- 池化区间指标（保留，但受价格尺度影响，勿单独作为模型质量结论）----
            "coverage80": round(float(pooled_iv["cov80"]), 4),
            "coverage50": round(float(pooled_iv["cov50"]), 4),
            "avg_width80": round(float(pooled_iv["width80"]), 4),
            "pinball_mean": round(float(pooled_iv["pinball"]), 5),
            "coverage_width": {"coverage80": round(float(pooled_iv["cov80"]), 4),
                               "avg_width80": round(float(pooled_iv["width80"]), 4),
                               "abs_cov_gap": round(abs(pooled_iv["cov80"] - 0.8), 4)},
        })
        # ---- 按股票 Bootstrap（重采样股票）→ 等权 MAE / 方向 / Coverage80 的 95% CI ----
        codes = list(by_code.keys())
        if len(codes) >= 3:
            rng = np.random.default_rng(seed)
            b_mae = []; b_dir = []; b_cov = []
            for _ in range(bootstrap_n):
                pick = rng.choice(codes, size=len(codes), replace=True)
                ms = [per_stock[c] for c in pick if per_stock.get(c)]
                if not ms:
                    continue
                b_mae.append(np.mean([m["mae"] for m in ms]))
                b_dir.append(np.mean([m["dir_acc"] for m in ms]))
                b_cov.append(np.mean([m["cov80"] for m in ms if m["cov80"] is not None]))
            entry["bootstrap_ci_95"] = {
                "ew_mae": [round(float(np.percentile(b_mae, 2.5)), 5), round(float(np.percentile(b_mae, 97.5)), 5)],
                "ew_direction": [round(float(np.percentile(b_dir, 2.5)), 4), round(float(np.percentile(b_dir, 97.5)), 4)],
                "ew_coverage80": ([round(float(np.percentile(b_cov, 2.5)), 4), round(float(np.percentile(b_cov, 97.5)), 4)]
                                  if b_cov else None),
                "n_stocks": len(codes), "note": "按股票重采样；同股票连续窗口重叠→样本非独立，勿仅凭样本量称显著",
            }
        entry["per_stock"] = {c: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}
                              for c, m in per_stock.items() if m}
        # ---- 时间区块分组（早/中/晚三段；每段股票等权区间指标）----
        entry["by_time_block"] = _by_time_block(all_rows, n_blocks=3)
        res[f"{model}|T+{h}"] = entry
    return res


def _by_time_block(all_rows, n_blocks=3):
    """把样本按预测日期排序分成 n_blocks 段，每段输出股票等权区间指标（含非独立警告）。"""
    dated = [r for r in all_rows if r.get("prediction_date")]
    if not dated:
        return {}
    dates = sorted(set(r["prediction_date"] for r in dated))
    if len(dates) < n_blocks:
        n_blocks = max(1, len(dates))
    # 按日期三分位切分
    idx_map = {d: i for i, d in enumerate(dates)}
    out = {}
    for b in range(n_blocks):
        lo = int(len(dates) * b / n_blocks)
        hi = int(len(dates) * (b + 1) / n_blocks)
        blk_dates = set(dates[lo:hi]) if hi > lo else set(dates[lo:lo + 1])
        blk_rows = [r for r in dated if r["prediction_date"] in blk_dates]
        by_code = {}
        for r in blk_rows:
            by_code.setdefault(r["code"], []).append(r)
        ew = _ew_over_stocks(by_code)
        if ew is None:
            continue
        out[f"block_{b}"] = {
            "date_min": min(blk_dates) if blk_dates else None,
            "date_max": max(blk_dates) if blk_dates else None,
            "n_stocks": ew["n_stocks"], "n": ew["n"],
            "stock_equal_weight_coverage80": round(float(ew["cov80"]), 4) if ew["cov80"] is not None else None,
            "stock_equal_weight_coverage50": round(float(ew["cov50"]), 4) if ew["cov50"] is not None else None,
            "stock_equal_weight_width80": round(float(ew["width80"]), 4) if ew["width80"] is not None else None,
            "stock_equal_weight_relwidth80": round(float(ew["relwidth80"]), 5) if ew["relwidth80"] is not None else None,
            "stock_equal_weight_pinball": round(float(ew["pinball"]), 5) if ew["pinball"] is not None else None,
            "stock_equal_weight_mae": round(float(ew["mae"]), 5),
            "note": "同一股票连续预测窗口重叠→段内样本非独立；区块划分仅为分期稳定性观察，非独立显著性检验",
        }
    return out
