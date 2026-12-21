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


def _stock_metrics(rows):
    """单只股票一组样本的 close 指标。"""
    if not rows:
        return None
    errs = np.array([r["pred_targets"]["close"]["p50"] - r["actual"]["close"] for r in rows], float)
    acts = np.array([r["actual"]["close"] for r in rows], float)
    mae = float(np.mean(np.abs(errs)))
    denom = float(np.mean(np.abs(acts))) or 1.0
    # MAPE（|actual| 过小样本剔除）
    mape_terms = [abs(e) / a for e, a in zip(errs, acts) if abs(a) > _EPS]
    mape = float(np.mean(mape_terms)) if mape_terms else None
    # 收益率预测误差：pred return vs actual return
    rerr = np.array([(r["pred_targets"]["close"]["p50"] / r["current_close"] - 1.0) - r["actual_return"]
                     for r in rows], float)
    dir_hit = sum(1 for r in rows if r.get("pred_direction") == r["actual_direction"])
    return {"n": len(rows), "mae": mae, "nmae": mae / denom, "mape": mape,
            "ret_mae": float(np.mean(np.abs(rerr))),
            "dir_acc": dir_hit / len(rows)}


def evaluate_accuracy_v2(samples: list[dict], bootstrap_n: int = 1000, seed: int = 20261221) -> dict:
    """按 (model,horizon) 输出跨股票修正后的准确性 + 不确定性评价。"""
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
        # 股票等权平均
        ew_mae = np.mean([m["mae"] for m in per_stock.values()])
        ew_nmae = np.mean([m["nmae"] for m in per_stock.values()])
        ew_dir = np.mean([m["dir_acc"] for m in per_stock.values()])
        ew_retmae = np.mean([m["ret_mae"] for m in per_stock.values()])
        mape_vals = [m["mape"] for m in per_stock.values() if m["mape"] is not None]
        # 池化方向准确率
        pooled_dir = np.mean([1.0 if r.get("pred_direction") == r["actual_direction"] else 0.0 for r in all_rows])
        # 区间/覆盖/宽度/pinball（池化）
        cov80 = []; cov50 = []; widths = []; pin = []
        for r in all_rows:
            a = r["actual"]["close"]; qd = r["pred_targets"]["close"]
            cov80.append(1.0 if qd["p10"] <= a <= qd["p90"] else 0.0)
            cov50.append(1.0 if qd["p25"] <= a <= qd["p75"] else 0.0)
            widths.append(qd["p90"] - qd["p10"])
            for p, k in zip(_QL, _QK):
                pin.append(_pinball(a, qd[k], p))
        cov80_m = float(np.mean(cov80)); width_m = float(np.mean(widths))
        entry.update({
            "stock_equal_weight_mae": round(float(ew_mae), 5),
            "stock_equal_weight_nmae": round(float(ew_nmae), 5),
            "stock_equal_weight_ret_mae": round(float(ew_retmae), 5),
            "stock_equal_weight_mape": round(float(np.mean(mape_vals)), 5) if mape_vals else None,
            "stock_equal_weight_direction": round(float(ew_dir), 4),
            "pooled_direction": round(float(pooled_dir), 4),
            "coverage80": round(cov80_m, 4),
            "coverage50": round(float(np.mean(cov50)), 4),
            "avg_width80": round(width_m, 4),
            "pinball_mean": round(float(np.mean(pin)), 5),
            # Coverage-Width 综合分：|覆盖-0.8| 越小越好 + 宽度越小越好（此处仅给两者，供比较）
            "coverage_width": {"coverage80": round(cov80_m, 4), "avg_width80": round(width_m, 4),
                               "abs_cov_gap": round(abs(cov80_m - 0.8), 4)},
        })
        # 按股票 Bootstrap（重采样股票）→ 等权 MAE 与方向 的 95% CI
        codes = list(by_code.keys())
        if len(codes) >= 3:
            rng = np.random.default_rng(seed)
            b_mae = []; b_dir = []
            for _ in range(bootstrap_n):
                pick = rng.choice(codes, size=len(codes), replace=True)
                ms = [per_stock[c] for c in pick]
                b_mae.append(np.mean([m["mae"] for m in ms]))
                b_dir.append(np.mean([m["dir_acc"] for m in ms]))
            entry["bootstrap_ci_95"] = {
                "ew_mae": [round(float(np.percentile(b_mae, 2.5)), 5), round(float(np.percentile(b_mae, 97.5)), 5)],
                "ew_direction": [round(float(np.percentile(b_dir, 2.5)), 4), round(float(np.percentile(b_dir, 97.5)), 4)],
                "n_stocks": len(codes), "note": "按股票重采样；同股票连续窗口重叠→样本非独立，勿仅凭样本量称显著",
            }
        entry["per_stock"] = {c: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}
                              for c, m in per_stock.items()}
        res[f"{model}|T+{h}"] = entry
    return res
