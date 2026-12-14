"""模型层公共工具：分位数组装 + LOW<=CLOSE<=HIGH 一致性修正 + 融合。"""
from __future__ import annotations

import numpy as np

QL = (0.10, 0.25, 0.50, 0.75, 0.90)
QKEYS = ("p10", "p25", "p50", "p75", "p90")


def _fix_consistency(d_by_target: dict) -> dict:
    for k in QKEYS:
        hi, cl, lo = d_by_target["high"][k], d_by_target["close"][k], d_by_target["low"][k]
        cl2 = min(max(cl, lo), hi)
        hi2 = max(hi, cl2)
        lo2 = min(lo, cl2)
        d_by_target["high"][k], d_by_target["close"][k], d_by_target["low"][k] = hi2, cl2, lo2
    for tgt in d_by_target:
        d = d_by_target[tgt]
        d["interval_80"] = [d["p10"], d["p90"]]
        d["interval_50"] = [d["p25"], d["p75"]]
    return d_by_target


def assemble_targets(preds_logret: dict, cur_close: float) -> dict:
    """{tgt:{q:logret}} -> {tgt:{p10..p90,interval_80,interval_50}}，含价格一致性修正。"""
    out = {}
    for tgt in ("high", "low", "close"):
        qmap = preds_logret[tgt]
        d = {k: round(float(cur_close * np.exp(qmap[q])), 3) for q, k in zip(QL, QKEYS)}
        out[tgt] = d
    return _fix_consistency(out)


def blend_targets(model_targets: dict, weights: dict) -> dict:
    """按权重对各模型的分位价格做加权平均，再一致性修正。"""
    total = sum(weights.get(m, 0.0) for m in model_targets) or 1.0
    out = {}
    for tgt in ("high", "low", "close"):
        d = {}
        for k in QKEYS:
            s = sum(model_targets[m][tgt][k] * weights.get(m, 0.0) for m in model_targets)
            d[k] = round(s / total, 3)
        out[tgt] = d
    return _fix_consistency(out)
