"""滚动共形预测（Conformal Prediction）——区间校准脚手架（第一版）。

说明：第一版预测区间来自 Monte Carlo 经验分布；本模块提供「绝对残差分位」型
split-conformal 校准工具，供后续把经验区间替换为经历史误差校准的区间。
- 训练/校准数据时间必须严格分离（调用方保证只传入历史残差）。
- 不宣称非平稳市场具有无条件覆盖保证。
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(residuals, alpha: float = 0.20) -> float:
    """给定历史绝对残差，返回覆盖 1-alpha 的分位阈值（用于对称区间半宽）。"""
    r = np.abs(np.asarray(residuals, dtype=float))
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    # 有限样本修正分位
    n = r.size
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(r, q))


def rolling_conformal_width(residuals, alpha: float = 0.20, window: int = 120) -> float:
    """滚动窗口共形半宽（用最近 window 个残差）。"""
    r = list(residuals)[-window:]
    return conformal_quantile(r, alpha)



def nonconformity_scores(records):
    """records: list of (actual, lo, hi)；非一致性分数 = max(lo-actual, actual-hi)。

    >0 表示实际值落在 [lo,hi] 之外（越大越离谱），<=0 表示落入区间内。
    """
    import numpy as _np
    out = []
    for a, lo, hi in records:
        out.append(max(float(lo) - float(a), float(a) - float(hi)))
    return _np.asarray(out, dtype=float)


def conformal_qhat(records, alpha: float = 0.20):
    """split-conformal 半宽：给定校准集 (actual, lo, hi)，返回需向外扩 qhat 才达 1-alpha 覆盖。

    有限样本修正分位水平 ceil((n+1)*(1-alpha))/n；无有效样本返回 None。
    """
    import numpy as _np
    s = nonconformity_scores(records)
    s = s[_np.isfinite(s)]
    n = s.size
    if n == 0:
        return None
    level = min(1.0, _np.ceil((n + 1) * (1 - alpha)) / n)
    return float(max(0.0, _np.quantile(s, level)))


def calibrate_coverage(records, qhat):
    """在评估集上比较「名义」与「共形校准后」的覆盖率与区间宽度。"""
    if not records:
        return None
    nom = cov = 0
    w1 = w2 = 0.0
    for a, lo, hi in records:
        nom += 1 if lo <= a <= hi else 0
        cov += 1 if (lo - qhat) <= a <= (hi + qhat) else 0
        w1 += hi - lo
        w2 += (hi + qhat) - (lo - qhat)
    n = len(records)
    return {"n": n, "nominal_coverage": round(nom / n, 4),
            "calibrated_coverage": round(cov / n, 4),
            "nominal_width": round(w1 / n, 4), "calibrated_width": round(w2 / n, 4)}


def widen_targets(targets, qhat_by_target):
    """按每目标 qhat（如 {'close':{'80':x,...}}）向外扩 P10/P90，生成校准后 targets。"""
    import copy as _copy
    out = _copy.deepcopy(targets) if targets else {}
    for tgt, q in (qhat_by_target or {}).items():
        qv = q.get("80") if isinstance(q, dict) else q
        if qv is None:
            continue
        td = out.get(tgt)
        if not td:
            continue
        if td.get("p10") is not None:
            td["p10"] = round(td["p10"] - qv, 3)
        if td.get("p90") is not None:
            td["p90"] = round(td["p90"] + qv, 3)
        td["interval_80"] = [td.get("p10"), td.get("p90")]
    return out
