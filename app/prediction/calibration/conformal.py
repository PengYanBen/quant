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
