"""静态加权融合（分位数点预测的加权，非严格分布混合）。

仅融合提供分位 targets 的模型（statistical_mc / lightgbm / xgboost，视可用）。
权重默认在可用模型间**等权**；也支持传入按历史/验证误差计算的权重。
铁律：不预先假定融合更优——是否优于独立模型，须由样本外 walk-forward 回测证明；
未证明前，融合结果只作为并列候选，不标记为"更优模型"。

P2-02（诚实标注）：这里对同一分位点做加权平均，是"分位数点预测的加权"，
不等于两个预测分布的 50/50 mixture 的分位数。文案/命名须如实，不宣称严格分布混合。
"""
from __future__ import annotations

from .._common import blend_targets


def build_ensemble(models_out: dict, weights: dict | None = None) -> dict:
    avail = {k: v for k, v in models_out.items()
             if isinstance(v, dict) and v.get("available") and v.get("targets")}
    if not avail:
        return {"available": False, "error": "无可用分位模型可融合"}
    if len(avail) == 1:
        k = next(iter(avail))
        return {"available": True, "targets": avail[k]["targets"], "members": [k],
                "weights": {k: 1.0}, "method": "single_model",
                "note": "仅 1 个可用模型，融合=该模型；尚不能声称融合更优"}
    if weights is None:
        weights = {k: 1.0 / len(avail) for k in avail}
    weights = {k: float(weights.get(k, 0.0)) for k in avail}
    if sum(weights.values()) <= 0:
        weights = {k: 1.0 / len(avail) for k in avail}
    blended = blend_targets({k: v["targets"] for k, v in avail.items()}, weights)
    return {"available": True, "targets": blended, "members": list(avail.keys()),
            "weights": weights, "method": "quantile_point_weighted",
            "note": "分位数点预测的静态加权(非严格分布混合)；是否优于独立模型须由样本外回测证明"}
