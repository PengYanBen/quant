"""融合（P2-02）：从「分位点加权」升级为「样本级分布混合」。

方法：
  - 各可用模型提供“分布样本”：
      * statistical_mc 直接给出受约束 Monte Carlo 样本(samples)；
      * LightGBM/XGBoost 仅给分位点，用 quantiles_to_samples() 由分位逆CDF + 尾部外推重建样本。
  - 按权重从各模型样本中抽样、拼接成混合样本，再从混合样本重算 P10–P90（真实分布混合）。
  - 若可用样本模型不足 2 个，则回退到分位点加权(quantile_point_weighted)，并如实标注。

铁律：不预设融合更优；是否优于独立模型须由样本外回测证明。命名/文案如实标注 method。
"""
from __future__ import annotations

import numpy as np

from .._common import blend_targets, quantiles_to_samples, _fix_consistency

_TARGETS = ("high", "low", "close")
_QKEYS = ("p10", "p25", "p50", "p75", "p90")
_QLEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)


def _targets_from_samples(samples_by_model: dict, weights: dict, n: int):
    rng = np.random.default_rng(20261214)
    total_w = sum(float(weights.get(k, 0.0)) for k in samples_by_model) or 1.0
    built = {}
    for tgt in _TARGETS:
        parts = []
        for k, samp in samples_by_model.items():
            arr = np.asarray(samp.get(tgt, []), dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                continue
            nk = max(1, int(round(n * float(weights.get(k, 0.0)) / total_w)))
            parts.append(arr[rng.integers(0, arr.size, nk)])
        if not parts:
            return None
        mix = np.concatenate(parts)
        built[tgt] = {k: round(float(np.quantile(mix, q)), 3) for q, k in zip(_QLEVELS, _QKEYS)}
    # 一致性 + 区间回填
    return _fix_consistency(built)


def build_ensemble(models_out: dict, weights: dict | None = None, n_samples: int = 2000) -> dict:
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

    #  gather samples：优先用模型自带 samples；否则从分位点重建
    samples_by_model = {}
    for k, v in avail.items():
        samp = v.get("samples")
        if samp is not None:
            samples_by_model[k] = samp
            continue
        rebuilt, ok = {}, True
        for tgt in _TARGETS:
            td = (v.get("targets") or {}).get(tgt) or {}
            s = quantiles_to_samples(td, n_samples)
            if s is None:
                ok = False
                break
            rebuilt[tgt] = s
        if ok:
            samples_by_model[k] = rebuilt

    if len(samples_by_model) >= 2:
        targets = _targets_from_samples(samples_by_model, weights, n_samples)
        if targets is not None:
            return {"available": True, "targets": targets, "members": list(avail.keys()),
                    "weights": weights, "n_samples": n_samples,
                    "method": "distribution_mixture_samples",
                    "note": "样本级分布混合（按权重对各模型分布抽样后重算分位），非分位点加权；"
                            "是否优于独立模型须由样本外回测证明"}

    # 回退：分位点加权（诚实标注）
    blended = blend_targets({k: v["targets"] for k, v in avail.items()}, weights)
    return {"available": True, "targets": blended, "members": list(avail.keys()),
            "weights": weights, "method": "quantile_point_weighted",
            "note": "分位点加权候选（样本不足，未做分布混合）；是否优于独立模型须由样本外回测证明"}
