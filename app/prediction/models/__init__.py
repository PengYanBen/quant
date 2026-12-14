"""模型注册与可用性状态（诚实反映：哪些已实现、哪些依赖缺失未启用）。

第一版已实现（纯 numpy/pandas，自包含）：statistical_mc / atr_baseline / naive。
ARIMA/GARCH/EGARCH/HMM/LightGBM/XGBoost/ensemble_full 作为后续增量，
此处检测可选依赖是否安装，未安装则 available=False 并给出原因（不伪造结果）。
"""


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def models_status() -> list:
    statsmodels = _has("statsmodels")
    arch = _has("arch")
    hmmlearn = _has("hmmlearn")
    lightgbm = _has("lightgbm")
    xgboost = _has("xgboost")
    return [
        # ---- 已实现（第一版纵切片）----
        {"key": "statistical_mc", "name": "Monte Carlo 经验分布(统计)", "group": "statistical",
         "available": True, "note": "经验 OHLC 联合分布 bootstrap，产出 high/low/close 分位数与方向概率"},
        {"key": "atr_baseline", "name": "ATR 波动区间基准", "group": "baseline",
         "available": True, "note": "close=今收，high/low=今收±ATR14"},
        {"key": "naive", "name": "昨收不变基准", "group": "baseline",
         "available": True, "note": "high=low=close=今收"},
        # ---- 后续增量（依赖缺失则不可用）----
        {"key": "arima", "name": "ARIMA(收益)", "group": "statistical",
         "available": statsmodels, "note": "需 statsmodels" if not statsmodels else "可扩展实现"},
        {"key": "garch", "name": "GARCH(波动)", "group": "statistical",
         "available": arch, "note": "需 arch" if not arch else "可扩展实现"},
        {"key": "egarch", "name": "EGARCH(非对称波动)", "group": "statistical",
         "available": arch, "note": "需 arch" if not arch else "可扩展实现"},
        {"key": "hmm", "name": "HMM(市场状态)", "group": "statistical",
         "available": hmmlearn, "note": "需 hmmlearn" if not hmmlearn else "可扩展实现"},
        {"key": "lightgbm", "name": "LightGBM 分位回归", "group": "ml",
         "available": lightgbm, "note": "需 lightgbm" if not lightgbm else "可扩展实现"},
        {"key": "xgboost", "name": "XGBoost 分位回归", "group": "ml",
         "available": xgboost, "note": "需 xgboost" if not xgboost else "可扩展实现"},
        {"key": "ensemble", "name": "模型融合", "group": "ensemble",
         "available": True, "note": "第一版=统计基准结果；多模型融合待独立模型就绪后经样本外证明再加权"},
    ]


def available_map() -> dict:
    return {m["key"]: m["available"] for m in models_status()}
