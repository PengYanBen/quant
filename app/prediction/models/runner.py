"""统一模型运行器：一次运行所有可用模型，返回 {model_key: 结果dict}。

每个模型独立 try/except：任何模型失败/缺库只标记 available=False，不影响其它模型与主流程。
"""
from __future__ import annotations

from .statistical.baseline import predict_statistical
from .statistical import advanced
from .machine_learning import gbdt
from .ensemble.ensemble import build_ensemble


def run_all_models(df, code, mc_sims=None) -> dict:
    out = {}
    try:
        mc = predict_statistical(df, code, mc_sims=mc_sims)
        out["statistical_mc"] = {
            "available": True,
            "targets": mc["targets"], "probabilities": mc["probabilities"],
            "baselines": mc["baselines"], "consistency": mc["consistency"], "meta": mc["meta"],
        }
    except Exception as e:  # noqa
        out["statistical_mc"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    out["arima"] = advanced.run_arima(df)
    out["garch"] = advanced.run_garch(df)
    out["egarch"] = advanced.run_egarch(df)
    out["hmm"] = advanced.run_hmm(df)
    out["lightgbm"] = gbdt.run_lightgbm(df)
    out["xgboost"] = gbdt.run_xgboost(df)

    try:
        out["ensemble"] = build_ensemble(out)
    except Exception as e:  # noqa
        out["ensemble"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}
    return out
