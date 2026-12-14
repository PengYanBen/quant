"""统一模型运行器：一次运行所有可用模型，返回 {model_key: 结果dict}。

每个模型独立 try/except：任何模型失败/缺库只标记 available=False，不影响其它模型与主流程。
P1-03：所有模型产出的分位价格最终都经 _common.finalize_targets 施加同一涨跌停约束，
       避免"统计模型截断、ML/融合不截断"的不一致。
"""
from __future__ import annotations

from .statistical.baseline import predict_statistical
from .statistical import advanced
from .machine_learning import gbdt
from .ensemble.ensemble import build_ensemble
from ._common import finalize_targets
from .. import trading_rules


def _finalize_model(v: dict, cur_close: float, rule) -> dict:
    if isinstance(v, dict) and v.get("available") and v.get("targets"):
        try:
            v["targets"] = finalize_targets(v["targets"], cur_close, rule)
        except Exception as e:  # noqa
            v["targets_finalize_error"] = "%s: %s" % (type(e).__name__, e)
    return v


def run_all_models(df, code, mc_sims=None) -> dict:
    cur_close = float(df["close"].iloc[-1])
    rule = trading_rules.get_rule(code, reference_price=cur_close)
    out = {}

    try:
        mc = predict_statistical(df, code, mc_sims=mc_sims, rule=rule)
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

    # P1-03：先对每个提供 targets 的模型统一施加涨跌停约束，再据以构建融合
    for k in ("statistical_mc", "lightgbm", "xgboost"):
        if k in out:
            _finalize_model(out[k], cur_close, rule)

    try:
        out["ensemble"] = build_ensemble(out)
        _finalize_model(out["ensemble"], cur_close, rule)
    except Exception as e:  # noqa
        out["ensemble"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    out["_rule"] = rule.to_dict()
    return out
