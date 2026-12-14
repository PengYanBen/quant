"""统一模型运行器：一次运行所有可用模型，返回 {model_key: 结果dict}。

每个模型独立 try/except：任何模型失败/缺库只标记 available=False，不影响其它模型与主流程。

P1-03：抽出 predict_equity_bundle()（统计/ML/融合 + 统一 finalize），线上预测与 Compare 回测
       共用同一函数，避免"统计模型截断、ML/融合不截断"。
P1-02：run_all_models 支持 trade_date / status / name，规则按交易日与状态选择（见 trading_rules）；
       name 仅用于实时 ST 近似识别（历史回测请传 status 或留空，避免网络/未来信息）。
"""
from __future__ import annotations

from .statistical.baseline import predict_statistical
from .statistical import advanced
from .machine_learning import gbdt
from .ensemble.ensemble import build_ensemble
from ._common import finalize_targets
from .. import trading_rules, security_status
from .. import config as pconfig


def _finalize_model(v: dict, cur_close: float, rule) -> dict:
    if isinstance(v, dict) and v.get("available") and v.get("targets"):
        try:
            v["targets"] = finalize_targets(v["targets"], cur_close, rule)
        except Exception as e:  # noqa
            v["targets_finalize_error"] = "%s: %s" % (type(e).__name__, e)
    return v


def build_rule(code, cur_close, trade_date=None, status=None, name=None):
    """按交易日 + 状态构建交易规则（P1-02）。status 缺省时用 security_status 快照。"""
    if status is None:
        status = security_status.get_status(code, trade_date, name=name)
    rule = trading_rules.get_rule(code, trade_date=trade_date,
                                  reference_price=cur_close, status=status)
    return rule, status


def predict_equity_bundle(df, code, rule, mc_sims=None, use_model_cache=False):
    """P1-03 统一后处理核心：statistical_mc / lightgbm / xgboost / ensemble 全部经
    finalize_targets 施加同一涨跌停约束。线上预测、Walk-Forward、Compare 必须复用本函数。

    返回 (out, cur_close)；out 含 statistical_mc(完整 mc 结果) 与各模型 targets。
    """
    cur_close = float(df["close"].iloc[-1])
    out = {}

    try:
        mc = predict_statistical(df, code, mc_sims=mc_sims, rule=rule)
        out["statistical_mc"] = {"available": True, **mc}
    except Exception as e:  # noqa
        out["statistical_mc"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    out["lightgbm"] = gbdt.run_lightgbm(df, code=code, use_cache=use_model_cache)
    out["xgboost"] = gbdt.run_xgboost(df, code=code, use_cache=use_model_cache)

    # 先对基础模型统一施加约束，再据以构建融合
    for k in ("statistical_mc", "lightgbm", "xgboost"):
        if k in out:
            _finalize_model(out[k], cur_close, rule)

    try:
        out["ensemble"] = build_ensemble(out)
        _finalize_model(out["ensemble"], cur_close, rule)
    except Exception as e:  # noqa
        out["ensemble"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    # P2-02：samples 仅用于样本级融合，剔除后再返回，避免大数组落库/序列化膨胀
    for _m in out.values():
        if isinstance(_m, dict):
            _m.pop("samples", None)
    return out, cur_close


def run_all_models(df, code, mc_sims=None, trade_date=None, status=None, name=None) -> dict:
    code = str(code).strip()
    cur_close = float(df["close"].iloc[-1])
    rule, status = build_rule(code, cur_close, trade_date=trade_date, status=status, name=name)
    out, cur_close = predict_equity_bundle(df, code, rule, mc_sims,
                                           use_model_cache=getattr(pconfig, "PREDICTION_MODEL_CACHE", True))

    # 进阶统计模型（不进融合，仅并列展示）
    out["arima"] = advanced.run_arima(df)
    out["garch"] = advanced.run_garch(df)
    out["egarch"] = advanced.run_egarch(df)
    out["hmm"] = advanced.run_hmm(df)

    out["_rule"] = rule.to_dict()
    out["_status"] = status
    return out
