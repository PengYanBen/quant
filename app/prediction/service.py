"""预测业务编排：读取数据 -> 多模型 -> 汇总 -> 持久化。后台任务不阻塞主线程。

predict_one 运行统一 runner（统计基准/ARIMA/GARCH/EGARCH/HMM/LightGBM/XGBoost/融合），
base targets 仍取 statistical_mc（向后兼容），另附 models（各模型）+ ensemble_targets（融合）。
任何模型失败只标记 unavailable，不影响主结果。
"""
import threading
import time

from . import config, data_adapter, repository
from .. import services


def _name_of(code: str) -> str:
    try:
        return services.stock_name(code)
    except Exception:
        return str(code)


def predict_one(code: str, history_days=None, mc_sims=None) -> dict:
    code = str(code).strip()
    df, q = data_adapter.load_history(code, days=history_days)
    base = {"code": code, "name": _name_of(code), "model": "statistical_mc",
            "data_quality": q.to_dict(), "created": time.time()}
    if not q.ok:
        base.update({"error": q.reason or "数据不可用", "asof": q.date_max or "",
                     "current_close": None, "targets": {}, "probabilities": {},
                     "baselines": {}, "consistency": {}, "meta": {}})
        repository.save_prediction(base)
        return base
    try:
        from .models.runner import run_all_models
        models_out = run_all_models(df, code, mc_sims=mc_sims)
    except Exception as e:  # noqa
        models_out = {"statistical_mc": {"available": False,
                                         "error": "%s: %s" % (type(e).__name__, e)}}
    mc = models_out.get("statistical_mc", {})
    if not mc.get("available"):
        base.update({"error": "预测计算失败: %s" % mc.get("error", "unknown"),
                     "asof": q.date_max or "",
                     "current_close": float(df["close"].iloc[-1]),
                     "targets": {}, "probabilities": {}, "baselines": {},
                     "consistency": {}, "meta": {}})
        repository.save_prediction(base)
        return base
    ens = models_out.get("ensemble", {})
    base.update({
        "asof": q.date_max,
        "current_close": mc.get("meta", {}).get("current_close", float(df["close"].iloc[-1])),
        "targets": mc["targets"], "probabilities": mc["probabilities"],
        "baselines": mc["baselines"], "consistency": mc["consistency"], "meta": mc.get("meta", {}),
        "models": models_out,
        "ensemble_targets": ens.get("targets"),
        "ensemble_available": bool(ens.get("available")),
    })
    repository.save_prediction(base)
    return base


def run_prediction(codes, history_days=None, mc_sims=None) -> dict:
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    results = [predict_one(c, history_days=history_days, mc_sims=mc_sims) for c in codes]
    return {"codes": codes, "count": len(results),
            "ok_count": sum(1 for r in results if not r.get("error")), "results": results}


def _run_task(task_id, fn, *args, **kwargs):
    try:
        repository.update_task(task_id, status="running")
        res = fn(*args, **kwargs)
        repository.update_task(task_id, status="done", result=res)
    except Exception as e:  # noqa
        repository.update_task(task_id, status="error", error=str(e))


def start_prediction_task(codes, history_days=None) -> str:
    tid = repository.create_task("predict")
    threading.Thread(target=_run_task, args=(tid, run_prediction, codes, history_days),
                     daemon=True).start()
    return tid


def start_backtest_task(code, days=None, include_ml=False) -> str:
    from .backtest.walk_forward import run_backtest
    tid = repository.create_task("backtest")
    threading.Thread(target=_run_task, args=(tid, run_backtest, code, days),
                     daemon=True).start()
    return tid


def start_compare_task(code, days=None) -> str:
    """迭代3：多模型样本外对比任务（含 verdict 数据裁定）。"""
    from .backtest.compare import run_compare
    tid = repository.create_task("compare")
    threading.Thread(target=_run_task, args=(tid, run_compare, code, days),
                     daemon=True).start()
    return tid
