"""预测业务编排：读取数据 -> 特征 -> 统计基准 -> 汇总 -> 持久化。

同步核心 predict_one / run_prediction；后台任务 start_prediction_task 用线程，
不阻塞 FastAPI 主线程，状态写 tasks 表供查询。
"""
import threading
import time

from . import config, data_adapter, repository
from .models.statistical.baseline import predict_statistical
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
        r = predict_statistical(df, code, mc_sims=mc_sims)
    except Exception as e:  # noqa
        base.update({"error": "预测计算失败: %s" % e, "asof": q.date_max or "",
                     "current_close": float(df["close"].iloc[-1]), "targets": {},
                     "probabilities": {}, "baselines": {}, "consistency": {}, "meta": {}})
        repository.save_prediction(base)
        return base
    base.update({"asof": q.date_max, "current_close": r["current_close"],
                 "targets": r["targets"], "probabilities": r["probabilities"],
                 "baselines": r["baselines"], "consistency": r["consistency"], "meta": r["meta"]})
    repository.save_prediction(base)
    return base


def run_prediction(codes, history_days=None, mc_sims=None) -> dict:
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    results = [predict_one(c, history_days=history_days, mc_sims=mc_sims) for c in codes]
    return {"codes": codes, "count": len(results),
            "ok_count": sum(1 for r in results if not r.get("error")),
            "results": results}


def _run_task(task_id, fn, *args, **kwargs):
    try:
        repository.update_task(task_id, status="running")
        res = fn(*args, **kwargs)
        repository.update_task(task_id, status="done", result=res)
    except Exception as e:  # noqa
        repository.update_task(task_id, status="error", error=str(e))


def start_prediction_task(codes, history_days=None) -> str:
    tid = repository.create_task("predict")
    t = threading.Thread(target=_run_task, args=(tid, run_prediction, codes, history_days),
                         daemon=True)
    t.start()
    return tid


def start_backtest_task(code, days=None) -> str:
    from .backtest.walk_forward import run_backtest
    tid = repository.create_task("backtest")
    t = threading.Thread(target=_run_task, args=(tid, run_backtest, code, days), daemon=True)
    t.start()
    return tid
