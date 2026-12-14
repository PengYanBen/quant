"""预测业务编排：读取数据 -> 多模型 -> 汇总 -> 持久化。后台任务不阻塞主线程。

predict_one 运行统一 runner（统计基准/ARIMA/GARCH/EGARCH/HMM/LightGBM/XGBoost/融合），
base targets 仍取 statistical_mc（向后兼容），另附 models（各模型）+ ensemble_targets（融合）。
任何模型失败只标记 unavailable，不影响主结果。

P2-01：显式标注 primary_model=statistical_baseline（当前默认主结果为统计基准；ML/融合未证明更优）。
P2-03：受限线程池 + 有界任务队列(BoundedSemaphore) + 同参任务去重；队满抛 QueueFull（API 转 429）。
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, data_adapter, repository
from .. import services


class QueueFull(Exception):
    """任务排队已满（API 层转换为 429）。"""


def _name_of(code: str) -> str:
    try:
        return services.stock_name(code)
    except Exception:
        return str(code)


# P2-03：受限执行池，避免每次预测都无上限地起 daemon 线程
_executor = ThreadPoolExecutor(max_workers=max(1, int(config.PREDICTION_TASK_MAX_WORKERS)),
                               thread_name_prefix="pred-task")

# P2-03：总在途（排队 + 运行）上限 = worker 数 + 队列容量
_QUEUE_MAX = max(0, int(getattr(config, "PREDICTION_TASK_MAX_QUEUE", 16)))
_CAP = max(1, int(config.PREDICTION_TASK_MAX_WORKERS)) + _QUEUE_MAX
_sem = threading.BoundedSemaphore(_CAP)
_active = {}            # 去重键 -> task_id
_active_lock = threading.Lock()


def _enqueue(kind, key_payload, fn, *args, **kwargs):
    """提交后台任务：同参去重；超过总容量抛 QueueFull（不阻塞请求线程）。"""
    key = kind + ":" + "|".join(str(x) for x in key_payload)
    with _active_lock:
        if key in _active:
            return _active[key]          # 去重：相同参数的任务已在排队/运行，直接复用其 task_id
    if not _sem.acquire(blocking=False):
        raise QueueFull("预测任务队列已满（总容量 %d），请稍后重试" % _CAP)
    tid = repository.create_task(kind)
    with _active_lock:
        _active[key] = tid

    def _wrapped():
        try:
            _run_task(tid, fn, *args, **kwargs)
        finally:
            with _active_lock:
                _active.pop(key, None)
            _sem.release()

    try:
        _executor.submit(_wrapped)
    except Exception:
        with _active_lock:
            _active.pop(key, None)
        _sem.release()
        raise
    return tid


def predict_one(code: str, history_days=None, mc_sims=None) -> dict:
    code = str(code).strip()
    df, q = data_adapter.load_history(code, days=history_days)
    base = {"code": code, "name": _name_of(code), "model": "statistical_mc",
            "primary_model": "statistical_baseline",
            "primary_model_reason": "当前默认主结果为统计基准(Monte Carlo)；ML/融合未证明更优，仅作并列候选",
            "data_quality": q.to_dict(), "created": time.time()}
    if not q.ok:
        base.update({"error": q.reason or "数据不可用", "asof": q.date_max or "",
                     "current_close": None, "targets": {}, "probabilities": {},
                     "baselines": {}, "consistency": {}, "meta": {}})
        repository.save_prediction(base)
        return base
    try:
        from .models.runner import run_all_models
        # P1-02：把已获取的名称传入 runner 用于实时 ST 近似识别（不额外触网）
        models_out = run_all_models(df, code, mc_sims=mc_sims, name=base.get("name"))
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
    # P2-09：若该股已有历史共形校准，附加「校准后区间」；否则保持名义区间并标注
    try:
        _cal = repository.get_calibration(code)
    except Exception:
        _cal = {}
    if _cal:
        from .calibration import conformal as _conf
        base["calibrated_targets"] = _conf.widen_targets(base.get("targets"), _cal, code=code, current_close=base.get("current_close"), trade_date=base.get("asof"), name=base.get("name"))
        base["interval_type"] = "conformal_calibrated"
        base["calibration_applied"] = _cal
    else:
        base["interval_type"] = "nominal_p10_p90"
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
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    return _enqueue("predict", (",".join(sorted(codes)), history_days or ""),
                    run_prediction, codes, history_days)


def train_models(codes):
    """P2-08：训练并持久化版本化模型产物（不预测）。"""
    from .models import gbdt
    out = {}
    for code in codes:
        try:
            df, q = data_adapter.load_history(code)
            if not q.ok:
                out[code] = {"ok": False, "error": q.reason}
                continue
            out[code] = {"ok": True, "models": gbdt.train_and_persist(df, code)}
        except Exception as e:  # noqa
            out[code] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    return {"codes": list(codes), "trained": out}


def start_train_task(codes) -> str:
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    return _enqueue("train", (",".join(sorted(codes)),), train_models, codes)


def start_backtest_task(code, days=None, include_ml=False) -> str:
    from .backtest.walk_forward import run_backtest
    return _enqueue("backtest", (str(code), days or ""), run_backtest, code, days)


def start_compare_task(code, days=None) -> str:
    """多模型样本外对比任务（含 verdict 数据裁定）。"""
    from .backtest.compare import run_compare
    return _enqueue("compare", (str(code), days or ""), run_compare, code, days)
