"""预测业务编排：读取数据 -> 多模型 -> 汇总 -> 持久化。后台任务不阻塞主线程。

predict_one 运行统一 runner（统计基准/ARIMA/GARCH/EGARCH/HMM/LightGBM/XGBoost/融合），
base targets 仍取 statistical_mc（向后兼容），另附 models（各模型）+ ensemble_targets（融合）。
任何模型失败只标记 unavailable，不影响主结果。

P2-01：显式标注 primary_model=statistical_baseline（当前默认主结果为统计基准；ML/融合未证明更优）。
P2-03：受限线程池 + 有界任务队列(BoundedSemaphore) + 同参任务去重；队满抛 QueueFull（API 转 429）。
"""
import hashlib
import json
import math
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


def _typed_arg(x):
    if x is None:
        return ["null"]
    if isinstance(x, bool):
        return ["bool", x]
    if isinstance(x, int):
        return ["int", x]
    if isinstance(x, float):
        return ["float", x]
    if isinstance(x, str):
        return ["str", x]
    if isinstance(x, (list, tuple)):
        return ["list", [_typed_arg(i) for i in x]]
    return ["str", str(x)]


def _dedup_key(kind, key_payload):
    """R5-P2-08：规范化 JSON(kind+args，保留类型) -> SHA-256，规避字符串拼接碰撞。"""
    payload = {"kind": str(kind), "args": [_typed_arg(a) for a in (key_payload or [])]}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _enqueue(kind, key_payload, fn, *args, pass_tid=False, **kwargs):
    """提交后台任务：同参原子去重；超容量抛 QueueFull（不阻塞请求线程）。

    P2-05：去重检查、semaphore 占用、task 创建与登记在**同一临界区**内完成，
    消除「查重后解锁再占位」的并发竞态（100 个同参并发只会创建一个 task）；
    create_task / executor.submit 失败时均释放 semaphore 与去重占位，避免容量泄漏。
    锁内只做轻量 DB 写入（单条 INSERT），不执行长时间模型任务。
    """
    key = _dedup_key(kind, key_payload)
    with _active_lock:
        existing = _active.get(key)
        if existing is not None:
            return existing          # 去重：相同参数的任务已在排队/运行，直接复用其 task_id
        if not _sem.acquire(blocking=False):
            raise QueueFull("预测任务队列已满（总容量 %d），请稍后重试" % _CAP)
        try:
            tid = repository.create_task(kind)
        except Exception:
            _sem.release()
            raise
        _active[key] = tid

    def _wrapped():
        try:
            _run_task(tid, fn, *args, pass_tid=pass_tid, **kwargs)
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
    # 增量13.4 P0-03：正常预测入口建立真实数据/特征快照 -> 预测事件（携带真实分布）
    event_ctx = None
    _obs = None
    _event_status = "not_attempted"
    _fv0 = None
    try:
        from .models import persistence as _pers0
        _fv0 = _pers0.feature_version()
    except Exception:
        _fv0 = None
    try:
        from .collector import snapshot_service as _snap
        from . import timeutil as _timeutil
        _trade_day = str(q.date_max)
        _s = _snap.observe_and_snapshot(code, df, _trade_day)
        _obs = _s
        if _s.get("data", {}).get("ok") and _s.get("feature", {}).get("ok"):
            event_ctx = {
                "input_data_snapshot_id": _s["data"]["data_snapshot_id"],
                "feature_snapshot_id": _s["feature"]["feature_snapshot_id"],
                "data_as_of": _s["data"].get("data_as_of"),
                "feature_available_at": (_s["feature"].get("feature_computed_at")
                                         or _s["data"].get("fetched_at")),
                "data_fetched_at": _s["data"].get("fetched_at"),
                "prediction_cutoff": _timeutil.now_iso(),
                "first_observed_at": _s["data"].get("first_observed_at"),
                "vendor_published_at": _s["data"].get("vendor_published_at"),
                "source_record_id": _s.get("local_capture_evidence_id"),
                "trusted_publish_time": False,   # 本地采集证据 ≠ 严格发布时间 → forward_observed
                "local_hash_verified": _s.get("evidence_verified"),
                "model_version": getattr(config, "PREDICTION_MODEL_VERSION", None),
                "feature_version": _fv0,
                "calibration_version": None,
                "horizon": "T+1",
                "vendor": _s["data"].get("source"),
            }
            _event_status = "snapshot_ready"
        else:
            _event_status = "snapshot_failed"
    except Exception as _se:  # noqa
        _event_status = "snapshot_error: %s" % type(_se).__name__
    try:
        from .models.runner import run_all_models
        models_out = run_all_models(df, code, mc_sims=mc_sims, name=base.get("name"),
                                    event_context=event_ctx)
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
    base["prediction_events"] = models_out.get("_prediction_events")
    base["prediction_event_status"] = (_event_status if event_ctx is not None
                                       else ("event_persistence_skipped: %s" % _event_status))
    try:
        from .prediction_events import build_production_status, EVIDENCE_LIVE
        _evmode = EVIDENCE_LIVE if (_obs and _obs.get("evidence_verified")) else None
        base["production_status"] = build_production_status(
            _obs, prediction_events=models_out.get("_prediction_events"),
            has_distribution=bool(base.get("targets")), evidence_mode=_evmode)
    except Exception as _pse:  # noqa
        base["production_status"] = {"_schema": "production_status_v1",
                                     "error": "%s: %s" % (type(_pse).__name__, str(_pse)[:200])}
    # P2-02：仅当存在「未过期、版本一致、样本充足」的共形校准时附加校准后区间；
    # 无记录/过期/样本不足/版本不符 -> 退回名义 P10–P90 并如实标注原因（不得静默用旧校准）。
    _fv = None
    try:
        from .models import persistence as _pers
        _fv = _pers.feature_version()
    except Exception:
        _fv = None
    try:
        _cal_map, _cal_meta, _cal_ok, _cal_reason = repository.get_calibration_state(
            code,
            model_version=getattr(config, "PREDICTION_MODEL_VERSION", None),
            feature_version=_fv,
            max_age_days=getattr(config, "PREDICTION_CALIBRATION_TTL_DAYS", 30),
            min_samples=getattr(config, "PREDICTION_CALIBRATION_MIN_SAMPLES", 20))
    except Exception as _e:  # noqa
        _cal_map, _cal_meta, _cal_ok, _cal_reason = {}, {}, False, "calibration_error: %s" % type(_e).__name__
    if _cal_ok and _cal_map:
        from .calibration import conformal as _conf
        try:
            base["calibrated_targets"] = _conf.widen_targets(
                base.get("targets"), _cal_map, code=code,
                current_close=base.get("current_close"),
                trade_date=base.get("asof"), name=base.get("name"))
            base["interval_type"] = "conformal_calibrated"
            base["calibration_applied"] = _cal_meta
        except Exception as _ce:  # R5-P1-03：校准失败 fail-closed，回退已验证名义区间并标原因
            base["interval_type"] = "nominal_uncalibrated"
            base["calibration_rejected_reason"] = "calibration_finalize_failed: %s: %s" % (
                type(_ce).__name__, str(_ce)[:200])
            if _cal_meta:
                base["calibration_rejected_meta"] = _cal_meta
    else:
        if _cal_reason == "no_calibration":
            base["interval_type"] = "nominal_p10_p90"
        else:
            base["interval_type"] = "nominal_uncalibrated"
            base["calibration_rejected_reason"] = _cal_reason
            if _cal_meta:
                base["calibration_rejected_meta"] = _cal_meta
    repository.save_prediction(base)
    return base


def run_prediction(codes, history_days=None, mc_sims=None) -> dict:
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    results = [predict_one(c, history_days=history_days, mc_sims=mc_sims) for c in codes]
    return {"codes": codes, "count": len(results),
            "ok_count": sum(1 for r in results if not r.get("error")), "results": results}


def _run_task(task_id, fn, *args, pass_tid=False, **kwargs):
    try:
        repository.update_task(task_id, status="running")
        res = fn(task_id, *args, **kwargs) if pass_tid else fn(*args, **kwargs)
        repository.update_task(task_id, status="done", result=res)
    except Exception as e:  # noqa
        repository.update_task(task_id, status="error", error=str(e))


def start_prediction_task(codes, history_days=None) -> str:
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    return _enqueue("predict", (",".join(sorted(codes)), history_days),
                    run_prediction, codes, history_days)


def train_models(codes, training_cutoff=None, horizon_id="T+1"):
    """正式生产训练入口（增量8）：必须经 Phase1 严格多目标快照数据集，禁止 raw df / fixture。

    - 未显式提供 training_cutoff → fail-closed（不退回 raw df 训练）；
    - 按 horizon 从 Phase1 Store 构建 high/low/close 三目标严格数据集并过 Strict PIT Gate；
      当前 Phase1 仅 close 单目标标签 → 如实 BLOCKED（不补造、绝不用 fixture 冒充生产）；
    - 通过 Gate 后调用 multitarget.train_and_persist_artifact 训练 3×5 真实分位模型。
    """
    from .models import multitarget as _mt
    out = {}
    for code in codes:
        try:
            if training_cutoff is None or (isinstance(training_cutoff, str) and training_cutoff.strip() == ""):
                out[code] = {"ok": False,
                             "error": "training_cutoff_required_fail_closed: 训练必须显式提供 training_cutoff（禁止 raw df 训练）"}
                continue
            res = _mt.build_multitarget_dataset_from_store(
                code, horizon_id=horizon_id, training_cutoff=training_cutoff)
            if not res.get("trainable"):
                out[code] = {"ok": False, "status": res.get("status", "blocked"),
                             "error": "multitarget_strict_dataset_blocked",
                             "reason": res.get("reason"),
                             "failed_count": res.get("failed_count"),
                             "sample_failures": res.get("sample_failures"),
                             "horizon": horizon_id,
                             "strict_gate": res.get("strict_gate")}
                continue
            # ---- P0-01（增量10）：Gate PASS 且数据集可训练 → 真训练 3 目标 × 5 分位 = 15 模型 ----
            dataset = res["dataset"]
            try:
                models, manifest = _mt.train_and_persist_artifact(
                    dataset, code, kind="lightgbm", purpose="production")
            except Exception as te:  # noqa
                out[code] = {"ok": False, "status": "train_failed",
                             "error": "%s: %s" % (type(te).__name__, te),
                             "horizon": horizon_id,
                             "dataset_fingerprint": dataset.get("matrix_fingerprint")}
                continue
            # Reload 校验
            reload_ok = False
            reloaded = None
            try:
                reg = _mt.ModelArtifactRegistry(purpose="production")
                reloaded = reg.load(code, "lightgbm", expected_fingerprint=dataset.get("matrix_fingerprint"))
                reload_ok = reloaded is not None
            except Exception:
                reload_ok = False
            # Predict 校验（P1-05：真实最新特征行 + 结构/质量分开校验）
            predict_ok = False
            predict_error = None
            predict_structure_ok = False
            predict_quality_ok = False
            predict_fsid = None
            predict_cur = None
            try:
                samples = dataset.get("samples") or []
                if reloaded is not None and samples:
                    _m2, _man2 = reloaded
                    _cols = dataset.get("columns") or []
                    _smp = samples[-1]                       # 真实最新 anchor 的特征行（非首条）
                    predict_fsid = _smp.get("feature_snapshot_id")
                    _row = [float(_smp["feature_values"][c]) for c in _cols]
                    predict_cur = float(_smp.get("anchor_price") or 100.0)
                    _pres = _mt.predict(_m2, _row, predict_cur)
                    _tgt = _pres[0] if isinstance(_pres, tuple) else _pres
                    _qk = ("p10", "p25", "p50", "p75", "p90")
                    _struct = all(t in _tgt for t in ("high", "low", "close"))
                    if _struct:
                        for t in ("high", "low", "close"):
                            for q in _qk:
                                v = _tgt[t].get(q)
                                if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
                                    _struct = False; break
                            if not _struct:
                                break
                    if _struct:
                        for q in _qk:
                            if float(_tgt["high"][q]) < float(_tgt["low"][q]) - 1e-9:
                                _struct = False; break
                    predict_structure_ok = bool(_struct)
                    _qual = True
                    if predict_structure_ok:
                        for t in ("high", "low", "close"):
                            if not all(float(_tgt[t][_qk[i]]) <= float(_tgt[t][_qk[i + 1]]) + 1e-9 for i in range(4)):
                                _qual = False; break
                    predict_quality_ok = bool(_qual)
                    predict_ok = predict_structure_ok
                    if not predict_structure_ok:
                        predict_error = "predict_structure_invalid"
                else:
                    predict_error = "no_reloaded_models_or_samples"
            except Exception as pe:  # noqa
                predict_error = "%s: %s" % (type(pe).__name__, pe)
            n_models = sum(len(v) for v in (models or {}).values()) if isinstance(models, dict) else 0
            out[code] = {
                "ok": bool(reload_ok and predict_ok),
                "status": "trained" if (reload_ok and predict_ok) else "trained_incomplete",
                "artifact_id": manifest.get("artifact_id"),
                "n_models": n_models,
                "reload_ok": reload_ok,
                "predict_ok": predict_ok,
                "predict_structure_ok": predict_structure_ok,
                "predict_quality_ok": predict_quality_ok,
                "predict_feature_snapshot_id": predict_fsid,
                "predict_cur_price": predict_cur,
                "predict_error": predict_error,
                "horizon": horizon_id,
                "dataset_fingerprint": dataset.get("matrix_fingerprint"),
                "training_cutoff": dataset.get("training_cutoff"),
                "training_sample_count": dataset.get("n_train"),
                "model_version": manifest.get("model_version"),
                "strict_gate_status": manifest.get("strict_gate_status"),
                "gate_version": manifest.get("gate_version"),
            }
        except Exception as e:  # noqa
            out[code] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    return {"codes": list(codes), "horizon": horizon_id, "trained": out}


def start_train_task(codes, training_cutoff=None, horizon_id="T+1") -> str:
    """P0-01：透传 training_cutoff 与 horizon_id 到后台训练（逐 horizon 独立训练）。"""
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    tc = (str(training_cutoff).strip() if training_cutoff not in (None, "") else None)
    hid = (str(horizon_id).strip() or "T+1")
    return _enqueue("train", (",".join(sorted(codes)), tc, hid), train_models, codes, tc, hid)


def start_backtest_task(code, days=None, include_ml=False) -> str:
    from .backtest.walk_forward import run_backtest
    return _enqueue("backtest", (str(code), days), run_backtest, code, days)


def start_compare_task(code, days=None, refit_interval=None) -> str:
    """多模型样本外对比任务（含 verdict 数据裁定）。

    P2-06：refit_interval 控制 ML 重训频率（1=daily_refit, >1=rolling_refit）。
    """
    from .backtest.compare import run_compare
    return _enqueue("compare", (str(code), days, refit_interval),
                    run_compare, code, days, refit_interval=refit_interval)


def start_multi_horizon_task(codes, base_date=None, horizon_ids=None, mode=None) -> str:
    """P2-05：多周期预测后台任务化（复用受限线程池 + 同参去重 + 进度回报）。

    返回 task_id；任务进度写入 tasks.progress，可通过
    GET /api/prediction/task/{tid} 或 GET /api/prediction/multi-horizon/task/{tid}
    轮询（percent / completed / total / total_stocks / current_stock / stage）。
    """
    from . import multi_horizon
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    hid = list(horizon_ids or [])
    mode_v = mode or multi_horizon.MODE_A

    def _job(task_id):
        return multi_horizon.run_multi_horizon(
            codes, base_date=base_date, horizon_ids=(hid or None), mode=mode_v,
            progress_cb=lambda p: repository.update_task_progress(task_id, p))

    return _enqueue("multi_horizon",
                    (",".join(sorted(codes)), str(base_date), ",".join(hid), str(mode_v)),
                    _job, pass_tid=True)
