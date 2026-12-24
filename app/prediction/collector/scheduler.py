"""增量12 P0-03 可靠每日收盘调度器（增量12.1 P0-01 加固：运行锁绑定真实任务生命周期）。

变更（增量12.1 P0-01，修复「超时后运行锁提前释放」）：
- 运行锁改用 SQLite 持久化任务注册表（run_task_store），跨进程安全（非 threading.Lock）；
- ``thread.join(timeout)`` 超时 ≠ 线程停止：超时后**不释放锁**，任务继续后台运行并靠心跳维持锁；
- 锁只在 worker 线程**真正结束**时释放（worker finally 写终态并释放，且仅释放自己持有的锁）；
- 记录 task_id / status / pid / host / 进程启动令牌 / started_at / last_heartbeat / timed_out；
- 提供 ``get_run_status(task_id)`` 真实运行状态查询；
- 进程重启区分：正常完成 / 失败 / 超时仍运行 / 崩溃遗留(orphaned)，安全恢复不误删活跃锁；
- ``Scheduler.stop()`` 诚实汇报后台任务是否真的终止（不再无条件 True）。

其余保持增量12语义：时区固定 Asia/Shanghai；只在有效交易日、收盘后（可配置延迟）执行；
每个交易日唯一批次（already_done 检测）；失败重试、单股票失败隔离、任务超时、优雅停止；
异常一律记录日志（不静默吞）；提供 health() 与手动 run_once()；默认关闭（COLLECTOR_SCHEDULER_ENABLED=0）。
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import threading
import time
import uuid

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

from . import collection_repository as crepo
from . import collector_service
from . import maturity_service
from . import run_task_store
from .. import config
from .. import timeutil
from .. import trading_calendar as tcal

_log = logging.getLogger("collector.scheduler")
TZ = "Asia/Shanghai"

# 兼容旧接口 _acquire_lock/_release_lock 使用的固定任务名（不参与真实调度）
_LEGACY_LOCK_TASK = "__legacy_lock__"


def _now_tz():
    return timeutil.now()


def _lock_path():
    """兼容旧接口：返回诊断用锁文件路径（已不使用文件锁）。"""
    d = os.path.dirname(os.path.abspath(config.PREDICTION_DB_PATH)) or "."
    return os.path.join(d, "collector_run.lock")


def _stale_after():
    return int(getattr(config, "COLLECTOR_LOCK_STALE_SEC", 120))


def _heartbeat_sec():
    return max(1, int(getattr(config, "COLLECTOR_HEARTBEAT_SEC", 5)))


def _acquire_lock(timeout_sec=1800):
    """兼容旧接口：以固定任务名获取运行锁（供既有调用/测试）。返回 bool。"""
    r = run_task_store.acquire(_LEGACY_LOCK_TASK, "", int(timeout_sec),
                               stale_after=_stale_after(), now_iso=timeutil.now_iso())
    return bool(r.get("acquired"))


def _release_lock():
    """兼容旧接口：结束并释放 __legacy_lock__ 任务锁。"""
    run_task_store.finish(_LEGACY_LOCK_TASK, "completed", timeutil.now_iso())


def _production_models():
    return [x.strip() for x in os.getenv("PREDICTION_PRODUCTION_MODELS", "statistical_mc").split(",") if x.strip()]


def _production_horizons():
    return [x.strip() for x in os.getenv("PREDICTION_PRODUCTION_HORIZONS", "T+1,T+3,T+5").split(",") if x.strip()]


def run_cycle(symbols, trade_date=None, days=None):
    # 阶段1：真实行情采集 + 不可变快照 + 特征快照（复用 collector；写 collection_state 供幂等/重试/状态）
    col = collector_service.run_daily_collection(symbols, trade_date=trade_date, days=days)
    # 阶段2：标签成熟（基于 collection_state 的 data snapshot）
    mat = maturity_service.process_maturity(symbols=symbols)
    # 阶段3（本轮 P0-01）：正式预测生产闭环 —— 复用既有 production.scheduler.run_daily：
    #   produce_events（多模型预测→prediction_event 持久化，复用内容幂等快照）→ run_oos（真实成熟标签评价）。
    #   不新建调度器；生产阶段失败/阻断如实记录（不静默）。标签沿用上面 collector 成熟结果(do_maturity=False)。
    prod = None
    try:
        from ..production import scheduler as _prod_sched
        prod = _prod_sched.run_daily(symbols, trade_date=trade_date,
                                     horizons=_production_horizons(), models=_production_models(),
                                     force=True, do_maturity=False, do_oos=True)
    except Exception as e:  # noqa
        _log.exception("production run_daily failed in run_cycle")
        prod = {"status": "failed", "error": "%s: %s" % (type(e).__name__, str(e)[:300]),
                "phases": {"production": "failed", "maturity": "skipped", "oos": "skipped"}}
    return {"collection": col, "maturity": mat, "production": prod}


def _already_done_today(trade_date):
    """当天是否已完成（含生产/OOS 全阶段）。生产失败时返回 False → 允许自动重试。"""
    try:
        tasks = run_task_store.list_tasks(trade_date=str(trade_date), limit=30)
    except Exception:  # noqa
        tasks = []
    for t in tasks:
        if t.get("status") in ("running", "timeout", "timeout_running", "orphaned"):
            continue
        ps = None
        try:
            rj = t.get("result_json")
            ps = json.loads(rj) if rj else None
        except Exception:
            ps = None
        ov = None
        if isinstance(ps, dict):
            ov = (ps.get("phases") or {}).get("overall")
        if ov:
            return ov == "completed"
    # 旧数据兜底：仅按采集 runs 判定（新流程总会写带 phases 的任务记录，故仅在无新记录时命中）
    for r in crepo.list_runs(limit=10):
        if r.get("trade_date") == str(trade_date) and r.get("status") in ("complete", "partial"):
            return True
    return False


def should_run(now=None):
    now = now or _now_tz()
    d = now.strftime("%Y-%m-%d")
    info = {"now": now.isoformat(), "trade_date": d, "is_trading_day": False,
            "after_close": False, "already_done": False, "should_run": False, "reason": ""}
    try:
        info["is_trading_day"] = bool(tcal.is_trading_day(d))
    except Exception as e:  # noqa
        info["reason"] = "calendar_error:%s" % e
        return info
    if not info["is_trading_day"]:
        info["reason"] = "not_trading_day"
        return info
    close_h = int(getattr(config, "COLLECTOR_CLOSE_HOUR", 15))
    delay = int(getattr(config, "COLLECTOR_POST_CLOSE_DELAY_SEC", 300))
    close_dt = now.replace(hour=close_h, minute=0, second=0, microsecond=0)
    after = (now - close_dt).total_seconds() >= delay
    info["after_close"] = after
    if not after:
        info["reason"] = "before_close_or_delay"
        return info
    info["already_done"] = _already_done_today(d)
    if info["already_done"]:
        info["reason"] = "already_done_today"
        return info
    info["should_run"] = True
    info["reason"] = "ok"
    return info


def _maturity_status(mat):
    """成熟阶段状态：completed / pending / partial / failed / skipped。

    - completed：全部应处理记录成功（或无可处理记录）。
    - pending  ：仅正常等待未来交易日成熟，无任何处理失败。
    - partial  ：部分成功、部分失败（failed>0 且 matured>0 或 pending>0）。
    - failed   ：全部失败或阶段无法执行/无法解析。
    只要 failed>0，绝不返回 completed/ok（不得把部分失败标记为成功）。
    """
    if mat is None:
        return "skipped"
    if isinstance(mat, dict) and mat.get("error"):
        return "failed"
    try:
        failed = int(mat.get("failed") or 0)
        matured = int(mat.get("matured") or 0)
        pending = int(mat.get("pending") or 0)
    except Exception:
        return "failed"
    if failed > 0:
        if matured > 0 or pending > 0:
            return "partial"
        return "failed"
    if pending > 0:
        return "pending"
    return "completed"


def _maturity_detail(mat):
    """成熟阶段明细：matured/pending/failed 计数 + 失败原因，供 health/status 展示。
    区分「正常等待未来交易日成熟(pending)」与「标签计算/持久化失败(failed)」。"""
    if not isinstance(mat, dict):
        return None
    try:
        matured = int(mat.get("matured") or 0)
        pending = int(mat.get("pending") or 0)
        failed = int(mat.get("failed") or 0)
    except Exception:
        return None
    reasons = list(mat.get("failed_reasons") or [])
    if not reasons:
        for r in (mat.get("results") or []):
            if r.get("status") in ("error", "no_snapshot", "no_data_snapshot"):
                tag = "%s%s" % (r.get("symbol", ""),
                                ("/" + str(r.get("horizon"))) if r.get("horizon") else "")
                reasons.append("%s:%s" % (tag, r.get("reason") or r.get("status")))
    seen = []
    for x in reasons:
        if x not in seen:
            seen.append(x)
    return {"matured": matured, "pending": pending, "failed": failed,
            "failed_reasons": seen[:50]}


def _combine_overall(col_status, prod_phase, mat_status, oos_status, persist_errors,
                     prod_overall=None):
    """把四阶段结果汇总为任务终态：completed / partial / blocked / failed。"""
    if col_status not in ("complete", "partial"):
        return "failed"
    if prod_phase == "failed" or mat_status == "failed" or oos_status == "failed" or persist_errors:
        return "failed"
    if prod_phase == "blocked" or prod_overall == "blocked":
        return "blocked"
    if (prod_phase == "partial" or col_status == "partial"
            or prod_overall == "partial" or mat_status == "partial"):
        return "partial"
    if (prod_phase in (None, "skipped")) and (prod_overall in (None, "skipped")):
        return "partial"
    return "completed"


def _phase_summary(res, error=None):
    """阶段化状态摘要：collection / production / maturity / oos 分别记录，overall 反映全部阶段。

    修复 P0：此前 _derive_task_status 只看 collection.status，导致「行情成功、预测生产失败」
    仍被标记 completed 且当天不再重试。本函数让生产/成熟/OOS 失败如实反映到 overall。
    prod 缺失（旧调用/单测注入仅含 collection）时保持向后兼容：按 collection 判定。
    """
    res = res or {}
    out = {"collection": "skipped", "production": "skipped", "maturity": "skipped",
           "maturity_detail": None, "oos": "skipped", "overall": "failed", "error": error,
           "persist_errors": [], "last_run_trade_date": None}
    if error:
        return out
    col = res.get("collection") or {}
    col_status = col.get("status") or "complete"
    out["collection"] = col_status
    out["maturity"] = _maturity_status(res.get("maturity"))
    out["maturity_detail"] = _maturity_detail(res.get("maturity"))
    prod = res.get("production")
    if prod is None:
        out["production"] = "skipped"
        out["oos"] = "skipped"
        out["overall"] = "completed" if col_status in ("complete", "partial") else "failed"
        return out
    phases = prod.get("phases") or {}
    out["production"] = phases.get("production") or prod.get("status") or "failed"
    out["oos"] = phases.get("oos") or "skipped"
    out["persist_errors"] = list(prod.get("persist_errors") or [])
    out["last_run_trade_date"] = prod.get("trade_date")
    out["overall"] = _combine_overall(col_status, out["production"], out["maturity"],
                                      out["oos"], out["persist_errors"], prod.get("status"))
    return out


def _derive_task_status(box):
    """worker 结束后，按全部阶段（采集/生产/成熟/OOS）映射任务终态。"""
    return _phase_summary(box.get("res"), box.get("error"))["overall"]


def run_once(symbols, trade_date=None, days=None, force=False, timeout_sec=None, task_id=None):
    """执行一次（采集+成熟）。运行锁防并发；超时**不释放锁**（任务仍在后台运行）。

    force 仅忽略 already_done 语义（此处未使用 already_done），仍受锁保护。
    """
    timeout_sec = int(timeout_sec or getattr(config, "COLLECTOR_RUN_TIMEOUT_SEC", 1800))
    trade_date = trade_date or _now_tz().strftime("%Y-%m-%d")
    task_id = task_id or ("task-" + uuid.uuid4().hex[:16])

    acq = run_task_store.acquire(task_id, trade_date, timeout_sec,
                                 stale_after=_stale_after(), now_iso=timeutil.now_iso())
    if not acq.get("acquired"):
        return {"status": "locked", "trade_date": trade_date, "task_id": acq.get("task_id"),
                "message": "another run in progress"}

    started = time.time()
    box = {}
    hb_stop = threading.Event()

    def _heartbeat_loop():
        interval = _heartbeat_sec()
        while not hb_stop.wait(interval):
            try:
                run_task_store.heartbeat(task_id, timeutil.now_iso())
            except Exception:  # noqa
                _log.exception("heartbeat failed task=%s", task_id)

    def _work():
        try:
            box["res"] = run_cycle(symbols, trade_date=trade_date, days=days)
        except Exception as e:  # noqa  记录而非静默吞
            box["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            _log.exception("collector run_cycle failed")
        finally:
            hb_stop.set()
            dur = time.time() - started
            try:
                _summary = _phase_summary(box.get("res"), box.get("error"))
                tstatus = _summary["overall"]
                try:
                    rj = json.dumps({"duration": dur, "phases": _summary,
                                     "status": _summary["overall"]}, default=str)[:4000]
                except Exception:
                    rj = None
                # 锁只在任务真正结束时释放（且仅释放自己持有的锁）
                run_task_store.finish(task_id, tstatus, timeutil.now_iso(),
                                      result_json=rj, error=box.get("error"))
            except Exception:  # noqa
                _log.exception("finish() failed task=%s", task_id)

    hb_thread = threading.Thread(target=_heartbeat_loop, name="collector-hb-" + task_id, daemon=True)
    hb_thread.start()
    t = threading.Thread(target=_work, name="collector-run-" + task_id, daemon=True)
    t.start()
    t.join(timeout_sec)
    dur = time.time() - started

    if t.is_alive():
        # 超时：任务仍在后台执行 → **不释放锁**；标记 timed_out，心跳持续维持锁直到真正结束
        try:
            run_task_store.set_timed_out(task_id)
        except Exception:  # noqa
            _log.exception("set_timed_out failed task=%s", task_id)
        return {"status": "timeout", "trade_date": trade_date, "task_id": task_id, "duration": dur,
                "message": "run exceeded %ds (task continues in background; lock retained until it ends)"
                           % timeout_sec}

    # 线程已在超时内结束：worker.finally 已写终态并释放锁
    if "error" in box:
        return {"status": "error", "trade_date": trade_date, "task_id": task_id, "duration": dur,
                "error": box["error"]}
    res = box.get("res", {})
    res["status"] = res.get("status", (res.get("collection") or {}).get("status", "complete"))
    res["duration"] = dur
    res["task_id"] = task_id
    return res


def get_run_status(task_id):
    """查询任务真实运行状态：running / completed / failed / orphaned，附 thread_active/timed_out。"""
    return run_task_store.get_status(task_id, stale_after=_stale_after())


class Scheduler:
    def __init__(self, symbols_provider, tick_sec=60, days=None, max_retries=2):
        self._symbols_provider = symbols_provider
        self._tick = max(5, int(tick_sec))
        self._days = days
        self._max_retries = int(max_retries)
        self._stop = threading.Event()
        self._thread = None
        self.started_at = None
        self.last_tick = None
        self.last_run = None
        self.last_error = None

    def _symbols(self):
        try:
            return list(self._symbols_provider() or [])
        except Exception as e:  # noqa
            self.last_error = "symbols_provider:%s" % e
            _log.exception("symbols_provider failed")
            return []

    def _loop(self):
        while not self._stop.is_set():
            try:
                now = _now_tz()
                self.last_tick = now.isoformat()
                info = should_run(now)
                if info["should_run"]:
                    syms = self._symbols()
                    if syms:
                        res = run_once(syms, trade_date=info["trade_date"], days=self._days)
                        self.last_run = res
                        col = (res.get("collection") or {})
                        for _ in range(self._max_retries):
                            if col.get("failed_count", 0) or col.get("partial_count", 0):
                                res["retry"] = collector_service.retry_failed(trade_date=info["trade_date"])
                                break
            except Exception as e:  # noqa  记录日志，绝不静默吞
                self.last_error = "%s: %s" % (type(e).__name__, str(e)[:300])
                _log.exception("scheduler loop error")
            self._stop.wait(self._tick)

    def start(self):
        if self._thread and self._thread.is_alive():
            return False
        try:
            rec = run_task_store.recover_orphans(stale_after=_stale_after(), now_iso=timeutil.now_iso())
            if rec.get("count"):
                _log.warning("recovered %d orphaned task(s) before start: %s", rec["count"], rec.get("recovered"))
        except Exception:  # noqa
            _log.exception("recover_orphans failed")
        self._stop.clear()
        self.started_at = _now_tz().isoformat()
        self._thread = threading.Thread(target=self._loop, name="collector-scheduler", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        """停止调度循环。**诚实汇报**后台运行任务是否真的终止（不误报已终止）。"""
        self._stop.set()
        loop_stopped = True
        if self._thread:
            self._thread.join(timeout=10)
            loop_stopped = not self._thread.is_alive()
        try:
            actives = run_task_store.active_tasks(host_id=run_task_store.host(), stale_after=_stale_after())
            active_ids = [a["task_id"] for a in actives]
        except Exception:  # noqa
            active_ids = []
        return {"loop_stopped": bool(loop_stopped), "active_run_tasks": active_ids,
                "all_stopped": bool(loop_stopped) and len(active_ids) == 0}

    def health(self):
        last_col = (self.last_run or {}).get("collection", {})
        _prod = (self.last_run or {}).get("production") or {}
        try:
            actives = run_task_store.active_tasks(host_id=run_task_store.host(), stale_after=_stale_after())
            active_ids = [a["task_id"] for a in actives]
            lock_held = run_task_store.lock_held()
        except Exception:  # noqa
            active_ids, lock_held = [], False
        return {"enabled": True, "running": bool(self._thread and self._thread.is_alive()),
                "timezone": TZ, "started_at": self.started_at, "last_tick": self.last_tick,
                "last_run_status": last_col.get("status"), "last_run_trade_date": last_col.get("trade_date"),
                "last_production_status": _prod.get("status"),
                "last_production_phases": _prod.get("phases"),
                "last_run_phases": (_phase_summary(self.last_run) if self.last_run else None),
                "last_error": self.last_error, "lock_held": lock_held, "active_tasks": active_ids,
                "now": _now_tz().isoformat()}


_SCHEDULER = None


def _symbols_from_env():
    return [x.strip() for x in os.getenv("COLLECTOR_SYMBOLS", "").split(",") if x.strip()]


def _enabled():
    return os.getenv("COLLECTOR_SCHEDULER_ENABLED", "0").lower() in ("1", "true", "yes", "on")


def start_from_env():
    global _SCHEDULER
    if not _enabled():
        return None
    if _SCHEDULER and _SCHEDULER._thread and _SCHEDULER._thread.is_alive():
        return _SCHEDULER
    try:
        rec = run_task_store.recover_orphans(stale_after=_stale_after(), now_iso=timeutil.now_iso())
        if rec.get("count"):
            _log.warning("recovered %d orphaned task(s): %s", rec["count"], rec.get("recovered"))
    except Exception:  # noqa
        _log.exception("recover_orphans failed")
    _SCHEDULER = Scheduler(_symbols_from_env,
                           tick_sec=int(os.getenv("COLLECTOR_TICK_SEC", "60")),
                           max_retries=int(os.getenv("COLLECTOR_MAX_RETRIES", "2")))
    _SCHEDULER.start()
    _log.info("collector scheduler started")
    return _SCHEDULER


def stop_scheduler():
    global _SCHEDULER
    if _SCHEDULER:
        result = _SCHEDULER.stop()
        _log.info("collector scheduler stopped: %s", result)
        # 增量12.2 P1-01：仍有后台任务运行时，不丢弃调度器引用、不谎报已停止
        if not result.get("all_stopped"):
            _log.warning("collector scheduler stop incomplete; active tasks=%s",
                         result.get("active_run_tasks"))
            return result
        _SCHEDULER = None
        return result
    return {"loop_stopped": True, "active_run_tasks": [], "all_stopped": True}


def get_scheduler():
    return _SCHEDULER


def health():
    if _SCHEDULER:
        return _SCHEDULER.health()
    return {"enabled": _enabled(), "running": False, "timezone": TZ,
            "lock_held": run_task_store.lock_held(), "now": _now_tz().isoformat()}
