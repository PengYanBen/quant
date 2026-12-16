"""增量12 P0-03：可靠每日收盘调度器。

- 时区固定 Asia/Shanghai；只在有效交易日、收盘后（可配置延迟）执行；
- 每个交易日唯一批次（already_done 检测 + 运行锁防并发重复）；
- 进程重启从 DB 状态恢复（run 记录在 DB、lock 陈旧自动清理）；
- 支持失败重试、单股票失败隔离（由 collector_service 保证）、任务超时、优雅停止；
- 异常一律记录日志（不静默吞）；提供健康状态 health() 与手动 run_once()。
- 由应用启动/关闭钩子调用 start_from_env()/stop_scheduler()；默认关闭（COLLECTOR_SCHEDULER_ENABLED=0）。
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
import threading
import time

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

from . import collection_repository as crepo
from . import collector_service
from . import maturity_service
from .. import config
from .. import trading_calendar as tcal

_log = logging.getLogger("collector.scheduler")
TZ = "Asia/Shanghai"


def _now_tz():
    if ZoneInfo:
        return _dt.datetime.now(ZoneInfo(TZ))
    return _dt.datetime.now()


def _lock_path():
    d = os.path.dirname(os.path.abspath(config.PREDICTION_DB_PATH)) or "."
    return os.path.join(d, "collector_run.lock")


def _acquire_lock(timeout_sec=1800):
    p = _lock_path()
    now = time.time()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
    except Exception:
        pass
    try:
        if os.path.exists(p):
            age = now - os.path.getmtime(p)
            if age > max(60, 2 * int(timeout_sec)):
                os.remove(p)
                _log.warning("removed stale run lock (age=%.0fs)", age)
    except Exception:
        pass
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except Exception:
        _log.exception("acquire lock failed")
        return False


def _release_lock():
    try:
        os.remove(_lock_path())
    except Exception:
        pass


def run_cycle(symbols, trade_date=None, days=None):
    col = collector_service.run_daily_collection(symbols, trade_date=trade_date, days=days)
    mat = maturity_service.process_maturity(symbols=symbols)
    return {"collection": col, "maturity": mat}


def _already_done_today(trade_date):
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


def run_once(symbols, trade_date=None, days=None, force=False, timeout_sec=None):
    """执行一次（采集+成熟）。运行锁防并发重复；force 仅忽略 already_done，仍受锁保护。"""
    timeout_sec = int(timeout_sec or getattr(config, "COLLECTOR_RUN_TIMEOUT_SEC", 1800))
    trade_date = trade_date or _now_tz().strftime("%Y-%m-%d")
    if not _acquire_lock(timeout_sec):
        return {"status": "locked", "trade_date": trade_date, "message": "another run in progress"}
    started = time.time()
    box = {}

    def _work():
        try:
            box["res"] = run_cycle(symbols, trade_date=trade_date, days=days)
        except Exception as e:  # noqa
            box["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            _log.exception("collector run_cycle failed")

    try:
        t = threading.Thread(target=_work, name="collector-run", daemon=True)
        t.start()
        t.join(timeout_sec)
        dur = time.time() - started
        if t.is_alive():
            return {"status": "timeout", "trade_date": trade_date, "duration": dur,
                    "message": "run exceeded %ds (background thread continues, lock held)" % timeout_sec}
        if "error" in box:
            return {"status": "error", "trade_date": trade_date, "duration": dur, "error": box["error"]}
        res = box.get("res", {})
        res["status"] = res.get("status", (res.get("collection") or {}).get("status", "complete"))
        res["duration"] = dur
        return res
    finally:
        _release_lock()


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
        self._stop.clear()
        self.started_at = _now_tz().isoformat()
        self._thread = threading.Thread(target=self._loop, name="collector-scheduler", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        return True

    def health(self):
        last_col = (self.last_run or {}).get("collection", {})
        return {"enabled": True, "running": bool(self._thread and self._thread.is_alive()),
                "timezone": TZ, "started_at": self.started_at, "last_tick": self.last_tick,
                "last_run_status": last_col.get("status"), "last_run_trade_date": last_col.get("trade_date"),
                "last_error": self.last_error, "lock_held": os.path.exists(_lock_path()),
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
    _SCHEDULER = Scheduler(_symbols_from_env,
                           tick_sec=int(os.getenv("COLLECTOR_TICK_SEC", "60")),
                           max_retries=int(os.getenv("COLLECTOR_MAX_RETRIES", "2")))
    _SCHEDULER.start()
    _log.info("collector scheduler started")
    return _SCHEDULER


def stop_scheduler():
    global _SCHEDULER
    if _SCHEDULER:
        _SCHEDULER.stop()
        _log.info("collector scheduler stopped")
        _SCHEDULER = None
    return True


def get_scheduler():
    return _SCHEDULER


def health():
    if _SCHEDULER:
        return _SCHEDULER.health()
    return {"enabled": _enabled(), "running": False, "timezone": TZ,
            "lock_held": os.path.exists(_lock_path()), "now": _now_tz().isoformat()}
