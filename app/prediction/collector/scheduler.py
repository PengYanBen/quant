"""增量11 Task A：采集调度器（run_once 幂等；start/stop 线程；重启从 DB 状态恢复，不重复生成快照）。"""
from __future__ import annotations

import threading

from . import collector_service
from . import maturity_service


def run_cycle(symbols, trade_date=None, days=None):
    """一次完整周期：先采集、再成熟处理。幂等（重复调用不重复生成、不破坏旧快照）。"""
    col = collector_service.run_daily_collection(symbols, trade_date=trade_date, days=days)
    mat = maturity_service.process_maturity(symbols=symbols)
    return {"collection": col, "maturity": mat}


class Scheduler:
    """轻量线程调度器。run_once 幂等；start/stop 可控；状态落在 DB，重启可恢复。"""

    def __init__(self, symbols_provider, interval_sec=3600, days=None):
        self._symbols_provider = symbols_provider
        self._interval = max(1, int(interval_sec))
        self._days = days
        self._stop = threading.Event()
        self._thread = None
        self.last = None

    def run_once(self, trade_date=None):
        self.last = run_cycle(self._symbols_provider(), trade_date=trade_date, days=self._days)
        return self.last

    def start(self):
        if self._thread and self._thread.is_alive():
            return False
        self._stop.clear()

        def _loop():
            while not self._stop.is_set():
                try:
                    self.run_once()
                except Exception:
                    pass
                self._stop.wait(self._interval)

        self._thread = threading.Thread(target=_loop, name="collector-scheduler", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return True
