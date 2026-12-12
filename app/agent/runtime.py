"""运行时加固（Phase 4 · 产品化与稳定性）。

纯进程内、轻量、可选，不依赖外部服务。默认参数来自环境变量，可用 .env 覆盖：
  - 并发：``AGENT_MAX_CONCURRENCY``（默认 2）；``run_slot`` 上下文管理器，满载可等待或快速拒绝(Busy)。
  - 速率限制：滑动窗口 ``AGENT_RATE_MAX`` / ``AGENT_RATE_WINDOW``（默认 30 次 / 60s，单进程内存）。
  - 预算：``config.MAX_CANDIDATES`` / ``config.MAX_TOOL_CALLS``（由 graph/tools 使用，此处汇总展示）。
  - 审计：JSONL 追加到 ``AGENT_AUDIT_LOG``（默认 app/logs/agent_audit.jsonl）+ 主日志（run/写操作/错误/降级）。
  - 健康：``report()`` 汇总并发使用、预算、限额、审计路径。
"""
import json
import os
import threading
import time
from pathlib import Path

from . import config

# ----------------------------- 并发 -----------------------------
try:
    MAX_CONCURRENCY = max(1, int(os.getenv("AGENT_MAX_CONCURRENCY", "2")))
except (TypeError, ValueError):
    MAX_CONCURRENCY = 2
_sem = threading.BoundedSemaphore(MAX_CONCURRENCY)
_lock = threading.Lock()
_inflight = [0]


class Busy(Exception):
    """并发槽已满。"""


class run_slot:
    """获取一个并发槽；``block=False`` 且满载时抛 ``Busy``。"""

    def __init__(self, block=True, timeout=None):
        self.block = block
        self.timeout = timeout
        self.acquired = False

    def __enter__(self):
        if self.block:
            self.acquired = _sem.acquire(timeout=self.timeout) if self.timeout else _sem.acquire()
        else:
            self.acquired = _sem.acquire(blocking=False)
        if not self.acquired:
            raise Busy("agent 并发已达上限 %d，请稍后重试" % MAX_CONCURRENCY)
        with _lock:
            _inflight[0] += 1
        return self

    def __exit__(self, *exc):
        with _lock:
            _inflight[0] = max(0, _inflight[0] - 1)
        _sem.release()


# ----------------------------- 速率限制（滑动窗口，单进程） -----------------------------
try:
    RATE_MAX = max(1, int(os.getenv("AGENT_RATE_MAX", "30")))
    RATE_WINDOW = max(1, int(os.getenv("AGENT_RATE_WINDOW", "60")))
except (TypeError, ValueError):
    RATE_MAX, RATE_WINDOW = 30, 60
_rate = {}


def allow_rate(key: str = "global") -> bool:
    """滑动窗口限流：窗口内超过 RATE_MAX 返回 False。"""
    now = time.time()
    with _lock:
        q = _rate.setdefault(key, [])
        while q and now - q[0] > RATE_WINDOW:
            q.pop(0)
        if len(q) >= RATE_MAX:
            return False
        q.append(now)
        return True


# ----------------------------- 审计日志 -----------------------------
AUDIT_LOG = Path(os.getenv("AGENT_AUDIT_LOG", str(Path(config.AGENT_DB_PATH).parent.parent / "app" / "logs" / "agent_audit.jsonl")))


def audit(event: str, **fields) -> None:
    """写审计记录（JSONL + 主日志）。任何异常都不影响主流程。"""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event}
    rec.update(fields or {})
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass
    try:
        from .. import logging_setup
        logging_setup.get_logger().info("AUDIT %s %s", event,
                                        json.dumps(fields or {}, ensure_ascii=False, default=str))
    except Exception:
        pass


# ----------------------------- 健康 -----------------------------
def report() -> dict:
    with _lock:
        infl = _inflight[0]
    return {
        "max_concurrency": MAX_CONCURRENCY,
        "inflight": infl,
        "rate_max": RATE_MAX,
        "rate_window_sec": RATE_WINDOW,
        "max_candidates": config.MAX_CANDIDATES,
        "max_tool_calls": config.MAX_TOOL_CALLS,
        "feature_select": getattr(config, "FEATURE_SELECT", True),
        "feature_research": getattr(config, "FEATURE_RESEARCH", True),
        "audit_log": str(AUDIT_LOG),
    }
