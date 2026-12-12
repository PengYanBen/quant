"""Error-log tracking module for InStock.

What it captures
----------------
* **HTTP request failures** — any request that ends with status >= 400
  (via ``TraceMiddleware``, a pure-ASGI middleware).
* **Backend execution errors** —
    - unhandled exceptions raised while handling a request (logged with full
      traceback, and a JSON 500 is returned to the client),
    - uncaught exceptions in the main thread / background threads
      (``sys.excepthook`` / ``threading.excepthook``).

Where it writes
---------------
Everything goes to files under ``app/logs/`` (configurable via ``LOG_DIR``).
The active file is ``app.log`` and is rotated hourly
(``TimedRotatingFileHandler``).

Housekeeping
------------
A daemon thread periodically deletes log files whose age exceeds
``MAX_LOG_TIME`` seconds (default 3600 = 1 hour, set in ``.env``). The active
``app.log`` is never deleted while the process is running.

Other modules can log backend errors themselves with::

    from .logging_setup import get_logger, log_error
    log_error("kline fetch failed", exc=e)
"""
from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from logging.handlers import TimedRotatingFileHandler
from typing import Optional

from starlette.responses import JSONResponse

from .config import LOG_DIR, LOG_LEVEL, MAX_LOG_TIME

_LOGGER_NAME = "instock.error"
_ACTIVE_LOG_FILE = LOG_DIR / "app.log"

_setup_lock = threading.Lock()
_configured = False
_cleanup_thread: Optional[threading.Thread] = None
_cleanup_interval: int = MAX_LOG_TIME  # seconds between cleanup runs


# --------------------------------------------------------------------------- #
# logger setup
# --------------------------------------------------------------------------- #
def setup_logging() -> logging.Logger:
    """(Idempotently) configure the file logger and install global hooks."""
    global _configured
    with _setup_lock:
        logger = logging.getLogger(_LOGGER_NAME)
        if _configured and logger.handlers:
            return logger

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
        logger.propagate = False
        for h in list(logger.handlers):
            logger.removeHandler(h)

        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # hourly rotation; old files are purged by the cleanup thread
        fh = TimedRotatingFileHandler(
            _ACTIVE_LOG_FILE, when="H", interval=1, backupCount=0,
            encoding="utf-8", delay=False,
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        # also mirror to stdout so errors are visible in the uvicorn console
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        _configured = True
        _install_global_hooks(logger)
        logger.info("error logger initialised -> %s (MAX_LOG_TIME=%ss)",
                    _ACTIVE_LOG_FILE, MAX_LOG_TIME)
        return logger


def get_logger() -> logging.Logger:
    if not _configured:
        return setup_logging()
    return logging.getLogger(_LOGGER_NAME)


def log_error(message: str, exc: Optional[BaseException] = None) -> None:
    """Convenience helper for other modules to record a backend error."""
    log = get_logger()
    if exc is not None:
        log.error("%s\n%s", message,
                  "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    else:
        log.error("%s", message)


# --------------------------------------------------------------------------- #
# global hooks: catch uncaught exceptions anywhere
# --------------------------------------------------------------------------- #
def _install_global_hooks(logger: logging.Logger) -> None:
    def _sys_excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.error("UNCAUGHT EXCEPTION (main thread):\n%s",
                     "".join(traceback.format_exception(exc_type, exc, tb)).rstrip())

    sys.excepthook = _sys_excepthook

    def _thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        tname = args.thread.name if args.thread else "?"
        logger.error("UNCAUGHT EXCEPTION (thread %s):\n%s", tname,
                     "".join(traceback.format_exception(
                         args.exc_type, args.exc_value, args.exc_traceback)).rstrip())

    try:
        threading.excepthook = _thread_excepthook
    except Exception:  # pragma: no cover
        pass


# --------------------------------------------------------------------------- #
# log-failure helpers (scope-based, so no request body is consumed)
# --------------------------------------------------------------------------- #
def _client_of(scope) -> str:
    client = scope.get("client")
    return client[0] if client else "-"


def _query_of(scope) -> str:
    qs = scope.get("query_string") or b""
    try:
        return qs.decode("latin-1")
    except Exception:  # pragma: no cover
        return ""


def _log_request_failure(scope, status_code: int, duration_ms: float) -> None:
    query = _query_of(scope)
    get_logger().warning(
        "REQUEST FAILED %s %s%s -> %d (%.1fms) client=%s",
        scope.get("method"), scope.get("path"),
        ("?" + query) if query else "",
        status_code, duration_ms, _client_of(scope),
    )


def _log_exception(scope, exc: BaseException) -> None:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
    get_logger().error(
        "UNHANDLED EXCEPTION during request: %s %s%s client=%s\n%s",
        scope.get("method"), scope.get("path"),
        ("?" + _query_of(scope)) if _query_of(scope) else "",
        _client_of(scope), tb,
    )


# --------------------------------------------------------------------------- #
# pure-ASGI middleware: log request failures + unhandled exceptions
# --------------------------------------------------------------------------- #
class TraceMiddleware:
    """Pure ASGI middleware (no response buffering, StaticFiles stays fast)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        start = time.time()
        status_holder = {"status": None}

        async def send_wrapper(message):
            if message.get("type") == "http.response.start":
                status_holder["status"] = message.get("status")
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            # response not started yet -> return a clean JSON 500
            if status_holder["status"] is None:
                _log_exception(scope, exc)
                resp = JSONResponse(
                    status_code=500,
                    content={"detail": "Internal Server Error", "logged": True},
                )
                await resp(scope, receive, send)
                return
            # response already streaming -> let outer ServerErrorMiddleware deal
            raise

        status = status_holder["status"]
        if status is not None and status >= 400:
            _log_request_failure(scope, status, (time.time() - start) * 1000)


# --------------------------------------------------------------------------- #
# periodic cleanup of old log files
# --------------------------------------------------------------------------- #
def cleanup_old_logs(max_age_seconds: Optional[float] = None) -> list[str]:
    """Delete log files under LOG_DIR older than ``max_age_seconds``.

    Defaults to ``MAX_LOG_TIME``. The active ``app.log`` is never removed.
    Returns the list of deleted file names.
    """
    max_age = MAX_LOG_TIME if max_age_seconds is None else max_age_seconds
    removed: list[str] = []
    if not LOG_DIR.exists():
        return removed
    now = time.time()
    active = _ACTIVE_LOG_FILE.name
    for p in sorted(LOG_DIR.iterdir()):
        if not p.is_file() or p.name == active or p.name == ".gitkeep":
            continue
        if not (p.name.endswith(".log") or ".log." in p.name):
            continue
        try:
            if now - p.stat().st_mtime > max_age:
                p.unlink()
                removed.append(p.name)
        except FileNotFoundError:
            continue
        except OSError:
            continue
    return removed


def start_cleanup_task(interval: Optional[int] = None) -> threading.Thread:
    """Start (once) the background thread that periodically purges old logs."""
    global _cleanup_thread, _cleanup_interval
    if interval:
        _cleanup_interval = int(interval)
    if _cleanup_thread is not None and _cleanup_thread.is_alive():
        return _cleanup_thread

    def _run():
        log = get_logger()
        log.info("log cleanup task started (interval=%ss, max_age=%ss, dir=%s)",
                 _cleanup_interval, MAX_LOG_TIME, LOG_DIR)
        try:
            first = cleanup_old_logs()
            if first:
                log.info("startup cleanup removed: %s", ", ".join(first))
        except Exception as e:  # pragma: no cover
            log.error("startup cleanup failed: %s", e)
        while True:
            time.sleep(max(5, _cleanup_interval))
            try:
                gone = cleanup_old_logs()
                if gone:
                    log.info("periodic cleanup removed %d file(s): %s",
                             len(gone), ", ".join(gone))
            except Exception as e:  # pragma: no cover
                log.error("periodic cleanup failed: %s", e)

    t = threading.Thread(target=_run, name="log-cleanup", daemon=True)
    t.start()
    _cleanup_thread = t
    return t
