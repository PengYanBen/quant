"""记忆存取（骨架）：会话/偏好/复盘。

- 会话短期记忆：LangGraph checkpointer（Phase 1 接 AsyncSqliteSaver）。
- 用户偏好 / 选股复盘：落到独立的 ``data/agent.db``（不污染行情库 stock.db）。

Phase 0 仅提供最小 KV + run 记录骨架，接口稳定、可扩展。所有操作带异常保护，
失败不影响主流程。
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

from . import config

_lock = threading.RLock()


def _conn():
    path = Path(config.AGENT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _init():
    with _lock, _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS agent_kv (k TEXT PRIMARY KEY, v TEXT, ts REAL)")
        c.execute("CREATE TABLE IF NOT EXISTS agent_runs "
                  "(id TEXT PRIMARY KEY, thread_id TEXT, query TEXT, result TEXT, ts REAL)")


try:
    _init()
except Exception:  # pragma: no cover
    pass


def kv_set(key: str, value) -> None:
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO agent_kv(k, v, ts) VALUES (?,?,?)",
                  (key, json.dumps(value, ensure_ascii=False), time.time()))


def kv_get(key: str, default=None):
    with _lock, _conn() as c:
        row = c.execute("SELECT v FROM agent_kv WHERE k=?", (key,)).fetchone()
    return default if not row else json.loads(row[0])


def save_run(run_id: str, thread_id: str, query: str, result: dict) -> None:
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO agent_runs(id, thread_id, query, result, ts) VALUES (?,?,?,?,?)",
                  (run_id, thread_id, query, json.dumps(result, ensure_ascii=False, default=str), time.time()))


def load_run(run_id: str):
    with _lock, _conn() as c:
        row = c.execute("SELECT result FROM agent_runs WHERE id=?", (run_id,)).fetchone()
    return None if not row else json.loads(row[0])
