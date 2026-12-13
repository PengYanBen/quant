"""记忆存取（骨架）：会话/偏好/复盘。

- 会话短期记忆：LangGraph checkpointer（sync SqliteSaver，见 graph._make_checkpointer）。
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


# --------------------------- 用户偏好 / 指标（Phase 3）---------------------------
PREF_KEY = "agent:preferences"


def set_preferences(prefs: dict) -> None:
    """保存用户偏好（风险等级 / 偏好行业 / 回避行业 / 持仓周期）。"""
    kv_set(PREF_KEY, prefs or {})


def get_preferences() -> dict:
    """读取用户偏好（默认空 dict）。parse_intent 可据此注入默认意图。"""
    try:
        return kv_get(PREF_KEY, {}) or {}
    except Exception:
        return {}


def record_run_metrics(run_id: str, mode: str, elapsed_sec: float, extra: dict | None = None) -> None:
    """记录一次 run 的成本/延迟指标（供评估与复盘）。"""
    try:
        kv_set("agent:metrics:%s" % run_id,
               {"mode": mode, "elapsed_sec": elapsed_sec, **(extra or {})})
    except Exception:
        pass
