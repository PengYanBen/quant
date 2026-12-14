"""SQLite-backed cache for pandas DataFrames + key/value meta.

Everything the web layer shows is read from here, so a throttled upstream never
breaks the UI. Tables are created on demand via pandas.to_sql.

P1-02：save_df 支持附带 DataFrame 来源/复权/新鲜度等元数据(meta)，供预测适配器读取，
       避免"回退到未复权源却仍被标记为东财前复权"。
"""
import json
import sqlite3
import threading
import time
import pandas as pd
from .config import DB_PATH

_lock = threading.RLock()


def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


with _lock:
    with _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS _cache_meta (name TEXT PRIMARY KEY, ts REAL, rows INTEGER)")
        c.execute("CREATE TABLE IF NOT EXISTS _kv (k TEXT PRIMARY KEY, v TEXT)")


def _sanitize(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)


def save_df(name: str, df: pd.DataFrame, meta: dict = None):
    """Store a DataFrame (replaces existing table) and stamp its fetch time.

    meta：可选的来源/复权/新鲜度等元数据（JSON 存储，供 data_adapter 读取）。
    """
    name = _sanitize(name)
    with _lock:
        with _conn() as c:
            df.to_sql(name, c, if_exists="replace", index=False)
            c.execute("INSERT OR REPLACE INTO _cache_meta(name, ts, rows) VALUES (?,?,?)",
                      (name, time.time(), int(len(df))))
            if meta is not None:
                c.execute("INSERT OR REPLACE INTO _kv(k, v) VALUES (?,?)",
                          ("dfmeta:" + name, json.dumps(meta, ensure_ascii=False, default=str)))


def load_df(name: str):
    """Return cached DataFrame or None."""
    name = _sanitize(name)
    with _lock:
        with _conn() as c:
            try:
                df = pd.read_sql(f'SELECT * FROM "{name}"', c)
                return df
            except Exception:
                return None


def get_meta(name: str) -> dict:
    """Return stored DataFrame metadata dict (or {})."""
    name = _sanitize(name)
    with _lock:
        with _conn() as c:
            row = c.execute("SELECT v FROM _kv WHERE k=?", ("dfmeta:" + name,)).fetchone()
    if not row:
        return {}
    try:
        return json.loads(row[0])
    except Exception:
        return {}


def age(name: str):
    """Seconds since last save, or None if never saved."""
    name = _sanitize(name)
    with _lock:
        with _conn() as c:
            row = c.execute("SELECT ts FROM _cache_meta WHERE name=?", (name,)).fetchone()
    return None if not row else time.time() - row[0]


def is_fresh(name: str, ttl: float) -> bool:
    a = age(name)
    return a is not None and a < ttl


def get_df(name: str, ttl: float):
    """Return (df_or_None, fresh:bool)."""
    return load_df(name), is_fresh(name, ttl)


def kv_set(k: str, v: str):
    with _lock:
        with _conn() as c:
            c.execute("INSERT OR REPLACE INTO _kv(k, v) VALUES (?,?)", (k, v))


def kv_get(k: str, default=None):
    with _lock:
        with _conn() as c:
            row = c.execute("SELECT v FROM _kv WHERE k=?", (k,)).fetchone()
    return default if not row else row[0]


def list_tables():
    with _lock:
        with _conn() as c:
            rows = c.execute("SELECT name, rows, ts FROM _cache_meta ORDER BY name").fetchall()
    return [{"name": r[0], "rows": r[1], "age_sec": round(time.time() - r[2])} for r in rows]
