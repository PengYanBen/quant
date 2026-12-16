"""增量11 Task A/B：前向采集状态与运行记录 Repository（SQLite 独立表，幂等建表，共库 PREDICTION_DB_PATH）。"""
from __future__ import annotations

import sqlite3
import threading
import time

from .. import config

_lock = threading.RLock()
_inited = [False]

_STATE_COLS = ["symbol", "trade_date", "status", "data_snapshot_id", "feature_snapshot_id",
               "first_observed_at", "vendor_published_at", "data_as_of", "content_hash",
               "pit_class", "maturity_status", "error", "updated_at"]


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init_collection_tables():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS collection_state(
            symbol TEXT, trade_date TEXT, status TEXT,
            data_snapshot_id TEXT, feature_snapshot_id TEXT,
            first_observed_at TEXT, vendor_published_at TEXT, data_as_of TEXT,
            content_hash TEXT, pit_class TEXT, maturity_status TEXT, error TEXT, updated_at REAL,
            PRIMARY KEY(symbol, trade_date))""")
        c.execute("""CREATE TABLE IF NOT EXISTS collection_runs(
            run_id TEXT PRIMARY KEY, trade_date TEXT, started_at REAL, finished_at REAL,
            symbol_count INTEGER, ok_count INTEGER, failed_count INTEGER, status TEXT, error TEXT)""")
    _inited[0] = True


def _ensure():
    if not _inited[0]:
        init_collection_tables()


def get_state(symbol, trade_date):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT %s FROM collection_state WHERE symbol=? AND trade_date=?"
                      % ",".join(_STATE_COLS), (str(symbol), str(trade_date))).fetchone()
    return dict(zip(_STATE_COLS, r)) if r else None


def upsert_state(symbol, trade_date, **fields):
    """幂等写状态；同一 (symbol,trade_date) 若 content_hash 变化 → 抛 ValueError（不静默覆盖旧快照）。"""
    _ensure()
    st = get_state(symbol, trade_date)
    now = time.time()
    with _lock, _conn() as c:
        if st is None:
            c.execute("INSERT INTO collection_state(%s) VALUES(%s)"
                      % (",".join(_STATE_COLS), ",".join(["?"] * len(_STATE_COLS))),
                      (str(symbol), str(trade_date), fields.get("status", "collected"),
                       fields.get("data_snapshot_id"), fields.get("feature_snapshot_id"),
                       fields.get("first_observed_at"), fields.get("vendor_published_at"),
                       fields.get("data_as_of"), fields.get("content_hash"), fields.get("pit_class"),
                       fields.get("maturity_status", "pending"), fields.get("error"), now))
        else:
            newch = fields.get("content_hash")
            if newch and st.get("content_hash") and str(newch) != str(st["content_hash"]):
                raise ValueError("collection_state_conflict: %s/%s 内容变化，拒绝覆盖旧快照" % (symbol, trade_date))
            sets, args = [], []
            for k in ("status", "data_snapshot_id", "feature_snapshot_id", "first_observed_at",
                      "vendor_published_at", "data_as_of", "content_hash", "pit_class", "maturity_status", "error"):
                if k in fields:
                    sets.append("%s=?" % k); args.append(fields[k])
            sets.append("updated_at=?"); args.append(now)
            args += [str(symbol), str(trade_date)]
            c.execute("UPDATE collection_state SET %s WHERE symbol=? AND trade_date=?" % ",".join(sets), args)
    return get_state(symbol, trade_date)


def list_states(trade_date=None, status=None, limit=100000):
    _ensure()
    where, args = [], []
    if trade_date:
        where.append("trade_date=?"); args.append(str(trade_date))
    if status:
        where.append("status=?"); args.append(str(status))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM collection_state%s ORDER BY trade_date DESC, symbol"
                         % (",".join(_STATE_COLS), wsql), args).fetchall()
    return [dict(zip(_STATE_COLS, r)) for r in rows[:int(limit)]]


def record_run(run_id, trade_date, started_at, finished_at, symbol_count, ok_count, failed_count, status, error=None):
    _ensure()
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO collection_runs(run_id,trade_date,started_at,finished_at,"
                  "symbol_count,ok_count,failed_count,status,error) VALUES(?,?,?,?,?,?,?,?,?)",
                  (str(run_id), str(trade_date), started_at, finished_at, int(symbol_count),
                   int(ok_count), int(failed_count), str(status), error))


def list_runs(limit=50):
    _ensure()
    cols = ["run_id", "trade_date", "started_at", "finished_at", "symbol_count", "ok_count", "failed_count", "status", "error"]
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM collection_runs ORDER BY started_at DESC LIMIT ?"
                         % ",".join(cols), (int(limit),)).fetchall()
    return [dict(zip(cols, r)) for r in rows]


def latest_run():
    r = list_runs(1)
    return r[0] if r else None
