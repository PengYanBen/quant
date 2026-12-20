"""Increment 14 · 预测生产运行记录 + 事件级幂等去重（独立表，同 PREDICTION_DB_PATH）。

- prediction_runs：每次生产任务一条运行报告（counts / status / 时间 / fixture 标记）。
- prediction_run_items：每个 (symbol, horizon, model) 的处理结果（produced / skipped / blocked / failed + event_id + reason）。
- prediction_event_exists：按生产唯一键查重，避免重复创建相同预测事件（create_prediction_event 本身无唯一约束）。
"""
from __future__ import annotations

import sqlite3
import threading
import time

from .. import config as pconfig

_lock = threading.RLock()
_inited = set()

_RUN_COLS = ["prediction_run_id", "trade_date", "requested_horizons", "requested_models",
             "symbols_count", "produced_count", "skipped_count", "blocked_count", "failed_count",
             "status", "started_at", "finished_at", "duration", "error", "is_fixture", "created_at"]

_ITEM_COLS = ["prediction_run_id", "symbol", "horizon", "model_name", "status", "event_id",
              "artifact_id", "model_version", "feature_version", "reason", "created_at"]


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def reset_for_tests():
    _inited.clear()


def init_tables():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            c.execute("""CREATE TABLE IF NOT EXISTS prediction_runs(
                prediction_run_id TEXT PRIMARY KEY, trade_date TEXT, requested_horizons TEXT,
                requested_models TEXT, symbols_count INTEGER, produced_count INTEGER,
                skipped_count INTEGER, blocked_count INTEGER, failed_count INTEGER,
                status TEXT, started_at TEXT, finished_at TEXT, duration REAL, error TEXT,
                is_fixture INTEGER DEFAULT 0, created_at REAL)""")
            c.execute("""CREATE TABLE IF NOT EXISTS prediction_run_items(
                prediction_run_id TEXT, symbol TEXT, horizon TEXT, model_name TEXT, status TEXT,
                event_id TEXT, artifact_id TEXT, model_version TEXT, feature_version TEXT,
                reason TEXT, created_at REAL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_runitems_run ON prediction_run_items(prediction_run_id)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_tables()


def save_run(rec: dict) -> dict:
    _ensure()
    d = {k: rec.get(k) for k in _RUN_COLS}
    if d.get("created_at") is None:
        d["created_at"] = time.time()
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR REPLACE INTO prediction_runs(%s) VALUES(%s)"
                      % (",".join(_RUN_COLS), ",".join(["?"] * len(_RUN_COLS))),
                      tuple(d[k] for k in _RUN_COLS))
            c.commit()
        finally:
            c.close()
    return d


def add_item(rec: dict) -> None:
    _ensure()
    d = {k: rec.get(k) for k in _ITEM_COLS}
    if d.get("created_at") is None:
        d["created_at"] = time.time()
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT INTO prediction_run_items(%s) VALUES(%s)"
                      % (",".join(_ITEM_COLS), ",".join(["?"] * len(_ITEM_COLS))),
                      tuple(d[k] for k in _ITEM_COLS))
            c.commit()
        finally:
            c.close()


def get_run(prediction_run_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT %s FROM prediction_runs WHERE prediction_run_id=?"
                          % ",".join(_RUN_COLS), (str(prediction_run_id),)).fetchone()
        finally:
            c.close()
    return dict(zip(_RUN_COLS, r)) if r else None


def list_runs(limit: int = 50):
    _ensure()
    with _lock:
        c = _conn()
        try:
            rows = c.execute("SELECT %s FROM prediction_runs ORDER BY created_at DESC LIMIT ?"
                             % ",".join(_RUN_COLS), (int(limit),)).fetchall()
        finally:
            c.close()
    return [dict(zip(_RUN_COLS, r)) for r in rows]


def run_items(prediction_run_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            rows = c.execute("SELECT %s FROM prediction_run_items WHERE prediction_run_id=? ORDER BY created_at"
                             % ",".join(_ITEM_COLS), (str(prediction_run_id),)).fetchall()
        finally:
            c.close()
    return [dict(zip(_ITEM_COLS, r)) for r in rows]


def latest_run():
    runs = list_runs(1)
    return runs[0] if runs else None


# ---------------- 事件级幂等去重（生产唯一键）----------------
def prediction_event_exists(symbol, horizon, model_name, model_version, feature_version,
                            artifact_id, prediction_date) -> str | None:
    """按生产唯一键查重：同 (symbol, horizon, model, model_version, feature_version,
    artifact_id, 预测日期=data_as_of 日期) 已存在则返回其 event_id，否则 None。

    预测日期取事件 data_as_of 的日期部分（即预测基准交易日），与调用方 prediction_date 比较。
    """
    try:
        with _lock:
            c = _conn()
            try:
                row = c.execute(
                    "SELECT prediction_event_id FROM prediction_events "
                    "WHERE symbol=? AND horizon=? AND model_name=? AND IFNULL(model_version,'')=? "
                    "AND IFNULL(feature_version,'')=? AND IFNULL(model_artifact_id,'')=? "
                    "AND substr(IFNULL(data_as_of,''),1,10)=? LIMIT 1",
                    (str(symbol), str(horizon), str(model_name), str(model_version or ""),
                     str(feature_version or ""), str(artifact_id or ""),
                     str(prediction_date or "")[:10])).fetchone()
            finally:
                c.close()
        return row[0] if row else None
    except sqlite3.OperationalError:
        # prediction_events 表尚未创建 → 视为不存在
        return None
