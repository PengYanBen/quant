"""Increment 14·15.1 · 预测生产运行记录 + 事件级幂等去重（独立表，同 PREDICTION_DB_PATH）。

- prediction_runs：每次生产任务一条运行报告。
- prediction_run_items：每个 (symbol, horizon, model) 的处理结果。
- production_event_keys：§七/§P1-04 并发安全**可恢复**原子去重 claim：
    * 主键 dedupe_key 保证并发仅一个生产者写入；
    * 记录 owner(=prediction_run_id)/status/created_at；
    * 事件创建失败（event_id 为空）可由 owner 释放后重试；
    * 过期 claim（owner 崩溃未释放）可被回收，避免永久占坑；
    * 已成功（event_id 非空）的 claim 不被误删。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time

from .. import config as pconfig

_lock = threading.RLock()
_inited = set()

DEFAULT_CLAIM_TTL_SEC = 3600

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
            c.execute("""CREATE TABLE IF NOT EXISTS production_event_keys(
                dedupe_key TEXT PRIMARY KEY, prediction_run_id TEXT, event_id TEXT, created_at REAL,
                owner TEXT, status TEXT)""")
            # 增量15.1 迁移：旧库补 owner/status 列
            try:
                existing = {r[1] for r in c.execute("PRAGMA table_info(production_event_keys)").fetchall()}
                for col, typ in (("owner", "TEXT"), ("status", "TEXT")):
                    if col not in existing:
                        c.execute("ALTER TABLE production_event_keys ADD COLUMN %s %s" % (col, typ))
            except Exception:
                pass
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
def make_dedupe_key(symbol, horizon, model_name, model_version, feature_version,
                    artifact_id, prediction_date) -> str:
    parts = [str(symbol), str(horizon), str(model_name), str(model_version or ""),
             str(feature_version or ""), str(artifact_id or ""), str(prediction_date or "")[:10]]
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("utf-8")).hexdigest()


def claim_event(dedupe_key, prediction_run_id, ttl_sec=None) -> bool:
    """原子占位（可恢复）。返回 True 表示本次调用成功获得（新占或回收过期占位）。

    行为：
    - 首次 INSERT 成功 → True（新占）。
    - 已存在且 event_id 非空（已成功创建）→ False（不重复，不删成功占位）。
    - 已存在但 event_id 为空且已过期(create_at+ttl) → 由本次回收并接管 → True。
    - 已存在但 event_id 为空且未过期 → False（其它任务处理中）。
    """
    _ensure()
    ttl = DEFAULT_CLAIM_TTL_SEC if ttl_sec is None else int(ttl_sec)
    now = time.time()
    with _lock:
        c = _conn()
        try:
            cur = c.execute(
                "INSERT OR IGNORE INTO production_event_keys"
                "(dedupe_key,prediction_run_id,event_id,created_at,owner,status) VALUES(?,?,?,?,?,?)",
                (str(dedupe_key), str(prediction_run_id), None, now, str(prediction_run_id), "claimed"))
            if cur.rowcount == 1:
                c.commit()
                return True
            row = c.execute("SELECT event_id, created_at FROM production_event_keys WHERE dedupe_key=?",
                            (str(dedupe_key),)).fetchone()
            if not row:
                c.commit()
                return False
            ev_id, created_at = row[0], row[1]
            if ev_id:
                c.commit()
                return False   # 已成功创建 → 不重复、不删
            expired = (created_at is None) or ((now - float(created_at)) > ttl)
            if expired:
                cur2 = c.execute(
                    "UPDATE production_event_keys SET prediction_run_id=?, owner=?, created_at=?, status='claimed' "
                    "WHERE dedupe_key=? AND IFNULL(event_id,'')=''",
                    (str(prediction_run_id), str(prediction_run_id), now, str(dedupe_key)))
                c.commit()
                return cur2.rowcount == 1
            c.commit()
            return False   # 未过期的进行中占位
        finally:
            c.close()


def release_claim(dedupe_key, prediction_run_id) -> bool:
    """释放由本 owner 持有、且尚未成功（event_id 为空）的 claim。校验 owner，绝不释放他任务/已成功占位。"""
    _ensure()
    with _lock:
        c = _conn()
        try:
            cur = c.execute(
                "DELETE FROM production_event_keys WHERE dedupe_key=? AND IFNULL(event_id,'')='' "
                "AND IFNULL(owner,'')=?", (str(dedupe_key), str(prediction_run_id)))
            c.commit()
            return cur.rowcount == 1
        finally:
            c.close()


def set_event_id(dedupe_key, event_id) -> None:
    _ensure()
    with _lock:
        c = _conn()
        try:
            c.execute("UPDATE production_event_keys SET event_id=?, status='created' WHERE dedupe_key=?",
                      (event_id, str(dedupe_key)))
            c.commit()
        finally:
            c.close()


def get_claim(dedupe_key):
    _ensure()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT dedupe_key,prediction_run_id,event_id,created_at,owner,status "
                          "FROM production_event_keys WHERE dedupe_key=?", (str(dedupe_key),)).fetchone()
        finally:
            c.close()
    return dict(zip(["dedupe_key", "prediction_run_id", "event_id", "created_at", "owner", "status"], r)) if r else None


def prediction_event_exists(symbol, horizon, model_name, model_version, feature_version,
                            artifact_id, prediction_date) -> str | None:
    """按生产唯一键预查已有事件；存在则返回 event_id，否则 None（仅用于兼容历史事件，不负责并发）。"""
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
        return None
