"""增量12：前向采集状态 / 运行记录 / 逐周期成熟度 Repository（SQLite 独立表，幂等建表 + 增量迁移）。

关键变更（对齐 Incremental 12）：
- 独立保存多个时间概念：data_as_of / first_observed_at / vendor_published_at / fetched_at /
  feature_computed_at / prediction_cutoff（不混用）。
- 采集状态机：pending / data_collected / feature_created / complete / partial / failed / retry_pending。
- 逐周期成熟度：label_maturity(symbol, anchor_date, horizon, status) —— 各周期独立，互不覆盖。
- 失败可观测：feature_error / feature_error_at / retry_count / last_error / last_success_at。
- 运行记录：duration / skipped_count / retry_count。
"""
from __future__ import annotations

import sqlite3
import threading
import time

from .. import config

_lock = threading.RLock()
_inited = [False]

_STATE_COLS = ["symbol", "trade_date", "status", "data_snapshot_id", "feature_snapshot_id",
               "first_observed_at", "vendor_published_at", "data_as_of", "fetched_at",
               "feature_computed_at", "prediction_cutoff", "content_hash", "pit_class", "pit_rule_version",
               "prediction_at", "local_capture_evidence_id",
               "maturity_status", "feature_error", "feature_error_at", "retry_count",
               "last_error", "last_success_at", "updated_at"]

_RUN_COLS = ["run_id", "trade_date", "started_at", "finished_at", "duration", "symbol_count",
             "ok_count", "failed_count", "skipped_count", "status", "retry_count", "error"]

_MAT_COLS = ["symbol", "anchor_date", "horizon", "status", "updated_at"]


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _existing_cols(c, table):
    try:
        return {r[1] for r in c.execute("PRAGMA table_info(%s)" % table).fetchall()}
    except Exception:
        return set()


def _ensure_columns(c, table, coldefs):
    have = _existing_cols(c, table)
    for name, decl in coldefs:
        if name not in have:
            c.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, name, decl))


def init_collection_tables():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS collection_state(
            symbol TEXT, trade_date TEXT, status TEXT,
            data_snapshot_id TEXT, feature_snapshot_id TEXT,
            first_observed_at TEXT, vendor_published_at TEXT, data_as_of TEXT,
            fetched_at TEXT, feature_computed_at TEXT, prediction_cutoff TEXT,
            content_hash TEXT, pit_class TEXT, maturity_status TEXT,
            feature_error TEXT, feature_error_at TEXT, retry_count INTEGER,
            last_error TEXT, last_success_at TEXT, updated_at REAL,
            PRIMARY KEY(symbol, trade_date))""")
        # 增量迁移：旧库补列
        _ensure_columns(c, "collection_state", [
            ("fetched_at", "TEXT"), ("feature_computed_at", "TEXT"), ("prediction_cutoff", "TEXT"),
            ("pit_rule_version", "TEXT"),
            ("prediction_at", "TEXT"), ("local_capture_evidence_id", "TEXT"),
            ("feature_error", "TEXT"), ("feature_error_at", "TEXT"), ("retry_count", "INTEGER"),
            ("last_error", "TEXT"), ("last_success_at", "TEXT"),
        ])
        c.execute("""CREATE TABLE IF NOT EXISTS collection_runs(
            run_id TEXT PRIMARY KEY, trade_date TEXT, started_at REAL, finished_at REAL,
            duration REAL, symbol_count INTEGER, ok_count INTEGER, failed_count INTEGER,
            skipped_count INTEGER, status TEXT, retry_count INTEGER, error TEXT)""")
        _ensure_columns(c, "collection_runs", [
            ("duration", "REAL"), ("skipped_count", "INTEGER"), ("retry_count", "INTEGER"),
        ])
        c.execute("""CREATE TABLE IF NOT EXISTS label_maturity(
            symbol TEXT, anchor_date TEXT, horizon TEXT, status TEXT, reason TEXT, updated_at REAL,
            PRIMARY KEY(symbol, anchor_date, horizon))""")
        _ensure_columns(c, "label_maturity", [("reason", "TEXT")])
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


_UPDATABLE = ("status", "data_snapshot_id", "feature_snapshot_id", "first_observed_at",
              "vendor_published_at", "data_as_of", "fetched_at", "feature_computed_at",
              "prediction_cutoff", "content_hash", "pit_class", "pit_rule_version",
              "prediction_at", "local_capture_evidence_id", "maturity_status",
              "feature_error", "feature_error_at", "retry_count", "last_error", "last_success_at")


def upsert_state(symbol, trade_date, **fields):
    """幂等写状态；同一 (symbol,trade_date) 内容变化 → 抛冲突（不静默覆盖旧快照）。"""
    _ensure()
    st = get_state(symbol, trade_date)
    now = time.time()
    with _lock, _conn() as c:
        if st is None:
            vals = {k: fields.get(k) for k in _STATE_COLS}
            vals["symbol"] = str(symbol); vals["trade_date"] = str(trade_date)
            vals["status"] = fields.get("status", "pending")
            vals["maturity_status"] = fields.get("maturity_status", "pending")
            vals["retry_count"] = int(fields.get("retry_count") or 0)
            vals["updated_at"] = now
            c.execute("INSERT INTO collection_state(%s) VALUES(%s)"
                      % (",".join(_STATE_COLS), ",".join(["?"] * len(_STATE_COLS))),
                      tuple(vals[k] for k in _STATE_COLS))
        else:
            newch = fields.get("content_hash")
            if newch and st.get("content_hash") and str(newch) != str(st["content_hash"]):
                raise ValueError("collection_state_conflict: %s/%s 内容变化，拒绝覆盖旧快照" % (symbol, trade_date))
            sets, args = [], []
            for k in _UPDATABLE:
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


def record_run(run_id, trade_date, started_at, finished_at, symbol_count, ok_count, failed_count,
               status, error=None, duration=None, skipped_count=0, retry_count=0):
    _ensure()
    dur = duration if duration is not None else (finished_at - started_at)
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO collection_runs(%s) VALUES(%s)"
                  % (",".join(_RUN_COLS), ",".join(["?"] * len(_RUN_COLS))),
                  (str(run_id), str(trade_date), started_at, finished_at, dur, int(symbol_count),
                   int(ok_count), int(failed_count), int(skipped_count), str(status),
                   int(retry_count), error))


def list_runs(limit=50):
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM collection_runs ORDER BY started_at DESC LIMIT ?"
                         % ",".join(_RUN_COLS), (int(limit),)).fetchall()
    return [dict(zip(_RUN_COLS, r)) for r in rows]


def latest_run():
    r = list_runs(1)
    return r[0] if r else None


def _latest_by_status(prefix_status):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT %s FROM collection_runs WHERE status=? ORDER BY finished_at DESC LIMIT 1"
                      % ",".join(_RUN_COLS), (prefix_status,)).fetchone()
    return dict(zip(_RUN_COLS, r)) if r else None


def latest_success_run():
    return _latest_by_status("complete") or _latest_by_status("partial")


def latest_failed_run():
    return _latest_by_status("failed")


# ---------------- 逐周期成熟度 ----------------
def upsert_label_maturity(symbol, anchor_date, horizon, status, reason=None):
    _ensure()
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO label_maturity(%s) VALUES(%s)"
                  % (",".join(_MAT_COLS), ",".join(["?"] * len(_MAT_COLS))),
                  (str(symbol), str(anchor_date), str(horizon), str(status), time.time()))
        if reason is not None:
            c.execute("UPDATE label_maturity SET reason=? WHERE symbol=? AND anchor_date=? AND horizon=?",
                      (str(reason), str(symbol), str(anchor_date), str(horizon)))


def list_label_maturity(symbol=None, anchor_date=None):
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if anchor_date:
        where.append("anchor_date=?"); args.append(str(anchor_date))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT symbol,anchor_date,horizon,status,reason,updated_at FROM label_maturity%s "
                         "ORDER BY anchor_date DESC, symbol, horizon" % wsql, args).fetchall()
    cols = ["symbol", "anchor_date", "horizon", "status", "reason", "updated_at"]
    return [dict(zip(cols, r)) for r in rows]


def maturity_by_horizon(symbol=None):
    """返回 {horizon: {status: count}}，逐周期统计。"""
    rows = list_label_maturity(symbol=symbol)
    out = {}
    for r in rows:
        h = r["horizon"]; st = r["status"]
        out.setdefault(h, {}).setdefault(st, 0)
        out[h][st] += 1
    return out
