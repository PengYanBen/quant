"""增量13.8/13.9 · OOS Evaluation 不可变持久化（P1-02：证据指纹 + 可重试不可变记录）。

表 `oos_evaluations`：
- 不可变：只 INSERT；幂等键 = (prediction_event_id, label_id, evaluator_version,
  evidence_fingerprint, calculation_version)。同一证据指纹+版本重复执行幂等返回既有记录，绝不覆盖。
- 证据变化（evidence_fingerprint 变）→ 新 evaluation_id → 产生新的独立记录，保留旧记录（含 BLOCKED 历史）。
- 不同 evaluator_version / calculation_version → 独立历史。
- 批评估运行记录表 `oos_eval_batch_runs`（批次可追溯）。
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time

from .. import config as pconfig
from . import schemas

_lock = threading.RLock()
_inited = set()


class OOSRepositoryError(RuntimeError):
    pass


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def reset_for_tests():
    _inited.clear()


def init_oos_tables():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            cols_sql = ", ".join("%s %s" % (n, t) for n, t in schemas.OOS_COLUMN_TYPES.items())
            c.execute("CREATE TABLE IF NOT EXISTS oos_evaluations(%s)" % cols_sql)
            existing = {row[1] for row in c.execute("PRAGMA table_info(oos_evaluations)").fetchall()}
            for n, t in schemas.OOS_COLUMN_TYPES.items():
                if n not in existing and "PRIMARY KEY" not in t:
                    try:
                        c.execute("ALTER TABLE oos_evaluations ADD COLUMN %s %s" % (n, t))
                    except Exception:
                        pass
            # P1-02：幂等键升级为包含 evidence_fingerprint + calculation_version（旧索引先删后建）
            c.execute("DROP INDEX IF EXISTS uq_oos_eval")
            c.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_oos_eval_v2 ON oos_evaluations("
                      "prediction_event_id, label_id, evaluator_version, evidence_fingerprint, calculation_version)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_oos_sym_h ON oos_evaluations(symbol, horizon)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_oos_elig ON oos_evaluations(eligibility_status)")
            # P1-01：批评估运行记录（可追溯）
            c.execute("""CREATE TABLE IF NOT EXISTS oos_eval_batch_runs(
                batch_id TEXT PRIMARY KEY, started_at REAL, finished_at REAL, status TEXT,
                counts_json TEXT, note TEXT)""")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_oos_tables()


def make_evaluation_id(prediction_event_id, label_id, evaluator_version,
                       evidence_fingerprint=None, calculation_version=None):
    raw = "%s|%s|%s|%s|%s" % (prediction_event_id, label_id, evaluator_version,
                              evidence_fingerprint or "", calculation_version or "")
    return "oos-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def save_evaluation(record: dict) -> dict:
    """不可变插入：同幂等键返回既有记录；证据变 → 新记录。返回库中实际记录。"""
    _ensure()
    rec = dict(record)
    if not rec.get("evaluation_id"):
        rec["evaluation_id"] = make_evaluation_id(
            rec.get("prediction_event_id"), rec.get("label_id"), rec.get("evaluator_version"),
            rec.get("evidence_fingerprint"), rec.get("calculation_version"))
    if rec.get("created_at") is None:
        rec["created_at"] = time.time()
    cols = schemas.OOS_COLUMNS
    vals = [rec.get(c) for c in cols]
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR IGNORE INTO oos_evaluations(%s) VALUES(%s)"
                      % (",".join(cols), ",".join(["?"] * len(cols))), tuple(vals))
            c.commit()
            row = c.execute("SELECT %s FROM oos_evaluations WHERE evaluation_id=?"
                            % ",".join(cols), (rec["evaluation_id"],)).fetchone()
        finally:
            c.close()
    return dict(zip(cols, row)) if row else rec


def _row_to_dict(row):
    return dict(zip(schemas.OOS_COLUMNS, row))


def get_evaluation(evaluation_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            row = c.execute("SELECT %s FROM oos_evaluations WHERE evaluation_id=?"
                            % ",".join(schemas.OOS_COLUMNS), (evaluation_id,)).fetchone()
        finally:
            c.close()
    return _row_to_dict(row) if row else None


def list_evaluations(symbol=None, horizon=None, model_name=None, model_version=None,
                     feature_version=None, calibration_version=None,
                     eligibility_status=None, include_fixtures=False, limit=100000):
    _ensure()
    where, args = [], []
    for col, val in (("symbol", symbol), ("horizon", horizon), ("model_name", model_name),
                     ("model_version", model_version), ("feature_version", feature_version),
                     ("calibration_version", calibration_version),
                     ("eligibility_status", eligibility_status)):
        if val is not None:
            where.append("%s=?" % col)
            args.append(str(val))
    if not include_fixtures:
        where.append("(is_test_fixture IS NULL OR is_test_fixture=0)")
    sql = "SELECT %s FROM oos_evaluations" % ",".join(schemas.OOS_COLUMNS)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(int(limit))
    with _lock:
        c = _conn()
        try:
            rows = c.execute(sql, tuple(args)).fetchall()
        finally:
            c.close()
    return [_row_to_dict(r) for r in rows]


def count(eligibility_status=None, include_fixtures=False):
    _ensure()
    where, args = [], []
    if eligibility_status is not None:
        where.append("eligibility_status=?")
        args.append(str(eligibility_status))
    if not include_fixtures:
        where.append("(is_test_fixture IS NULL OR is_test_fixture=0)")
    sql = "SELECT COUNT(*) FROM oos_evaluations"
    if where:
        sql += " WHERE " + " AND ".join(where)
    with _lock:
        c = _conn()
        try:
            return int(c.execute(sql, tuple(args)).fetchone()[0])
        finally:
            c.close()


# ---- 批评估运行记录（P1-01）----
def save_batch_run(record: dict) -> dict:
    _ensure()
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR REPLACE INTO oos_eval_batch_runs"
                      "(batch_id, started_at, finished_at, status, counts_json, note) "
                      "VALUES(?,?,?,?,?,?)",
                      (record.get("batch_id"), record.get("started_at"), record.get("finished_at"),
                       record.get("status"), record.get("counts_json"), record.get("note")))
            c.commit()
        finally:
            c.close()
    return record


def get_batch_run(batch_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT batch_id, started_at, finished_at, status, counts_json, note "
                          "FROM oos_eval_batch_runs WHERE batch_id=?", (batch_id,)).fetchone()
        finally:
            c.close()
    return dict(zip(["batch_id", "started_at", "finished_at", "status", "counts_json", "note"], r)) if r else None
