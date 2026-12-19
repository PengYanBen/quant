"""校准证据库（Calibration Evidence Store，增量13.9 收尾）。

用途：为 P0-03 的 calibration_status 提供**真实、可追溯**的校准证据来源。
只有一条“已验证(status=validated)且未过期(now<expires_at)”的校准证据存在时，决策层
`_resolve_calibration` 才允许把概率标记为 `split_conformal_oos_validated`；缺证据/过期一律
不冒充已校准（fail-closed）。

- 存于 PREDICTION_DB_PATH，表 `calibration_evidence`，幂等迁移。
- 由 `oos_evaluation.pipeline.build_calibration` 基于真实 ELIGIBLE OOS 残差计算后登记。
- `get_calibration_evidence()` 返回的 dict 带 `validated` / `expired` / `sample_count` /
  `period` / `coverage` / `evidence_id`，直接供 `decision_service._resolve_calibration` 使用。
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

COLUMNS = {
    "evidence_id": "TEXT PRIMARY KEY",
    "model_name": "TEXT",
    "model_version": "TEXT",
    "feature_version": "TEXT",
    "horizon": "TEXT",
    "calibration_version": "TEXT",
    "method": "TEXT",
    "alpha": "REAL",
    "nominal_coverage": "REAL",
    "calibrated_coverage": "REAL",
    "sample_count": "INTEGER",
    "sample_period": "TEXT",
    "qhat_json": "TEXT",
    "status": "TEXT",          # validated / insufficient / expired
    "certified_at": "REAL",
    "expires_at": "REAL",
    "created_at": "REAL",
}
_COLS = list(COLUMNS.keys())


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def reset_for_tests():
    _inited.clear()


def init_table():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            cols_sql = ", ".join("%s %s" % (n, t) for n, t in COLUMNS.items())
            c.execute("CREATE TABLE IF NOT EXISTS calibration_evidence(%s)" % cols_sql)
            existing = {r[1] for r in c.execute("PRAGMA table_info(calibration_evidence)").fetchall()}
            for n, t in COLUMNS.items():
                if n not in existing and "PRIMARY KEY" not in t:
                    try:
                        c.execute("ALTER TABLE calibration_evidence ADD COLUMN %s %s" % (n, t))
                    except Exception:
                        pass
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_table()


def make_evidence_id(model_name, model_version, horizon, calibration_version, method="split_conformal"):
    raw = "%s|%s|%s|%s|%s" % (model_name, model_version, horizon, calibration_version, method)
    return "cal-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def register_evidence(rec: dict) -> dict:
    """登记/幂等更新一条校准证据（按 evidence_id）。expires_at 缺省用 TTL 计算。"""
    _ensure()
    d = dict(rec)
    if not d.get("evidence_id"):
        d["evidence_id"] = make_evidence_id(d.get("model_name"), d.get("model_version"),
                                            d.get("horizon"), d.get("calibration_version"),
                                            d.get("method") or "split_conformal")
    now = time.time()
    if d.get("created_at") is None:
        d["created_at"] = now
    if d.get("certified_at") is None:
        d["certified_at"] = now
    if d.get("expires_at") is None:
        ttl = int(getattr(pconfig, "PREDICTION_CALIBRATION_TTL_DAYS", 30) or 0)
        d["expires_at"] = (float(d["certified_at"]) + ttl * 86400) if ttl else None
    if isinstance(d.get("qhat_json"), (dict, list)):
        d["qhat_json"] = json.dumps(d["qhat_json"], ensure_ascii=False, default=str)
    vals = [d.get(c) for c in _COLS]
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR REPLACE INTO calibration_evidence(%s) VALUES(%s)"
                      % (",".join(_COLS), ",".join(["?"] * len(_COLS))), tuple(vals))
            c.commit()
            row = c.execute("SELECT %s FROM calibration_evidence WHERE evidence_id=?" % ",".join(_COLS),
                            (str(d["evidence_id"]),)).fetchone()
        finally:
            c.close()
    return dict(zip(_COLS, row)) if row else d


def get_calibration_evidence(model_name=None, model_version=None, horizon=None,
                             calibration_version=None, feature_version=None, now=None):
    """返回最近一条匹配校准证据（含 validated/expired 语义）。无则 None。

    供 decision_service._resolve_calibration 调用：仅 validated 且未过期才算已校准。
    """
    try:
        _ensure()
    except Exception:
        return None
    where, args = [], []
    for col, val in (("model_name", model_name), ("model_version", model_version),
                     ("horizon", horizon), ("calibration_version", calibration_version),
                     ("feature_version", feature_version)):
        if val not in (None, ""):
            where.append("%s=?" % col)
            args.append(str(val))
    sql = "SELECT %s FROM calibration_evidence" % ",".join(_COLS)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY certified_at DESC LIMIT 1"
    try:
        with _lock:
            c = _conn()
            try:
                row = c.execute(sql, tuple(args)).fetchone()
            finally:
                c.close()
    except Exception:
        return None
    if not row:
        return None
    rec = dict(zip(_COLS, row))
    nown = time.time() if now is None else now
    exp = rec.get("expires_at")
    expired = bool(exp is not None and float(nown) > float(exp))
    validated = (str(rec.get("status")) == "validated") and (not expired)
    coverage = rec.get("calibrated_coverage")
    qhat = None
    if rec.get("qhat_json"):
        try:
            qhat = json.loads(rec["qhat_json"])
        except Exception:
            qhat = None
    return {
        "evidence_id": rec.get("evidence_id"),
        "model_name": rec.get("model_name"), "model_version": rec.get("model_version"),
        "feature_version": rec.get("feature_version"), "horizon": rec.get("horizon"),
        "calibration_version": rec.get("calibration_version"), "method": rec.get("method"),
        "alpha": rec.get("alpha"),
        "nominal_coverage": rec.get("nominal_coverage"),
        "coverage": coverage, "calibrated_coverage": coverage,
        "sample_count": rec.get("sample_count"), "period": rec.get("sample_period"),
        "qhat": qhat, "status": rec.get("status"),
        "validated": validated, "expired": expired,
        "certified_at": rec.get("certified_at"), "expires_at": exp,
    }


def list_evidence(model_name=None, horizon=None, limit=200):
    _ensure()
    where, args = [], []
    if model_name:
        where.append("model_name=?")
        args.append(str(model_name))
    if horizon:
        where.append("horizon=?")
        args.append(str(horizon))
    sql = "SELECT %s FROM calibration_evidence" % ",".join(_COLS)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY certified_at DESC LIMIT ?"
    args.append(int(limit))
    with _lock:
        c = _conn()
        try:
            rows = c.execute(sql, tuple(args)).fetchall()
        finally:
            c.close()
    return [dict(zip(_COLS, r)) for r in rows]
