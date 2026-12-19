"""校准证据库（Calibration Evidence Store）— Increment 13.9c 加固。

P0-02：校准证据必须绑定**完整身份**，禁止跨股票/跨特征版本/跨模型制品共享：
    symbol, horizon, model_name, model_version, artifact_id, feature_version,
    calibration_version, calibration_method, method_version

P0-01：由 oos_evaluation.pipeline.build_calibration 以**时间隔离**方式登记
    （校准集算 qhat，独立验证集检验覆盖率/区间宽度/样本量），并记录
    calibration_sample_ids / validation_sample_ids / calibration_period / validation_period。

只有 status==validated 且未过期证据才算“已校准”。旧证据缺失 symbol/artifact_id 时，
按完整身份查询不会命中（NULL 不匹配），因此**不会自动升级为 validated**（fail-closed）。
迁移幂等：CREATE IF NOT EXISTS + 逐列 ALTER ADD COLUMN，保留历史行。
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
    # ---- 完整身份（P0-02）----
    "symbol": "TEXT",
    "horizon": "TEXT",
    "model_name": "TEXT",
    "model_version": "TEXT",
    "artifact_id": "TEXT",
    "feature_version": "TEXT",
    "calibration_version": "TEXT",
    "method": "TEXT",
    "method_version": "TEXT",
    # ---- 计算与验证（P0-01）----
    "alpha": "REAL",
    "nominal_coverage": "REAL",
    "calibrated_coverage": "REAL",   # 独立验证集上的校准后覆盖率
    "validation_coverage": "REAL",
    "sample_count": "INTEGER",       # 有效验证样本量
    "calibration_sample_count": "INTEGER",
    "validation_sample_count": "INTEGER",
    "sample_period": "TEXT",
    "calibration_period": "TEXT",
    "validation_period": "TEXT",
    "calibration_sample_ids": "TEXT",
    "validation_sample_ids": "TEXT",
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


def make_evidence_id(symbol=None, horizon=None, model_name=None, model_version=None,
                     artifact_id=None, feature_version=None, calibration_version=None,
                     method="split_conformal", method_version=None):
    """证据 ID 覆盖完整身份 —— 不同股票/特征版本/制品 → 不同 evidence_id（P0-02）。"""
    raw = "|".join(str(x if x is not None else "") for x in
                   (symbol, horizon, model_name, model_version, artifact_id, feature_version,
                    calibration_version, method, method_version))
    return "cal-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _dump(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, default=str)
    return v


def register_evidence(rec: dict) -> dict:
    """登记/幂等更新一条校准证据（按完整身份算 evidence_id）。expires_at 缺省用 TTL。"""
    _ensure()
    d = dict(rec)
    if not d.get("evidence_id"):
        d["evidence_id"] = make_evidence_id(
            symbol=d.get("symbol"), horizon=d.get("horizon"), model_name=d.get("model_name"),
            model_version=d.get("model_version"), artifact_id=d.get("artifact_id"),
            feature_version=d.get("feature_version"), calibration_version=d.get("calibration_version"),
            method=d.get("method") or "split_conformal", method_version=d.get("method_version"))
    now = time.time()
    if d.get("created_at") is None:
        d["created_at"] = now
    if d.get("certified_at") is None:
        d["certified_at"] = now
    if d.get("expires_at") is None:
        ttl = int(getattr(pconfig, "PREDICTION_CALIBRATION_TTL_DAYS", 30) or 0)
        d["expires_at"] = (float(d["certified_at"]) + ttl * 86400) if ttl else None
    for k in ("qhat_json", "calibration_sample_ids", "validation_sample_ids"):
        d[k] = _dump(d.get(k))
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


def get_calibration_evidence(symbol=None, horizon=None, model_name=None, model_version=None,
                             artifact_id=None, feature_version=None, calibration_version=None,
                             method=None, method_version=None, now=None, require_full_identity=True):
    """P0-01：按**完整身份**查询校准证据（validated/expired 语义）。无则 None。

    完整身份 = symbol/horizon/model_name/model_version/artifact_id/feature_version/
    calibration_version/method/method_version。require_full_identity=True（默认，决策用）时，
    任何关键身份缺失→直接 None（fail-closed），绝不省略条件去命中其他股票/制品/特征版本。
    """
    if require_full_identity:
        _req = {"symbol": symbol, "horizon": horizon, "model_name": model_name,
                "model_version": model_version, "artifact_id": artifact_id,
                "feature_version": feature_version, "calibration_version": calibration_version,
                "method": method, "method_version": method_version}
        if any(v in (None, "") for v in _req.values()):
            return None
    try:
        _ensure()
    except Exception:
        return None
    where, args = [], []
    for col, val in (("symbol", symbol), ("horizon", horizon), ("model_name", model_name),
                     ("model_version", model_version), ("artifact_id", artifact_id),
                     ("feature_version", feature_version), ("calibration_version", calibration_version),
                     ("method", method), ("method_version", method_version)):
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
    # P0-01：完整身份（9 项）全部存在才算 identity_complete（旧证据缺失→不升级）
    _idf = ("symbol", "horizon", "model_name", "model_version", "artifact_id",
            "feature_version", "calibration_version", "method", "method_version")
    identity_complete = all(rec.get(k) not in (None, "") for k in _idf)
    validated = (str(rec.get("status")) == "validated") and (not expired) and identity_complete
    coverage = rec.get("calibrated_coverage")
    def _j(x):
        if not x:
            return None
        try:
            return json.loads(x)
        except Exception:
            return None
    return {
        "evidence_id": rec.get("evidence_id"),
        "symbol": rec.get("symbol"),
        "horizon": rec.get("horizon"), "model_name": rec.get("model_name"),
        "model_version": rec.get("model_version"), "artifact_id": rec.get("artifact_id"),
        "feature_version": rec.get("feature_version"), "calibration_version": rec.get("calibration_version"),
        "method": rec.get("method"), "method_version": rec.get("method_version"),
        "alpha": rec.get("alpha"),
        "nominal_coverage": rec.get("nominal_coverage"),
        "coverage": coverage, "calibrated_coverage": coverage,
        "validation_coverage": rec.get("validation_coverage"),
        "sample_count": rec.get("validation_sample_count") or rec.get("sample_count"),
        "calibration_sample_count": rec.get("calibration_sample_count"),
        "validation_sample_count": rec.get("validation_sample_count"),
        "period": rec.get("sample_period"),
        "calibration_period": rec.get("calibration_period"),
        "validation_period": rec.get("validation_period"),
        "calibration_sample_ids": _j(rec.get("calibration_sample_ids")) or [],
        "validation_sample_ids": _j(rec.get("validation_sample_ids")) or [],
        "qhat": _j(rec.get("qhat_json")),
        "status": rec.get("status"),
        "identity_complete": identity_complete,
        "validated": validated, "expired": expired,
        "certified_at": rec.get("certified_at"), "expires_at": exp,
    }


def list_evidence(symbol=None, model_name=None, horizon=None, limit=200):
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?")
        args.append(str(symbol))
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
