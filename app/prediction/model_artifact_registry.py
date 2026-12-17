"""增量14.0 · P0-02 模型产物溯源注册表（服务端可查询，SQLite）。

区别于 models/multitarget.ModelArtifactRegistry（文件型 pickle 产物），本模块提供 **SQLite 可查询**
的模型产物溯源表 model_artifacts：OOS Validator 依据 Prediction Event 的 model_artifact_id
**服务端反查真实产物**，核验身份/训练/特征/用途/Ensemble，绝不相信调用方自报 model_info。

- 不可变：只 INSERT OR IGNORE；同一 identity 幂等。
- model_artifact_id 由 identity+内容确定性派生。
- 字段覆盖规格要求：identity / purpose / algorithm_version / parameters_hash / training_cutoff /
  training_dataset_fingerprint / training_data_available_at / feature_version / feature_schema_version /
  artifact_content_hash / dependency_versions / ensemble(components/weights) / status / created_at。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time

from . import config as pconfig

_lock = threading.RLock()
_inited = set()

VALID_STATUSES = ("active", "valid", "production")

_COLUMNS = [
    "model_artifact_id", "model_name", "model_version", "artifact_purpose", "algorithm_version",
    "parameters_hash", "training_cutoff", "training_dataset_fingerprint", "training_data_available_at",
    "feature_version", "feature_schema_version", "artifact_content_hash", "dependency_versions_json",
    "component_artifact_ids_json", "component_models_json", "weights_version", "weights_hash",
    "ensemble_algorithm_version", "status", "created_at",
]


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def reset_for_tests():
    _inited.clear()


def init_artifact_tables():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            c.execute("""CREATE TABLE IF NOT EXISTS model_artifacts(
                model_artifact_id TEXT PRIMARY KEY, model_name TEXT, model_version TEXT,
                artifact_purpose TEXT, algorithm_version TEXT, parameters_hash TEXT,
                training_cutoff TEXT, training_dataset_fingerprint TEXT, training_data_available_at TEXT,
                feature_version TEXT, feature_schema_version TEXT, artifact_content_hash TEXT,
                dependency_versions_json TEXT, component_artifact_ids_json TEXT, component_models_json TEXT,
                weights_version TEXT, weights_hash TEXT, ensemble_algorithm_version TEXT,
                status TEXT, created_at REAL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_art_ident ON model_artifacts(model_name, model_version)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_artifact_tables()


def make_artifact_id(**kw) -> str:
    parts = [str(kw.get(k) or "") for k in (
        "model_name", "model_version", "artifact_purpose", "algorithm_version", "parameters_hash",
        "training_dataset_fingerprint", "feature_version", "component_artifact_ids_json", "weights_hash")]
    return "art-" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def register_artifact(**kw) -> dict:
    """登记一条模型产物（不可变，同 identity 幂等）。返回库中记录。"""
    _ensure()
    rec = {c: kw.get(c) for c in _COLUMNS}
    for jk, v in (("dependency_versions_json", kw.get("dependency_versions")),
                  ("component_artifact_ids_json", kw.get("component_artifact_ids")),
                  ("component_models_json", kw.get("component_models"))):
        if rec.get(jk) is None and v is not None:
            rec[jk] = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    if not rec.get("model_artifact_id"):
        rec["model_artifact_id"] = make_artifact_id(**rec)
    if rec.get("status") is None:
        rec["status"] = "active"
    if rec.get("created_at") is None:
        rec["created_at"] = time.time()
    cols = _COLUMNS
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR IGNORE INTO model_artifacts(%s) VALUES(%s)"
                      % (",".join(cols), ",".join(["?"] * len(cols))), tuple(rec.get(x) for x in cols))
            c.commit()
            row = c.execute("SELECT %s FROM model_artifacts WHERE model_artifact_id=?"
                            % ",".join(cols), (rec["model_artifact_id"],)).fetchone()
        finally:
            c.close()
    return dict(zip(cols, row)) if row else rec


def get_artifact(model_artifact_id):
    if not model_artifact_id:
        return None
    _ensure()
    with _lock:
        c = _conn()
        try:
            row = c.execute("SELECT %s FROM model_artifacts WHERE model_artifact_id=?"
                            % ",".join(_COLUMNS), (model_artifact_id,)).fetchone()
        finally:
            c.close()
    return dict(zip(_COLUMNS, row)) if row else None


def is_valid_status(s) -> bool:
    return str(s or "").strip().lower() in VALID_STATUSES
