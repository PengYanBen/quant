"""增量14.0b · P0-02 模型产物溯源注册表（服务端可查询，SQLite；加固版）。

在 14.0 基础上加固：
- 显式 `model_family` / `model_type`（ML / STATISTICAL / ENSEMBLE）/ `provenance_policy`，
  **不再靠"字段是否为空"推断模型类型**。
- 区分 **artifact identity**（model_artifact_id：name+version+type+purpose）与 **artifact content hash**
  （规范化 JSON 全字段 SHA-256）。
- 同一 identity：
  - 内容完全一致 → 幂等返回既有记录；
  - 内容不一致 → 抛 ArtifactConflictError（明确冲突，禁止静默覆盖/静默返回旧内容）。
- 新模型版本 → 新 identity → 新产物 ID；历史产物不可变保留。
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
VALID_MODEL_TYPES = ("ML", "STATISTICAL", "ENSEMBLE")

_COLUMNS = [
    "model_artifact_id", "model_name", "model_version", "model_family", "model_type",
    "artifact_purpose", "provenance_policy", "algorithm_version", "parameters_hash",
    "training_cutoff", "training_dataset_fingerprint", "training_data_available_at",
    "feature_version", "feature_schema_version", "artifact_content_hash", "dependency_versions_json",
    "component_artifact_ids_json", "component_models_json", "weights_version", "weights_hash",
    "ensemble_algorithm_version", "status", "created_at",
]
# identity = 决定"这是哪个产物"的字段
_IDENTITY_FIELDS = ("model_name", "model_version", "model_type", "artifact_purpose")
# content = 其余全部实质字段（用于内容哈希/冲突检测）
_CONTENT_FIELDS = [c for c in _COLUMNS if c not in ("model_artifact_id", "artifact_content_hash", "created_at")]


class ArtifactConflictError(RuntimeError):
    """同一 artifact identity 出现内容不一致（篡改/冲突）。"""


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
                model_family TEXT, model_type TEXT, artifact_purpose TEXT, provenance_policy TEXT,
                algorithm_version TEXT, parameters_hash TEXT, training_cutoff TEXT,
                training_dataset_fingerprint TEXT, training_data_available_at TEXT,
                feature_version TEXT, feature_schema_version TEXT, artifact_content_hash TEXT,
                dependency_versions_json TEXT, component_artifact_ids_json TEXT, component_models_json TEXT,
                weights_version TEXT, weights_hash TEXT, ensemble_algorithm_version TEXT,
                status TEXT, created_at REAL)""")
            # 兼容旧库补列
            existing = {row[1] for row in c.execute("PRAGMA table_info(model_artifacts)").fetchall()}
            for col in ("model_family", "model_type", "provenance_policy", "provenance_policy",
                        "weights_hash", "ensemble_algorithm_version"):
                if col not in existing:
                    try:
                        c.execute("ALTER TABLE model_artifacts ADD COLUMN %s TEXT" % col)
                    except Exception:
                        pass
            c.execute("CREATE INDEX IF NOT EXISTS idx_art_ident ON model_artifacts(model_name, model_version)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_artifact_tables()


def _jsonify(rec):
    for jk, v in (("dependency_versions_json", rec.get("dependency_versions_json")),
                  ("component_artifact_ids_json", rec.get("component_artifact_ids_json")),
                  ("component_models_json", rec.get("component_models_json"))):
        if rec.get(jk) is None and v is not None:
            rec[jk] = v
    for jk in ("dependency_versions_json", "component_artifact_ids_json", "component_models_json"):
        v = rec.get(jk)
        if isinstance(v, (dict, list)):
            rec[jk] = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    return rec


def make_artifact_id(**kw) -> str:
    parts = [str(kw.get(k) or "") for k in _IDENTITY_FIELDS]
    return "art-" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def make_content_hash(**kw) -> str:
    payload = {c: (kw.get(c) if not isinstance(kw.get(c), (dict, list))
                   else json.dumps(kw.get(c), ensure_ascii=False, sort_keys=True, default=str))
               for c in _CONTENT_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def register_artifact(**kw) -> dict:
    """登记一条模型产物。同 identity 同内容幂等；内容不一致 → ArtifactConflictError。"""
    _ensure()
    # P0-01：字段别名归一 —— runner 传入 dependency_versions / component_artifact_ids / component_models，
    # 而表列名为 *_json；此前后缀不一致导致这些字段被静默丢弃（Ensemble 组件ID与依赖版本丢失）。
    for _alias, _target in (("dependency_versions", "dependency_versions_json"),
                            ("component_artifact_ids", "component_artifact_ids_json"),
                            ("component_models", "component_models_json")):
        if kw.get(_target) is None and kw.get(_alias) is not None:
            kw[_target] = kw[_alias]
    rec = {c: kw.get(c) for c in _COLUMNS}
    rec = _jsonify(rec)
    if not rec.get("status"):
        rec["status"] = "active"
    if not rec.get("model_artifact_id"):
        rec["model_artifact_id"] = make_artifact_id(**rec)
    rec["artifact_content_hash"] = make_content_hash(**rec)
    aid = rec["model_artifact_id"]

    with _lock:
        c = _conn()
        try:
            fullrow = c.execute("SELECT %s FROM model_artifacts WHERE model_artifact_id=?"
                                % ",".join(_COLUMNS), (aid,)).fetchone()
            if fullrow is not None:
                existing = dict(zip(_COLUMNS, fullrow))
                existing_hash = str(existing.get("artifact_content_hash") or "").strip()
                if not existing_hash:
                    # P1-01：旧记录哈希为空 → 从现有字段重建后比对；内容不同即冲突（历史产物不可覆盖）
                    existing_hash = rebuild_content_hash(existing)
                    if existing_hash and existing_hash != rec["artifact_content_hash"]:
                        raise ArtifactConflictError("artifact_content_conflict_legacy(%s)" % aid)
                elif existing_hash != rec["artifact_content_hash"]:
                    raise ArtifactConflictError("artifact_content_conflict(%s)" % aid)
                # 幂等：返回既有记录（不覆盖历史）
                return existing
            if rec.get("created_at") is None:
                rec["created_at"] = time.time()
            c.execute("INSERT INTO model_artifacts(%s) VALUES(%s)"
                      % (",".join(_COLUMNS), ",".join(["?"] * len(_COLUMNS))),
                      tuple(rec.get(x) for x in _COLUMNS))
            c.commit()
            full = c.execute("SELECT %s FROM model_artifacts WHERE model_artifact_id=?"
                             % ",".join(_COLUMNS), (aid,)).fetchone()
        finally:
            c.close()
    return dict(zip(_COLUMNS, full))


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


def rebuild_content_hash(rec) -> str:
    """P1-01：从数据库现有字段重建 artifact_content_hash（排除 id/hash/created）。"""
    try:
        return make_content_hash(**dict(rec or {}))
    except Exception:
        return None


def resolve_artifact_hash_status(art):
    """P1-01：返回 (status, hash)。

    - 有哈希 → ("ok", hash)。
    - 哈希为空：若关键字段齐全可重建 → ("rebuilt", rebuilt_hash)；否则 ("legacy_unverified", None)。
    legacy_unverified 不得进入正式 OOS（由 validator 阻断）。
    """
    if art is None:
        return "missing", None
    h = str(art.get("artifact_content_hash") or "").strip()
    if h:
        return "ok", h
    rebuilt = rebuild_content_hash(art)
    require = ("model_name", "model_version", "model_type", "artifact_purpose")
    if rebuilt and all(str(art.get(k) or "").strip() for k in require):
        return "rebuilt", rebuilt
    return "legacy_unverified", None


def is_valid_status(s) -> bool:
    return str(s or "").strip().lower() in VALID_STATUSES


def is_valid_model_type(t) -> bool:
    return str(t or "").strip().upper() in VALID_MODEL_TYPES
