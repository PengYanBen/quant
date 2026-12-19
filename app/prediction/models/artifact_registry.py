"""模型制品注册表（P0-05，增量13.9）：训练产物身份的服务器端可信存储。

Validator 必须按 ``artifact_id`` 从本表**重读**模型身份（model_name / model_version /
algorithm_version / training_cutoff / training_dataset_fingerprint / feature_version /
feature_schema_version / artifact_purpose / training_sample_count / validation_receipt /
artifact_hash / created_at），**不得**直接相信调用方（客户端）传入的这些字段。

- 存于 ``PREDICTION_DB_PATH``，独立表 ``model_artifacts``，与 OOS 评估表同库不同表。
- 按 ``artifact_id`` 幂等 upsert；不触碰历史 OOS 评估记录。
- 训练持久化（multitarget.train_and_persist_artifact）在保存产物后调用 register_from_manifest 注册。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .. import config as pconfig

_lock = threading.RLock()
_inited = set()

COLUMNS = {
    "artifact_id": "TEXT PRIMARY KEY",
    "model_name": "TEXT",
    "model_version": "TEXT",
    "algorithm_version": "TEXT",
    "training_cutoff": "TEXT",
    "training_dataset_fingerprint": "TEXT",
    "feature_version": "TEXT",
    "feature_schema_version": "TEXT",
    "artifact_purpose": "TEXT",
    "training_sample_count": "INTEGER",
    "validation_receipt": "TEXT",
    "artifact_hash": "TEXT",
    "created_at": "REAL",
}
_COLS = list(COLUMNS.keys())

# ============================================================
# 13.9f P0-02: production 用途严格白名单（全模块唯一判定入口）
# ============================================================
PRODUCTION_PURPOSE = "production"
REQUIRED_IDENTITY_FIELDS = ("model_name", "model_version", "feature_version")


def is_production_purpose(purpose) -> bool:
    """正式模型链路只允许 artifact_purpose **精确等于** production。

    research / experimental / unknown / 空值 / fixture / backtest / synthetic / test 等一律非生产。
    全模块（预测事件写入、OOS、校准、决策中心）共用此唯一实现，禁止各自维护不同版本的用途判断。
    """
    return str(purpose or "").strip() == PRODUCTION_PURPOSE


def missing_identity_fields(rec, fields=REQUIRED_IDENTITY_FIELDS):
    """返回 rec 中缺失/空白（None 或仅空白）的必要身份字段列表。"""
    rec = rec or {}
    return [f for f in fields if str(rec.get(f) or "").strip() == ""]


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def reset_for_tests():
    """测试：切换 PREDICTION_DB_PATH 后清空已初始化缓存。"""
    _inited.clear()


def init_table():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            cols_sql = ", ".join("%s %s" % (n, t) for n, t in COLUMNS.items())
            c.execute("CREATE TABLE IF NOT EXISTS model_artifacts(%s)" % cols_sql)
            existing = {row[1] for row in c.execute("PRAGMA table_info(model_artifacts)").fetchall()}
            for n, t in COLUMNS.items():
                if n not in existing and "PRIMARY KEY" not in t:
                    try:
                        c.execute("ALTER TABLE model_artifacts ADD COLUMN %s %s" % (n, t))
                    except Exception:
                        pass
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_table()


def register_artifact(rec: dict) -> dict:
    """注册/幂等更新一条模型制品身份记录（按 artifact_id）。返回库中实际记录。"""
    _ensure()
    d = dict(rec)
    if not d.get("artifact_id"):
        raise ValueError("artifact_id_required")
    if d.get("created_at") is None:
        d["created_at"] = time.time()
    if isinstance(d.get("validation_receipt"), (dict, list)):
        d["validation_receipt"] = json.dumps(d["validation_receipt"], ensure_ascii=False, default=str)
    vals = [d.get(c) for c in _COLS]
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR REPLACE INTO model_artifacts(%s) VALUES(%s)"
                      % (",".join(_COLS), ",".join(["?"] * len(_COLS))), tuple(vals))
            c.commit()
            row = c.execute("SELECT %s FROM model_artifacts WHERE artifact_id=?" % ",".join(_COLS),
                            (str(d["artifact_id"]),)).fetchone()
        finally:
            c.close()
    return dict(zip(_COLS, row)) if row else d


def get_artifact(artifact_id):
    """按 artifact_id 从可信表重读模型制品身份；不存在返回 None。"""
    if not artifact_id:
        return None
    _ensure()
    with _lock:
        c = _conn()
        try:
            row = c.execute("SELECT %s FROM model_artifacts WHERE artifact_id=?" % ",".join(_COLS),
                            (str(artifact_id),)).fetchone()
        finally:
            c.close()
    return dict(zip(_COLS, row)) if row else None


def resolve_artifact_identity(model_name, model_version=None, purpose="production", feature_version=None):
    """P0-02：按 model(+version+purpose+feature_version) 解析**唯一**制品身份。

    - 无候选 → NOT_FOUND；多个候选（如不同 feature_version/artifact 并存且未按 feature_version 收敛）
      → AMBIGUOUS_ARTIFACT（阻断，绝不取“最新”猜测串用）；唯一 → OK。
    """
    _ensure()
    where, args = ["model_name=?"], [str(model_name)]
    if model_version not in (None, ""):
        where.append("model_version=?"); args.append(str(model_version))
    if purpose not in (None, ""):
        where.append("artifact_purpose=?"); args.append(str(purpose))
    if feature_version not in (None, ""):
        where.append("feature_version=?"); args.append(str(feature_version))
    sql = "SELECT %s FROM model_artifacts WHERE %s" % (",".join(_COLS), " AND ".join(where))
    with _lock:
        c = _conn()
        try:
            rows = c.execute(sql, tuple(args)).fetchall()
        finally:
            c.close()
    cands = [dict(zip(_COLS, r)) for r in rows]
    if len(cands) == 0:
        return {"status": "NOT_FOUND", "artifact_id": None, "candidates": []}
    if len(cands) > 1:
        return {"status": "AMBIGUOUS_ARTIFACT", "artifact_id": None,
                "candidates": [{"artifact_id": x.get("artifact_id"),
                                "feature_version": x.get("feature_version")} for x in cands]}
    return {"status": "OK", "artifact_id": cands[0].get("artifact_id"), "candidates": cands}


def find_artifact_by_model(model_name, model_version=None, purpose="production", feature_version=None):
    """兼容入口：仅当能**唯一**解析时返回制品行，否则 None（AMBIGUOUS/NOT_FOUND 均 None，fail-closed）。"""
    res = resolve_artifact_identity(model_name, model_version=model_version, purpose=purpose,
                                    feature_version=feature_version)
    return res["candidates"][0] if res["status"] == "OK" else None


def resolve_and_validate_event_artifact(event, model_name=None, model_version=None, feature_version=None):
    """13.9f P0-01/P0-02 + 13.9g P1-01：统一校验「事件声明的模型身份 vs 制品注册表」。

    返回 {status, artifact_id, artifact, reason}，status ∈ OK/REJECT/BLOCKED/AMBIGUOUS/NOT_FOUND。
    fail-closed：制品身份无法完整确认时一律不得 OK。

    13.9g P1-01：先独立检查**事件自身**的 model_name/model_version/feature_version，缺失即 BLOCKED；
    调用方传入的身份参数只作"期望身份约束"，与事件自身不一致→REJECT，绝不填补/覆盖事件身份字段。
    """
    event = event or {}
    ev_ident = {"model_name": event.get("model_name"),
                "model_version": event.get("model_version"),
                "feature_version": event.get("feature_version")}
    ev_missing = missing_identity_fields(ev_ident)
    if ev_missing:
        return {"status": "BLOCKED", "artifact_id": event.get("model_artifact_id"), "artifact": None,
                "reason": "event_identity_incomplete(%s)" % ",".join(ev_missing)}
    expect = {"model_name": model_name, "model_version": model_version, "feature_version": feature_version}
    exp_mism = []
    for f in REQUIRED_IDENTITY_FIELDS:
        evv = expect[f]
        if evv not in (None, "") and str(evv) != str(ev_ident[f]):
            exp_mism.append("%s:event=%s,expected=%s" % (f, ev_ident[f], evv))
    if exp_mism:
        return {"status": "REJECT", "artifact_id": event.get("model_artifact_id"), "artifact": None,
                "reason": "event_identity_conflicts_caller(%s)" % ",".join(exp_mism)}
    effective = dict(ev_ident)
    ev_aid = event.get("model_artifact_id")
    if ev_aid:
        art = get_artifact(ev_aid)
        if not art:
            return {"status": "REJECT", "artifact_id": ev_aid, "artifact": None,
                    "reason": "model_artifact_not_registered(%s)" % ev_aid}
        if str(art.get("artifact_id")) != str(ev_aid):
            return {"status": "REJECT", "artifact_id": ev_aid, "artifact": art,
                    "reason": "artifact_id_record_mismatch(%s!=%s)" % (ev_aid, art.get("artifact_id"))}
        reg_missing = missing_identity_fields(art)
        if reg_missing:
            return {"status": "BLOCKED", "artifact_id": ev_aid, "artifact": art,
                    "reason": "registry_identity_incomplete(%s)" % ",".join(reg_missing)}
        mism = []
        for field in REQUIRED_IDENTITY_FIELDS:
            if str(effective[field]) != str(art.get(field)):
                mism.append("%s:event=%s,registry=%s" % (field, effective[field], art.get(field)))
        if mism:
            return {"status": "REJECT", "artifact_id": ev_aid, "artifact": art,
                    "reason": "artifact_identity_mismatch(%s)" % ",".join(mism)}
        if not is_production_purpose(art.get("artifact_purpose")):
            return {"status": "BLOCKED", "artifact_id": ev_aid, "artifact": art,
                    "reason": "artifact_not_production_purpose(%s)" % art.get("artifact_purpose")}
        return {"status": "OK", "artifact_id": ev_aid, "artifact": art, "reason": None}
    # 无 artifact_id：按事件自身完整身份唯一解析（缺失已在函数入口阻断）
    res = resolve_artifact_identity(model_name=effective["model_name"],
                                    model_version=effective["model_version"],
                                    purpose=PRODUCTION_PURPOSE,
                                    feature_version=effective["feature_version"])
    if res["status"] == "AMBIGUOUS_ARTIFACT":
        return {"status": "AMBIGUOUS", "artifact_id": None, "artifact": None,
                "reason": "artifact_ambiguous(%d candidates)" % len(res["candidates"])}
    if res["status"] != "OK":
        return {"status": "NOT_FOUND", "artifact_id": None, "artifact": None, "reason": "artifact_not_found"}
    art = res["candidates"][0]
    reg_missing = missing_identity_fields(art)
    if reg_missing:
        return {"status": "BLOCKED", "artifact_id": None, "artifact": art,
                "reason": "registry_identity_incomplete(%s)" % ",".join(reg_missing)}
    if not is_production_purpose(art.get("artifact_purpose")):
        return {"status": "BLOCKED", "artifact_id": None, "artifact": art,
                "reason": "artifact_not_production_purpose(%s)" % art.get("artifact_purpose")}
    return {"status": "OK", "artifact_id": res["artifact_id"], "artifact": art, "reason": None}


def list_artifacts(model_name=None):
    _ensure()
    sql = "SELECT %s FROM model_artifacts" % ",".join(_COLS)
    args = ()
    if model_name:
        sql += " WHERE model_name=?"
        args = (str(model_name),)
    with _lock:
        c = _conn()
        try:
            rows = c.execute(sql, args).fetchall()
        finally:
            c.close()
    return [dict(zip(_COLS, r)) for r in rows]


def register_from_manifest(manifest: dict, model_name=None):
    """从 multitarget 产物 manifest 注册一条模型身份记录（训练持久化时调用）。"""
    m = manifest or {}
    aid = m.get("artifact_id")
    if not aid:
        return None
    rec = {
        "artifact_id": aid,
        "model_name": model_name or m.get("model_type"),
        "model_version": m.get("model_version"),
        "algorithm_version": m.get("objective") or m.get("model_type"),
        "training_cutoff": m.get("training_cutoff"),
        "training_dataset_fingerprint": m.get("dataset_fingerprint") or m.get("matrix_fingerprint"),
        "feature_version": m.get("feature_version") or m.get("feature_schema_version"),
        "feature_schema_version": m.get("feature_schema_version"),
        "artifact_purpose": m.get("purpose") or "production",
        "training_sample_count": m.get("training_sample_count") or m.get("sample_count"),
        "validation_receipt": m.get("validation_receipt"),
        "artifact_hash": m.get("pickle_sha256"),
    }
    return register_artifact(rec)
