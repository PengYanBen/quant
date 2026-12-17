"""增量13.2 预测事件（prediction_events）P0-01：预测事件真实性 + 可信 PIT 验证器。

P0-01 整改要点：
- 调用方**不得直接指定最终 pit_status**。pit_status 一律由可信验证器
  ``compute_pit_status(pit_evidence)`` 依据证据计算；调用方声明的状态仅作为 claimed 记录，绝不采信。
- ``validate_event_for_formal`` 正式验证时**重新用已存证据计算 PIT**，绝不只信数据库里的
  ``pit_status`` 字符串；并校验事件与 symbol/horizon/model_version/feature_version/输入快照/特征快照一致。
- 本地 SHA-256 仅证明内容完整性，不能证明供应商发布时间（规则4）；无可信发布时间证据最多
  ``forward_observed``（规则5）；历史回填（data_as_of < first_observed_at）→ ``historical_non_pit``（规则7）。

本模块**不做推理、不伪造时间**：started/completed/feature_available 由真实推理链路传入。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from . import config as pconfig
from . import timeutil
from .collector import snapshot_service as _ss

_lock = threading.RLock()
_inited = set()

PIT_STRICT = _ss.STRICT_PIT_PASS          # "strict_pit_pass"
PIT_FORWARD = _ss.FORWARD_OBSERVED        # "forward_observed"
PIT_HISTORICAL = _ss.HISTORICAL_NON_PIT   # "historical_non_pit"
PIT_UNKNOWN = _ss.UNKNOWN                 # "unknown"
PIT_BLOCKED = _ss.BLOCKED                 # "blocked"

_EVENT_COLS = [
    "prediction_event_id", "prediction_snapshot_id", "symbol", "horizon",
    "input_data_snapshot_id", "feature_snapshot_id", "feature_available_at",
    "prediction_started_at", "prediction_completed_at", "model_name", "model_version",
    "feature_version", "calibration_version", "prediction_cutoff", "prediction_status",
    "pit_status", "claimed_pit_status", "pit_evidence_ref", "pit_evidence_json",
    "vendor", "source_record_id", "data_fetched_at", "vendor_published_at",
    "first_observed_at", "data_as_of", "created_at",
]

_ADDED_COLS = {"claimed_pit_status": "TEXT", "pit_evidence_json": "TEXT",
               "vendor": "TEXT", "source_record_id": "TEXT"}


class PredictionEventError(ValueError):
    """预测事件不满足严格时间/快照约束。"""


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _migrate(c):
    try:
        existing = {row[1] for row in c.execute("PRAGMA table_info(prediction_events)").fetchall()}
    except Exception:
        return
    for col, typ in _ADDED_COLS.items():
        if col not in existing:
            try:
                c.execute("ALTER TABLE prediction_events ADD COLUMN %s %s" % (col, typ))
            except Exception:
                pass


def init_prediction_event_tables():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            c.execute("""CREATE TABLE IF NOT EXISTS prediction_events(
                prediction_event_id TEXT PRIMARY KEY, prediction_snapshot_id TEXT, symbol TEXT, horizon TEXT,
                input_data_snapshot_id TEXT, feature_snapshot_id TEXT, feature_available_at TEXT,
                prediction_started_at TEXT, prediction_completed_at TEXT, model_name TEXT, model_version TEXT,
                feature_version TEXT, calibration_version TEXT, prediction_cutoff TEXT, prediction_status TEXT,
                pit_status TEXT, claimed_pit_status TEXT, pit_evidence_ref TEXT, pit_evidence_json TEXT,
                vendor TEXT, source_record_id TEXT, data_fetched_at TEXT, vendor_published_at TEXT,
                first_observed_at TEXT, data_as_of TEXT, created_at REAL)""")
            _migrate(c)
            c.execute("CREATE INDEX IF NOT EXISTS idx_pe_sym ON prediction_events(symbol, horizon)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_prediction_event_tables()


def _aware(x):
    try:
        return timeutil.to_aware(x)
    except Exception:
        return None


def classify_pit_status(*, data_as_of, first_observed_at, vendor_published_at=None, fetched_at=None,
                        prediction_cutoff=None, feature_available_at=None,
                        has_trusted_publish_time=None, local_hash_verified=None):
    """诚实 PIT 时间分类（委托 snapshot_service + P0-03 规则 4/5 加固）。"""
    base = _ss.classify_pit(data_as_of, first_observed_at,
                            vendor_published_at=vendor_published_at, fetched_at=fetched_at,
                            prediction_cutoff=prediction_cutoff,
                            feature_available_at=feature_available_at,
                            local_evidence_verified=local_hash_verified)
    if base == PIT_STRICT and not has_trusted_publish_time:
        return PIT_FORWARD
    return base


def compute_pit_status(pit_evidence: dict) -> str:
    """**唯一可信 PIT 判定入口**：由证据计算 pit_status（调用方不得自行指定最终状态）。

    pit_evidence 可含：data_as_of, first_observed_at, vendor_published_at, fetched_at,
    prediction_cutoff, feature_available_at, trusted_publish_time(bool), source_record_id,
    vendor, local_hash_verified.
    规则：无可信发布时间证据（既无 source_record_id 也无 vendor_published_at，或 trusted_publish_time!=True）
    时**绝不 strict**；历史回填→historical_non_pit。
    """
    ev = pit_evidence or {}
    has_source = bool(str(ev.get("source_record_id") or "").strip())
    has_vendor_time = bool(str(ev.get("vendor_published_at") or "").strip())
    trusted = bool(ev.get("trusted_publish_time")) and (has_source or has_vendor_time)
    return classify_pit_status(
        data_as_of=ev.get("data_as_of"), first_observed_at=ev.get("first_observed_at"),
        vendor_published_at=ev.get("vendor_published_at"), fetched_at=ev.get("fetched_at"),
        prediction_cutoff=ev.get("prediction_cutoff"), feature_available_at=ev.get("feature_available_at"),
        has_trusted_publish_time=trusted, local_hash_verified=ev.get("local_hash_verified"))


def create_prediction_event(*, symbol, horizon, prediction_started_at, prediction_completed_at,
                            feature_available_at, input_data_snapshot_id, feature_snapshot_id,
                            model_name, model_version, feature_version=None, calibration_version=None,
                            prediction_cutoff=None, prediction_status=None, pit_evidence=None,
                            claimed_pit_status=None, data_fetched_at=None, first_observed_at=None,
                            prediction_snapshot_id=None, data_as_of=None, vendor_published_at=None,
                            source_record_id=None, trusted_publish_time=None, local_hash_verified=None,
                            vendor=None) -> dict:
    """校验并落库一条预测事件。**pit_status 由 compute_pit_status 计算，不接受调用方指定最终值**。

    ``claimed_pit_status`` 仅作审计记录，不采信。
    """
    st = _aware(prediction_started_at)
    ct = _aware(prediction_completed_at)
    fa = _aware(feature_available_at)
    if st is None:
        raise PredictionEventError("prediction_started_at 必填且须可解析")
    if ct is None:
        raise PredictionEventError("prediction_completed_at 必填且须可解析")
    if fa is None:
        raise PredictionEventError("feature_available_at 必填且须可解析")
    if fa > st:
        raise PredictionEventError(
            "feature_available_at(%s) 晚于 prediction_started_at(%s)" % (fa.isoformat(), st.isoformat()))
    if ct < st:
        raise PredictionEventError(
            "prediction_completed_at(%s) 早于 prediction_started_at(%s)" % (ct.isoformat(), st.isoformat()))
    if not str(input_data_snapshot_id or "").strip():
        raise PredictionEventError("input_data_snapshot_id 必填：禁止按股票代码模糊匹配最新数据")
    if not str(feature_snapshot_id or "").strip():
        raise PredictionEventError("feature_snapshot_id 必填")
    if not str(model_version or "").strip():
        raise PredictionEventError("model_version 必填")

    # 归并证据（个别字段可覆盖 pit_evidence）
    ev = dict(pit_evidence or {})
    for k, v in (("data_as_of", data_as_of), ("first_observed_at", first_observed_at),
                 ("vendor_published_at", vendor_published_at), ("fetched_at", data_fetched_at),
                 ("prediction_cutoff", prediction_cutoff), ("feature_available_at", fa.isoformat()),
                 ("source_record_id", source_record_id), ("trusted_publish_time", trusted_publish_time),
                 ("local_hash_verified", local_hash_verified), ("vendor", vendor)):
        if v is not None:
            ev[k] = v
    pit_status = compute_pit_status(ev)   # 唯一可信来源

    rec = {
        "prediction_event_id": "pe-" + uuid.uuid4().hex[:16],
        "prediction_snapshot_id": prediction_snapshot_id,
        "symbol": str(symbol), "horizon": str(horizon),
        "input_data_snapshot_id": str(input_data_snapshot_id),
        "feature_snapshot_id": str(feature_snapshot_id),
        "feature_available_at": fa.isoformat(),
        "prediction_started_at": st.isoformat(),
        "prediction_completed_at": ct.isoformat(),
        "model_name": model_name, "model_version": model_version,
        "feature_version": feature_version, "calibration_version": calibration_version,
        "prediction_cutoff": (prediction_cutoff or None), "prediction_status": prediction_status,
        "pit_status": pit_status,
        "claimed_pit_status": claimed_pit_status,
        "pit_evidence_ref": ev.get("source_record_id"),
        "pit_evidence_json": json.dumps(ev, ensure_ascii=False, default=str),
        "vendor": ev.get("vendor"), "source_record_id": ev.get("source_record_id"),
        "data_fetched_at": ev.get("fetched_at"), "vendor_published_at": ev.get("vendor_published_at"),
        "first_observed_at": ev.get("first_observed_at"), "data_as_of": ev.get("data_as_of"),
        "created_at": time.time(),
    }
    _ensure()
    vals = [rec.get(k) for k in _EVENT_COLS]
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT INTO prediction_events(%s) VALUES(%s)"
                      % (",".join(_EVENT_COLS), ",".join(["?"] * len(_EVENT_COLS))), tuple(vals))
            c.commit()
        finally:
            c.close()
    return rec


def get_prediction_event(event_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT %s FROM prediction_events WHERE prediction_event_id=?"
                          % ",".join(_EVENT_COLS), (event_id,)).fetchone()
        finally:
            c.close()
    return dict(zip(_EVENT_COLS, r)) if r else None


def list_prediction_events(symbol=None, horizon=None, limit=100):
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon))
    sql = "SELECT %s FROM prediction_events" % ",".join(_EVENT_COLS)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC LIMIT ?"; args.append(int(limit))
    with _lock:
        c = _conn()
        try:
            rows = c.execute(sql, tuple(args)).fetchall()
        finally:
            c.close()
    return [dict(zip(_EVENT_COLS, r)) for r in rows]


def _evidence_of(event):
    """取事件已存证据（优先 pit_evidence_json，回退拼装）。"""
    raw = event.get("pit_evidence_json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "data_as_of": event.get("data_as_of"),
        "first_observed_at": event.get("first_observed_at"),
        "vendor_published_at": event.get("vendor_published_at"),
        "fetched_at": event.get("data_fetched_at"),
        "prediction_cutoff": event.get("prediction_cutoff"),
        "feature_available_at": event.get("feature_available_at"),
        "trusted_publish_time": False,
        "source_record_id": event.get("source_record_id"),
        "vendor": event.get("vendor"),
    }


def validate_event_for_formal(event, expected=None) -> tuple:
    """正式验证：**重新用证据计算 PIT**（不信 pit_status 字段）+ 快照/绑定/时间校验。返回 (ok, issues)。"""
    if not event:
        return False, ["prediction_event_missing"]
    issues = []
    # 1) 重新计算 PIT（绝不只信数据库中的 pit_status 字符串）
    recomputed = compute_pit_status(_evidence_of(event))
    if recomputed != PIT_STRICT:
        issues.append("pit_not_strict_recomputed(%s)" % recomputed)
    # 2) 快照绑定
    if not str(event.get("input_data_snapshot_id") or "").strip():
        issues.append("input_data_snapshot_missing")
    if not str(event.get("feature_snapshot_id") or "").strip():
        issues.append("feature_snapshot_missing")
    # 3) 与期望的 symbol/horizon/model_version/feature_version/快照 一致
    if expected:
        for k in ("symbol", "horizon", "model_version", "feature_version",
                  "input_data_snapshot_id", "feature_snapshot_id"):
            exp = expected.get(k)
            if exp is not None and str(exp) != str(event.get(k) or ""):
                issues.append("%s_mismatch(event=%s,expected=%s)" % (k, event.get(k), exp))
    # 4) 时间序
    fa = _aware(event.get("feature_available_at"))
    st = _aware(event.get("prediction_started_at"))
    ct = _aware(event.get("prediction_completed_at"))
    if fa is None or st is None or ct is None:
        issues.append("time_fields_incomplete")
    else:
        if fa > st:
            issues.append("feature_after_start")
        if ct < st:
            issues.append("complete_before_start")
    return (len(issues) == 0), issues
