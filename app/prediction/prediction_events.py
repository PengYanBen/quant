"""增量13.1 P0-03 预测事件（prediction_events）：独立、可追溯的「真实模型推理」事件。

设计目标（P0-03）：
- 预测事件必须由**实际模型推理过程**创建，记录真实 started/completed 时间与快照引用；
- 严格区分时间语义：
      data_fetched_at != feature_available_at != prediction_started_at != prediction_completed_at
- 约束：feature_available_at <= prediction_started_at <= prediction_completed_at；
- 必须绑定 input_data_snapshot_id + feature_snapshot_id，禁止按股票代码模糊匹配「最新数据」；
- PIT 规则：
    (4) 本地 SHA-256 仅证明内容一致，**不能单独证明历史发布时间**；
    (5) 无可信时间证据不得自动升级为 strict_pit_pass；
    (6) historical_non_pit / forward_observed / strict_pit_pass 严格区分。

本模块**不做推理、不伪造时间**：started/completed/feature_available 等均由调用方（真实推理链路）
传入，本模块只负责校验与落库；已有历史数据不得伪造推理时间安全迁移（此处不做写入历史记录）。
"""
from __future__ import annotations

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
    "pit_status", "pit_evidence_ref", "data_fetched_at", "vendor_published_at",
    "first_observed_at", "data_as_of", "created_at",
]


class PredictionEventError(ValueError):
    """预测事件不满足严格时间/快照约束。"""


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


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
                pit_status TEXT, pit_evidence_ref TEXT, data_fetched_at TEXT, vendor_published_at TEXT,
                first_observed_at TEXT, data_as_of TEXT, created_at REAL)""")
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
    """诚实 PIT 分类（委托 snapshot_service 时间分类 + P0-03 规则 4/5 加固）。

    规则 4/5：即使 time 分类得到 strict_pit_pass，只要**没有可信发布时间/时间证据**
    （has_trusted_publish_time 非 True），一律降级为 forward_observed——本地 hash 正确不算数。
    """
    base = _ss.classify_pit(data_as_of, first_observed_at,
                            vendor_published_at=vendor_published_at, fetched_at=fetched_at,
                            prediction_cutoff=prediction_cutoff,
                            feature_available_at=feature_available_at,
                            local_evidence_verified=local_hash_verified)
    if base == PIT_STRICT and not has_trusted_publish_time:
        return PIT_FORWARD
    return base


def create_prediction_event(*, symbol, horizon, prediction_started_at, prediction_completed_at,
                            feature_available_at, input_data_snapshot_id, feature_snapshot_id,
                            model_name, model_version, feature_version=None, calibration_version=None,
                            prediction_cutoff=None, prediction_status=None, pit_status=None,
                            pit_evidence_ref=None, data_fetched_at=None, vendor_published_at=None,
                            first_observed_at=None, prediction_snapshot_id=None, data_as_of=None,
                            has_trusted_publish_time=None, local_hash_verified=None) -> dict:
    """校验并落库一条预测事件；任一硬约束不满足则抛 PredictionEventError（不静默降级）。"""
    st = _aware(prediction_started_at)
    ct = _aware(prediction_completed_at)
    fa = _aware(feature_available_at)
    if st is None:
        raise PredictionEventError("prediction_started_at 必填且须可解析")
    if ct is None:
        raise PredictionEventError("prediction_completed_at 必填且须可解析")
    if fa is None:
        raise PredictionEventError("feature_available_at 必填且须可解析")
    # P0-03 时间序：feature_available_at <= prediction_started_at <= prediction_completed_at
    if fa > st:
        raise PredictionEventError(
            "feature_available_at(%s) 晚于 prediction_started_at(%s)" % (fa.isoformat(), st.isoformat()))
    if ct < st:
        raise PredictionEventError(
            "prediction_completed_at(%s) 早于 prediction_started_at(%s)" % (ct.isoformat(), st.isoformat()))
    # 快照绑定（禁止按代码模糊匹配最新数据 / 缺快照不得创建合格事件）
    if not str(input_data_snapshot_id or "").strip():
        raise PredictionEventError("input_data_snapshot_id 必填：禁止按股票代码模糊匹配最新数据")
    if not str(feature_snapshot_id or "").strip():
        raise PredictionEventError("feature_snapshot_id 必填")
    if not str(model_version or "").strip():
        raise PredictionEventError("model_version 必填")

    if pit_status is None:
        pit_status = classify_pit_status(
            data_as_of=data_as_of, first_observed_at=first_observed_at,
            vendor_published_at=vendor_published_at, fetched_at=data_fetched_at,
            prediction_cutoff=prediction_cutoff, feature_available_at=feature_available_at,
            has_trusted_publish_time=has_trusted_publish_time,
            local_hash_verified=local_hash_verified)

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
        "pit_status": pit_status, "pit_evidence_ref": pit_evidence_ref,
        "data_fetched_at": data_fetched_at, "vendor_published_at": vendor_published_at,
        "first_observed_at": first_observed_at, "data_as_of": data_as_of,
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


def validate_event_for_formal(event) -> tuple:
    """正式买卖决策要求引用的预测事件满足：严格 PIT + 快照齐全 + 时间序一致。返回 (ok, issues)。"""
    if not event:
        return False, ["prediction_event_missing"]
    issues = []
    if event.get("pit_status") != PIT_STRICT:
        issues.append("pit_not_strict(%s)" % event.get("pit_status"))
    if not str(event.get("input_data_snapshot_id") or "").strip():
        issues.append("input_data_snapshot_missing")
    if not str(event.get("feature_snapshot_id") or "").strip():
        issues.append("feature_snapshot_missing")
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
