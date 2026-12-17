"""增量13.3 预测事件（prediction_events）：P0-01/P0-02 服务器端证据校验。

在 13.2 基础上强化：
- 事件可携带**服务器端真实预测分布** ``pred_distribution_json``（由真实推理产出，决策 API 只能用它，
  不接受客户端手改的 P10/P50/P90）。
- 新增 ``resolve_vendor_evidence(event)``：从**服务器持久化证据表**核验输入/特征快照存在且绑定、
  source_record_id/data_snapshot 能查到真实且已验证的证据记录（本地采集证据或 vendor_vintage_evidence）。
- ``validate_event_for_formal(event, expected, require_vendor_evidence, require_distribution)``：
  重新计算 PIT（不信字符串）+ 快照存在性/绑定 + 供应商证据核验 + 分布存在性 + 时间序。
- 仍不允许调用方指定最终 pit_status；本地 hash 不可升级 strict。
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

PIT_STRICT = _ss.STRICT_PIT_PASS
PIT_FORWARD = _ss.FORWARD_OBSERVED
PIT_HISTORICAL = _ss.HISTORICAL_NON_PIT
PIT_UNKNOWN = _ss.UNKNOWN
PIT_BLOCKED = _ss.BLOCKED

_EVENT_COLS = [
    "prediction_event_id", "prediction_snapshot_id", "symbol", "horizon",
    "input_data_snapshot_id", "feature_snapshot_id", "feature_available_at",
    "prediction_started_at", "prediction_completed_at", "model_name", "model_version",
    "feature_version", "calibration_version", "prediction_cutoff", "prediction_status",
    "pit_status", "claimed_pit_status", "pit_evidence_ref", "pit_evidence_json",
    "vendor", "source_record_id", "pred_distribution_json", "data_fetched_at",
    "vendor_published_at", "first_observed_at", "data_as_of", "created_at",
]

_ADDED_COLS = {"claimed_pit_status": "TEXT", "pit_evidence_json": "TEXT",
               "vendor": "TEXT", "source_record_id": "TEXT", "pred_distribution_json": "TEXT"}


class PredictionEventError(ValueError):
    pass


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
                vendor TEXT, source_record_id TEXT, pred_distribution_json TEXT, data_fetched_at TEXT,
                vendor_published_at TEXT, first_observed_at TEXT, data_as_of TEXT, created_at REAL)""")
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
    base = _ss.classify_pit(data_as_of, first_observed_at,
                            vendor_published_at=vendor_published_at, fetched_at=fetched_at,
                            prediction_cutoff=prediction_cutoff,
                            feature_available_at=feature_available_at,
                            local_evidence_verified=local_hash_verified)
    if base == PIT_STRICT and not has_trusted_publish_time:
        return PIT_FORWARD
    return base


def compute_pit_status(pit_evidence: dict) -> str:
    """唯一可信 PIT 判定入口（调用方不得自行指定最终状态）。"""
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
                            vendor=None, pred_distribution=None) -> dict:
    """校验并落库一条预测事件。pit_status 由 compute_pit_status 计算；pred_distribution 由真实推理产出。"""
    st = _aware(prediction_started_at); ct = _aware(prediction_completed_at); fa = _aware(feature_available_at)
    if st is None:
        raise PredictionEventError("prediction_started_at 必填且须可解析")
    if ct is None:
        raise PredictionEventError("prediction_completed_at 必填且须可解析")
    if fa is None:
        raise PredictionEventError("feature_available_at 必填且须可解析")
    if fa > st:
        raise PredictionEventError("feature_available_at 晚于 prediction_started_at")
    if ct < st:
        raise PredictionEventError("prediction_completed_at 早于 prediction_started_at")
    if not str(input_data_snapshot_id or "").strip():
        raise PredictionEventError("input_data_snapshot_id 必填")
    if not str(feature_snapshot_id or "").strip():
        raise PredictionEventError("feature_snapshot_id 必填")
    if not str(model_version or "").strip():
        raise PredictionEventError("model_version 必填")

    ev = dict(pit_evidence or {})
    for k, v in (("data_as_of", data_as_of), ("first_observed_at", first_observed_at),
                 ("vendor_published_at", vendor_published_at), ("fetched_at", data_fetched_at),
                 ("prediction_cutoff", prediction_cutoff), ("feature_available_at", fa.isoformat()),
                 ("source_record_id", source_record_id), ("trusted_publish_time", trusted_publish_time),
                 ("local_hash_verified", local_hash_verified), ("vendor", vendor)):
        if v is not None:
            ev[k] = v
    pit_status = compute_pit_status(ev)

    rec = {
        "prediction_event_id": "pe-" + uuid.uuid4().hex[:16],
        "prediction_snapshot_id": prediction_snapshot_id,
        "symbol": str(symbol), "horizon": str(horizon),
        "input_data_snapshot_id": str(input_data_snapshot_id),
        "feature_snapshot_id": str(feature_snapshot_id),
        "feature_available_at": fa.isoformat(),
        "prediction_started_at": st.isoformat(), "prediction_completed_at": ct.isoformat(),
        "model_name": model_name, "model_version": model_version,
        "feature_version": feature_version, "calibration_version": calibration_version,
        "prediction_cutoff": (prediction_cutoff or None), "prediction_status": prediction_status,
        "pit_status": pit_status, "claimed_pit_status": claimed_pit_status,
        "pit_evidence_ref": ev.get("source_record_id"),
        "pit_evidence_json": json.dumps(ev, ensure_ascii=False, default=str),
        "vendor": ev.get("vendor"), "source_record_id": ev.get("source_record_id"),
        "pred_distribution_json": (json.dumps(pred_distribution, ensure_ascii=False, default=str)
                                   if pred_distribution is not None else None),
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


def get_event_distribution(event):
    """返回事件携带的服务器端预测分布 {high/low/close:{p10..p90}} 或 None。"""
    raw = (event or {}).get("pred_distribution_json")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _evidence_of(event):
    raw = event.get("pit_evidence_json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "data_as_of": event.get("data_as_of"), "first_observed_at": event.get("first_observed_at"),
        "vendor_published_at": event.get("vendor_published_at"), "fetched_at": event.get("data_fetched_at"),
        "prediction_cutoff": event.get("prediction_cutoff"),
        "feature_available_at": event.get("feature_available_at"),
        "trusted_publish_time": False, "source_record_id": event.get("source_record_id"),
        "vendor": event.get("vendor"),
    }


def resolve_vendor_evidence(event):
    """P0-02：严格核验真实供应商/本地证据（状态/verified_at/哈希/来源/快照绑定，且必须是事件声明的确切证据）。

    禁止只因同 symbol/快照存在另一条有效记录就接受事件声明的 source_record_id。
    """
    from . import phase1_store as ps
    issues = []
    ds_id = event.get("input_data_snapshot_id")
    fid = event.get("feature_snapshot_id")
    src = event.get("source_record_id")
    sym = event.get("symbol")
    cutoff = _aware(event.get("prediction_cutoff"))
    ref = None
    dsm = ps.get_data_snapshot(ds_id) if ds_id else None
    if not dsm:
        issues.append("input_data_snapshot_not_found(%s)" % ds_id)
    dsm_hash = (dsm or {}).get("content_hash")
    fs = ps.get_feature_snapshot(fid) if fid else None
    if not fs:
        issues.append("feature_snapshot_not_found(%s)" % fid)
    elif str(fs.get("source_data_snapshot_id") or "") != str(ds_id or ""):
        issues.append("feature_snapshot_source_mismatch")
    if not src:
        issues.append("source_record_id_missing")
        return False, issues, ref
    lce = ps.get_local_capture_evidence(evidence_id=src)
    if lce:
        if str(lce.get("data_snapshot_id") or "") != str(ds_id or ""):
            issues.append("local_capture_snapshot_mismatch")
        if str(lce.get("symbol") or "") != str(sym or ""):
            issues.append("local_capture_symbol_mismatch")
        try:
            vr = ps.verify_local_capture_evidence(src)
        except Exception as e:  # noqa
            vr = {"ok": False, "reasons": ["verify_error:%s" % type(e).__name__]}
        if not vr.get("ok"):
            issues.append("local_capture_evidence_unverified")
        lce_hash = lce.get("content_hash")
        if not lce_hash or (dsm_hash and lce_hash != dsm_hash):
            issues.append("local_capture_hash_mismatch")
        if str(lce.get("verification_status") or "").lower() != "verified":
            issues.append("local_capture_status_not_verified(%s)" % lce.get("verification_status"))
        ref = {"evidence_type": "local_capture", "evidence_id": src,
               "verified": bool(vr.get("ok")), "content_hash": lce_hash}
        return (len(issues) == 0), issues, ref
    vv = ps.get_vendor_vintage_evidence(event.get("vendor"), "ohlcv", sym, src)
    if not vv:
        issues.append("vendor_evidence_record_not_found(source_record_id=%s)" % src)
        return False, issues, ref
    if str(vv.get("verification_status") or "").lower() != "verified":
        issues.append("vendor_evidence_status_not_verified(%s)" % vv.get("verification_status"))
    if not vv.get("verified_at"):
        issues.append("vendor_evidence_verified_at_missing")
    if str(vv.get("provider") or "") != str(event.get("vendor") or ""):
        issues.append("vendor_provider_mismatch")
    if str(vv.get("dataset") or "") != "ohlcv":
        issues.append("vendor_dataset_mismatch")
    if str(vv.get("symbol") or "") != str(sym or ""):
        issues.append("vendor_symbol_mismatch")
    if str(vv.get("data_vintage_id") or "") != str(src):
        issues.append("vendor_data_vintage_id_mismatch")
    vhash = vv.get("content_hash")
    if not vhash:
        issues.append("vendor_content_hash_missing")
    elif dsm_hash and vhash != dsm_hash:
        issues.append("vendor_content_hash_mismatch")
    vp = _aware(vv.get("vendor_published_at"))
    if vp is None:
        issues.append("vendor_published_at_missing")
    elif cutoff is not None and vp > cutoff:
        issues.append("vendor_published_after_cutoff")
    ref = {"evidence_type": "vendor_vintage", "evidence_id": src,
           "verified": str(vv.get("verification_status") or "").lower() == "verified",
           "content_hash": vhash, "vendor_published_at": vv.get("vendor_published_at")}
    return (len(issues) == 0), issues, ref


def _db_strict_pit(event):
    """P0-01：从 DB 持久化证据重算「严格 PIT」，返回 (ok, issues, meta)。

    严格 PIT 必要条件（缺一即不通过，绝不从事件 JSON 自报字段取信）：
      1) input_data_snapshot / feature_snapshot 在 DB 存在，且 feature 绑定该 data snapshot；
      2) source_record_id 指向一条 vendor_vintage_evidence（不是 local_capture）记录；
      3) 该证据 verified、verified_at 非空、provider/symbol/dataset 与事件一致、
         content_hash 与 data snapshot 的 content_hash 一致；
      4) 该证据 vendor_published_at 不晚于 prediction_cutoff；
      5) 用 DB 的 vendor_published_at 重新做时间分类必须为 strict_pit_pass。
    local_capture 证据单独永不升级为 strict（至多 forward_observed）。
    """
    from . import phase1_store as ps
    issues = []
    dsid = event.get("input_data_snapshot_id")
    fid = event.get("feature_snapshot_id")
    src = event.get("source_record_id")
    sym = event.get("symbol")
    vendor = event.get("vendor")
    dsm = ps.get_data_snapshot(dsid) if dsid else None
    if not dsm:
        issues.append("data_snapshot_not_found(%s)" % dsid)
    fs = ps.get_feature_snapshot(fid) if fid else None
    if not fs:
        issues.append("feature_snapshot_not_found(%s)" % fid)
    elif str(fs.get("source_data_snapshot_id") or "") != str(dsid or ""):
        issues.append("feature_snapshot_source_mismatch")
    if not src:
        issues.append("source_record_id_missing")
        return False, issues, {}
    vv = ps.get_vendor_vintage_evidence(vendor, "ohlcv", sym, src) if vendor else None
    if not vv:
        lce = ps.get_local_capture_evidence(evidence_id=src)
        if lce:
            issues.append("only_local_capture_evidence_no_vendor_publish_time")
        else:
            issues.append("vendor_vintage_evidence_not_found(source_record_id=%s)" % src)
        return False, issues, {}
    if str(vv.get("verification_status") or "").lower() != "verified":
        issues.append("vendor_evidence_not_verified(%s)" % vv.get("verification_status"))
    if not vv.get("verified_at"):
        issues.append("vendor_verified_at_missing")
    if str(vv.get("provider") or "") != str(vendor or ""):
        issues.append("vendor_provider_mismatch")
    if str(vv.get("symbol") or "") != str(sym or ""):
        issues.append("vendor_symbol_mismatch")
    if str(vv.get("dataset") or "") != "ohlcv":
        issues.append("vendor_dataset_mismatch")
    dsm_hash = (dsm or {}).get("content_hash")
    vhash = vv.get("content_hash")
    if not vhash:
        issues.append("vendor_content_hash_missing")
    elif dsm_hash and str(vhash) != str(dsm_hash):
        issues.append("vendor_content_hash_mismatch")
    vpub_raw = vv.get("vendor_published_at")
    vpub = _aware(vpub_raw)
    cutoff = _aware(event.get("prediction_cutoff"))
    if vpub is None:
        issues.append("vendor_published_at_missing")
    elif cutoff is not None and vpub > cutoff:
        issues.append("vendor_published_after_cutoff")
    if vpub is not None:
        reclass = classify_pit_status(
            data_as_of=event.get("data_as_of"), first_observed_at=event.get("first_observed_at"),
            vendor_published_at=vpub_raw, fetched_at=event.get("data_fetched_at"),
            prediction_cutoff=event.get("prediction_cutoff"),
            feature_available_at=event.get("feature_available_at"),
            has_trusted_publish_time=True, local_hash_verified=None)
        if reclass != PIT_STRICT:
            issues.append("pit_reclassify_not_strict(%s)" % reclass)
    ok = (len(issues) == 0)
    meta = {"evidence_type": "vendor_vintage", "data_vintage_id": src,
            "vendor_published_at": vpub_raw, "evidence_ok": ok}
    return ok, issues, meta


def validate_event_for_formal(event, expected=None, require_vendor_evidence=False,
                              require_distribution=False, require_db_strict_pit=False) -> tuple:
    """正式验证：重算 PIT + 快照/绑定/时间 + (可选)供应商证据核验 + (可选)分布存在。返回 (ok, issues)。"""
    if not event:
        return False, ["prediction_event_missing"]
    issues = []
    if require_db_strict_pit:
        # P0-01：严格 PIT 只能由 DB 中持久化、已验证的 vendor vintage 证据重算，
        # 绝不信任事件 JSON 自报的 trusted_publish_time / verified / 本地 hash。
        _db_ok, _db_issues, _db_meta = _db_strict_pit(event)
        if not _db_ok:
            issues.append("pit_not_strict_from_db(%s)" % ",".join(_db_issues))
    else:
        recomputed = compute_pit_status(_evidence_of(event))
        if recomputed != PIT_STRICT:
            issues.append("pit_not_strict_recomputed(%s)" % recomputed)
    if not str(event.get("input_data_snapshot_id") or "").strip():
        issues.append("input_data_snapshot_missing")
    if not str(event.get("feature_snapshot_id") or "").strip():
        issues.append("feature_snapshot_missing")
    if expected:
        for k in ("symbol", "horizon", "model_name", "model_version", "feature_version",
                  "calibration_version", "input_data_snapshot_id", "feature_snapshot_id",
                  "prediction_snapshot_id"):
            exp = expected.get(k)
            if exp is not None and str(exp) != str(event.get(k) or ""):
                issues.append("%s_mismatch(event=%s,expected=%s)" % (k, event.get(k), exp))
    fa = _aware(event.get("feature_available_at")); st = _aware(event.get("prediction_started_at"))
    ct = _aware(event.get("prediction_completed_at"))
    if fa is None or st is None or ct is None:
        issues.append("time_fields_incomplete")
    else:
        if fa > st:
            issues.append("feature_after_start")
        if ct < st:
            issues.append("complete_before_start")
    # 时间关系：vendor_published_at / data_fetched_at 不晚于 prediction_cutoff（若有）
    cutoff = _aware(event.get("prediction_cutoff"))
    if cutoff is not None:
        for fld in ("vendor_published_at", "data_fetched_at", "feature_available_at"):
            t = _aware(event.get(fld))
            if t is not None and t > cutoff:
                issues.append("%s_after_cutoff" % fld)
    if require_distribution and not get_event_distribution(event):
        issues.append("pred_distribution_missing_on_event")
    if require_vendor_evidence:
        ok_ev, ev_issues, _ref = resolve_vendor_evidence(event)
        if not ok_ev:
            issues.extend(ev_issues)
    return (len(issues) == 0), issues
