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

# 增量15 §四：事件用途分级（禁止把历史回看伪装成生产预测）
USAGE_STRICT = "STRICT_PRODUCTION"
USAGE_FORWARD = "FORWARD_OBSERVED"
USAGE_HISTORICAL = "HISTORICAL_REPLAY"


def _usage_of(pit_status):
    if pit_status == PIT_STRICT:
        return USAGE_STRICT
    if pit_status == PIT_FORWARD:
        return USAGE_FORWARD
    return USAGE_HISTORICAL


# 增量15.1 §P0-02：模型身份类型（统计算法 vs 持久化制品）
IDENTITY_STATISTICAL = "STATISTICAL_ALGORITHM"
IDENTITY_ARTIFACT = "PERSISTED_MODEL_ARTIFACT"


def _identity_type(model_name, explicit=None):
    if explicit:
        return str(explicit)
    if str(model_name) in ("statistical_mc", "atr_baseline", "naive"):
        return IDENTITY_STATISTICAL
    return IDENTITY_ARTIFACT

_EVENT_COLS = [
    "prediction_event_id", "prediction_snapshot_id", "symbol", "horizon",
    "input_data_snapshot_id", "feature_snapshot_id", "feature_available_at",
    "prediction_started_at", "prediction_completed_at", "model_name", "model_version",
    "feature_version", "calibration_version", "prediction_cutoff", "prediction_status",
    "pit_status", "claimed_pit_status", "pit_evidence_ref", "pit_evidence_json",
    "vendor", "source_record_id", "pred_distribution_json", "data_fetched_at",
    "vendor_published_at", "first_observed_at", "data_as_of", "created_at",
    "model_artifact_id", "usage_purpose", "path_distribution_json", "algo_metadata_json", "model_identity_type",
]

_ADDED_COLS = {"claimed_pit_status": "TEXT", "pit_evidence_json": "TEXT",
               "vendor": "TEXT", "source_record_id": "TEXT", "pred_distribution_json": "TEXT",
               "model_artifact_id": "TEXT", "usage_purpose": "TEXT",
               "path_distribution_json": "TEXT", "algo_metadata_json": "TEXT",
               "model_identity_type": "TEXT"}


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
            try:
                c.execute("UPDATE prediction_events SET usage_purpose = CASE "
                          "WHEN pit_status='strict_pit_pass' THEN 'STRICT_PRODUCTION' "
                          "WHEN pit_status='forward_observed' THEN 'FORWARD_OBSERVED' "
                          "ELSE 'HISTORICAL_REPLAY' END WHERE IFNULL(usage_purpose,'')=''")
            except Exception:
                pass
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
                            vendor=None, pred_distribution=None, model_artifact_id=None,
                            path_distribution=None, algo_metadata=None, model_identity_type=None) -> dict:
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
    # 13.9g P1-02：写入前统一执行制品身份解析（无论是否传入 model_artifact_id）
    # 真实的持久化 ML 模型必须绑定可唯一解析的 production 制品；计算型/统计基线模型无持久制品，不强制绑定。
    from .models import artifact_registry as _ar
    _REQUIRED_ARTIFACT_MODELS = {"lightgbm", "xgboost"}
    _ev_ident = {"model_name": model_name, "model_version": model_version,
                 "feature_version": feature_version}
    if model_artifact_id:
        _art = _ar.get_artifact(model_artifact_id)
        if not _art:
            raise PredictionEventError("model_artifact_id 未在制品注册表登记")
        _res = _ar.resolve_and_validate_event_artifact(
            dict(_ev_ident, model_artifact_id=model_artifact_id),
            model_name=model_name, model_version=model_version, feature_version=feature_version)
        if _res.get("status") != "OK":
            raise PredictionEventError("model_artifact_id 身份校验失败(%s)" % _res.get("reason"))
    else:
        _res = _ar.resolve_and_validate_event_artifact(
            dict(_ev_ident), model_name=model_name, model_version=model_version,
            feature_version=feature_version)
        if _res.get("status") == "OK":
            model_artifact_id = _res["artifact_id"]      # 13.9g P1-02：唯一解析成功→自动绑定
        elif model_name in _REQUIRED_ARTIFACT_MODELS:
            raise PredictionEventError("事件制品身份无法唯一解析(%s)，拒绝写入" % _res.get("status"))
        else:
            model_artifact_id = None                     # 计算型模型：无持久制品，不强绑

    ev = dict(pit_evidence or {})
    for k, v in (("data_as_of", data_as_of), ("first_observed_at", first_observed_at),
                 ("vendor_published_at", vendor_published_at), ("fetched_at", data_fetched_at),
                 ("prediction_cutoff", prediction_cutoff), ("feature_available_at", fa.isoformat()),
                 ("source_record_id", source_record_id), ("trusted_publish_time", trusted_publish_time),
                 ("local_hash_verified", local_hash_verified), ("vendor", vendor)):
        if v is not None:
            ev[k] = v
    pit_status = compute_pit_status(ev)
    usage_purpose = _usage_of(pit_status)

    rec = {
        "prediction_event_id": "pe-" + uuid.uuid4().hex[:16],
        "prediction_snapshot_id": prediction_snapshot_id,
        "symbol": str(symbol), "horizon": str(horizon),
        "input_data_snapshot_id": str(input_data_snapshot_id),
        "feature_snapshot_id": str(feature_snapshot_id),
        "feature_available_at": fa.isoformat(),
        "prediction_started_at": st.isoformat(), "prediction_completed_at": ct.isoformat(),
        "model_name": model_name, "model_version": model_version, "model_artifact_id": model_artifact_id,
        "feature_version": feature_version, "calibration_version": calibration_version,
        "prediction_cutoff": (prediction_cutoff or None), "prediction_status": prediction_status,
        "pit_status": pit_status, "claimed_pit_status": claimed_pit_status,
        "usage_purpose": usage_purpose,
        "model_identity_type": _identity_type(model_name, model_identity_type),
        "path_distribution_json": (json.dumps(path_distribution, ensure_ascii=False, default=str)
                                   if path_distribution is not None else None),
        "algo_metadata_json": (json.dumps(algo_metadata, ensure_ascii=False, default=str)
                               if algo_metadata is not None else None),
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


# ===== 增量13.6：证据模式（STRICT_PIT / LIVE_OBSERVED / NONE）与 P0-01 加固 =====
EVIDENCE_STRICT = "STRICT_PIT"
EVIDENCE_LIVE = "LIVE_OBSERVED"
EVIDENCE_NONE = "NONE"


def _db_iso(x):
    """把 DB 里的时间值（可能是 epoch 秒 float 或 ISO 字符串）规范化为 Asia/Shanghai ISO；不可解析返回 None。"""
    import datetime as _dt
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        try:
            from zoneinfo import ZoneInfo
            return _dt.datetime.fromtimestamp(float(x), tz=ZoneInfo("Asia/Shanghai")).isoformat()
        except Exception:
            return None
    return x if isinstance(x, str) else None


def _db_strict_pit(event):
    """P0-01（13.6 加固）：从 DB 持久化证据重算「严格 PIT」，返回 (ok, issues, meta)。

    所有时间字段一律优先从 DB 记录读取，不信任事件 JSON 自报：
      data_as_of ← data_snapshot_metadata.data_asof（缺失才回退事件）；
      fetched_at ← data_snapshot_metadata.fetched_at；feature_available_at ← feature_snapshots.computed_at/available_at；
      vendor_published_at ← vendor_vintage_evidence.vendor_published_at。
    必要条件（缺一即拒绝）：
      1) data/feature snapshot 存在；symbol 与事件一致；feature 绑定同一 data snapshot；
      2) data snapshot content_hash 非空；
      3) source_record_id 指向 verified 的 vendor_vintage_evidence（非 local_capture）；
      4) 证据 verified、verified_at 非空、provider/dataset/symbol 与事件一致；
      5) 证据 content_hash 非空且与 data snapshot **完全一致**（任一方为空即拒绝，不跳过比较）；
      6) vendor_published_at <= prediction_cutoff；
      7) 用 DB 时间字段重做时间分类必须为 strict_pit_pass。
    local_capture 证据单独永不升级为 strict（至多 LIVE_OBSERVED）。
    """
    from . import phase1_store as ps
    issues = []
    dsid = event.get("input_data_snapshot_id"); fid = event.get("feature_snapshot_id")
    src = event.get("source_record_id"); sym = event.get("symbol"); vendor = event.get("vendor")
    if not dsid or not fid:
        issues.append("snapshot_ids_missing")
        return False, issues, {}
    dsm = ps.get_data_snapshot(dsid)
    if not dsm:
        issues.append("data_snapshot_not_found(%s)" % dsid)
        return False, issues, {}
    if str(dsm.get("symbol") or "") != str(sym or ""):
        issues.append("data_snapshot_symbol_mismatch")
    dsm_hash = dsm.get("content_hash")
    if not dsm_hash:
        issues.append("data_snapshot_content_hash_missing")
    fs = ps.get_feature_snapshot(fid)
    if not fs:
        issues.append("feature_snapshot_not_found(%s)" % fid)
    else:
        if str(fs.get("symbol") or "") != str(sym or ""):
            issues.append("feature_snapshot_symbol_mismatch")
        if str(fs.get("source_data_snapshot_id") or "") != str(dsid):
            issues.append("feature_snapshot_source_mismatch")
    if not src:
        issues.append("source_record_id_missing")
        return False, issues, {}
    vv = ps.get_vendor_vintage_evidence(vendor, "ohlcv", sym, src) if vendor else None
    if not vv:
        lce = ps.get_local_capture_evidence(evidence_id=src)
        issues.append("only_local_capture_evidence_no_vendor_publish_time" if lce
                      else "vendor_vintage_evidence_not_found(source_record_id=%s)" % src)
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
    vhash = vv.get("content_hash")
    if not vhash:
        issues.append("vendor_content_hash_missing")
    elif not dsm_hash or str(vhash) != str(dsm_hash):
        # 任一方缺失或不等 → 拒绝（不因 dsm_hash 为空而跳过比较）
        issues.append("vendor_content_hash_mismatch")
    vpub_raw = vv.get("vendor_published_at")
    vpub = _aware(vpub_raw)
    cutoff = _aware(event.get("prediction_cutoff"))
    if vpub is None:
        issues.append("vendor_published_at_missing")
    elif cutoff is not None and vpub > cutoff:
        issues.append("vendor_published_after_cutoff")
    # 时间字段优先取 DB
    db_data_as_of = dsm.get("data_asof") or event.get("data_as_of")
    db_fetched_at = _db_iso(dsm.get("fetched_at")) or event.get("data_fetched_at")
    db_feat_avail = _db_iso((fs or {}).get("computed_at") or (fs or {}).get("available_at")) \
        or event.get("feature_available_at")
    if vpub is not None:
        reclass = classify_pit_status(
            data_as_of=db_data_as_of, first_observed_at=event.get("first_observed_at"),
            vendor_published_at=vpub_raw, fetched_at=db_fetched_at,
            prediction_cutoff=event.get("prediction_cutoff"),
            feature_available_at=db_feat_avail,
            has_trusted_publish_time=True, local_hash_verified=None)
        if reclass != PIT_STRICT:
            issues.append("pit_reclassify_not_strict(%s)" % reclass)
    ok = (len(issues) == 0)
    meta = {"evidence_type": "vendor_vintage", "data_vintage_id": src,
            "vendor_published_at": vpub_raw, "data_as_of": db_data_as_of,
            "fetched_at": db_fetched_at, "feature_available_at": db_feat_avail, "evidence_ok": ok}
    return ok, issues, meta


def _live_observed_evidence(event):
    """增量13.6：LIVE_OBSERVED 证据校验（当前运行环境前瞻性分析）。

    要求（缺一即拒绝，且该模式**永不**等同 strict_pit_pass）：
      Data Snapshot / Feature Snapshot 存在；symbol 一致；feature 绑定同一 data snapshot；
      Data content_hash 非空；本地采集证据经 DB 重算 hash 通过且与 Data hash 一致；
      采集时间/特征可用时间不晚于预测开始；数据日期不晚于预测截止；行情未超新鲜度。
    """
    from . import phase1_store as ps
    issues = []
    sym = event.get("symbol"); dsid = event.get("input_data_snapshot_id")
    fid = event.get("feature_snapshot_id"); src = event.get("source_record_id")
    if not dsid or not fid:
        issues.append("snapshot_ids_missing")
        return False, issues, {}
    dsm = ps.get_data_snapshot(dsid)
    if not dsm:
        issues.append("data_snapshot_not_found(%s)" % dsid)
        return False, issues, {}
    if str(dsm.get("symbol") or "") != str(sym or ""):
        issues.append("data_snapshot_symbol_mismatch")
    dsm_hash = dsm.get("content_hash")
    if not dsm_hash:
        issues.append("data_snapshot_content_hash_missing")
    fs = ps.get_feature_snapshot(fid)
    if not fs:
        issues.append("feature_snapshot_not_found(%s)" % fid)
    else:
        if str(fs.get("symbol") or "") != str(sym or ""):
            issues.append("feature_snapshot_symbol_mismatch")
        if str(fs.get("source_data_snapshot_id") or "") != str(dsid):
            issues.append("feature_snapshot_source_mismatch")
    lce = ps.get_local_capture_evidence(evidence_id=src) if src else None
    if lce is None:
        try:
            lce = ps.get_local_capture_evidence(symbol=sym, data_snapshot_id=dsid)
        except Exception:
            lce = None
    if not lce:
        issues.append("local_capture_evidence_missing")
    else:
        try:
            vr = ps.verify_local_capture_evidence(lce.get("evidence_id"))
        except Exception as e:  # noqa
            vr = {"ok": False, "reasons": ["verify_error:%s" % type(e).__name__]}
        if not vr.get("ok"):
            issues.append("local_capture_evidence_unverified")
        if str(lce.get("data_snapshot_id") or "") != str(dsid):
            issues.append("local_capture_snapshot_mismatch")
        if str(lce.get("symbol") or "") != str(sym or ""):
            issues.append("local_capture_symbol_mismatch")
        lhash = lce.get("content_hash")
        if not lhash:
            issues.append("local_capture_content_hash_missing")
        elif not dsm_hash or str(lhash) != str(dsm_hash):
            issues.append("local_capture_content_hash_mismatch")
    cutoff = _aware(event.get("prediction_cutoff"))
    started = _aware(event.get("prediction_started_at"))
    db_data_as_of = dsm.get("data_asof")
    db_fetched_at = _db_iso(dsm.get("fetched_at"))
    db_feat_avail = _db_iso((fs or {}).get("computed_at") or (fs or {}).get("available_at"))
    do = _aware(db_data_as_of)
    if do is None:
        issues.append("data_as_of_missing_in_db")
    if cutoff is not None and do is not None:
        if timeutil.to_date_str(do) > timeutil.to_date_str(cutoff):
            issues.append("data_as_of_after_cutoff")
        try:
            delta = (timeutil.to_aware(cutoff) - timeutil.to_aware(do)).days
            max_stale = int(getattr(pconfig, "PREDICTION_MAX_STALE_DAYS", 15))
            if delta > max_stale:
                issues.append("stale_quote(%s>%s)" % (delta, max_stale))
        except Exception:
            pass
    fa = _aware(db_fetched_at)
    if fa is not None and cutoff is not None and fa > cutoff:
        issues.append("fetched_after_cutoff")
    fv = _aware(db_feat_avail)
    if fv is not None and started is not None and fv > started:
        issues.append("feature_available_after_start")
    ok = (len(issues) == 0)
    meta = {"evidence_type": "local_capture", "evidence_id": (lce or {}).get("evidence_id"),
            "data_as_of": db_data_as_of, "fetched_at": db_fetched_at,
            "feature_available_at": db_feat_avail, "mode": EVIDENCE_LIVE, "evidence_ok": ok}
    return ok, issues, meta


def classify_evidence_mode(event):
    """增量13.6：把事件证据归类为 STRICT_PIT / LIVE_OBSERVED / NONE。

    - STRICT_PIT：DB 中真实 vendor vintage 证据链完整（可历史严格回测）。
    - LIVE_OBSERVED：实时采集（local_capture）证据经 DB 重算通过，仅供实时前瞻分析；
      **绝不**等同 strict_pit_pass，不冒充历史严格回测。
    - NONE：两者都不满足。
    """
    ok_s, s_issues, s_meta = _db_strict_pit(event)
    if ok_s:
        return {"mode": EVIDENCE_STRICT, "issues": [], "strict_meta": s_meta,
                "live_meta": None, "strict_blockers": []}
    ok_l, l_issues, l_meta = _live_observed_evidence(event)
    if ok_l:
        return {"mode": EVIDENCE_LIVE, "issues": [], "strict_meta": None,
                "live_meta": l_meta, "strict_blockers": s_issues}
    return {"mode": EVIDENCE_NONE, "issues": s_issues + l_issues,
            "strict_meta": None, "live_meta": None, "strict_blockers": s_issues}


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


# ===== 增量13.6 P0-02：结构化 production_status（PASS/FAIL/UNKNOWN/NOT_APPLICABLE）=====
PS_PASS = "PASS"; PS_FAIL = "FAIL"; PS_UNKNOWN = "UNKNOWN"; PS_NA = "NOT_APPLICABLE"


def build_production_status(obs, prediction_events=None, has_distribution=None, evidence_mode=None,
                            market_input_status=None):
    """把正常预测链的采集/快照/事件/分布/证据状态结构化为逐项 PASS/FAIL/UNKNOWN/NOT_APPLICABLE。

    绝不把 UNKNOWN 当 PASS；缺数据如实标注，便于前端区分「行情缺失/快照失败/模型失败/PIT 不合格/OOS 不足」。
    """
    obs = obs or {}
    d = obs.get("data") or {}
    f = obs.get("feature") or {}
    data_ok = bool(d.get("ok"))
    feat_ok = bool(f.get("ok"))
    ev_list = prediction_events or []
    ev_ok = bool(ev_list) and not any(isinstance(x, dict) and x.get("error") for x in ev_list)
    status = {
        "data_snapshot_status": PS_PASS if data_ok else PS_FAIL,
        "feature_snapshot_status": PS_PASS if feat_ok else PS_FAIL,
        "local_capture_status": (PS_PASS if obs.get("evidence_verified") else (PS_FAIL if data_ok else PS_NA)),
        "vendor_vintage_status": PS_NA,   # 正常前瞻预测链无供应商发布时间证据（strict 需另具）
        "data_as_of": d.get("data_as_of") or PS_UNKNOWN,
        "first_observed_at": d.get("first_observed_at") or PS_UNKNOWN,
        "fetched_at": d.get("fetched_at") or PS_UNKNOWN,
        "feature_available_at": f.get("feature_computed_at") or PS_UNKNOWN,
        "prediction_cutoff": obs.get("prediction_at") or PS_UNKNOWN,
        "pit_qualification": evidence_mode or PS_UNKNOWN,
        "prediction_event_status": (PS_PASS if ev_ok else (PS_FAIL if ev_list else PS_UNKNOWN)),
        "distribution_status": (PS_PASS if has_distribution else (PS_UNKNOWN if has_distribution is None else PS_FAIL)),
        "market_input_status": market_input_status or PS_NA,
        "cost_config_status": PS_NA,
        "trading_rule_status": PS_NA,
    }
    if not data_ok or not feat_ok:
        readiness = "BLOCKED"
    elif evidence_mode == EVIDENCE_STRICT:
        readiness = "HISTORICAL_STRICT"
    elif evidence_mode == EVIDENCE_LIVE:
        readiness = "LIVE_ESTIMATE"
    else:
        readiness = "INSUFFICIENT_EVIDENCE"
    status["decision_readiness"] = readiness
    blocked = [k for k in ("data_snapshot_status", "feature_snapshot_status", "local_capture_status",
                           "prediction_event_status", "distribution_status") if status.get(k) == PS_FAIL]
    status["blocked_reasons"] = blocked
    status["_schema"] = "production_status_v1"
    return status


# ---------------- 增量15.1 P1-01/P0-02：路径/算法元数据/身份 恢复 ----------------
def get_event_path(event):
    """返回事件持久化的持有期路径极值分布（path_max_high/path_min_low），无则 None。"""
    raw = (event or {}).get("path_distribution_json")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def get_event_algo_meta(event):
    """返回事件持久化的算法元数据（algorithm_version/seed/mc_sims/horizon_days/数据快照），无则 None。"""
    raw = (event or {}).get("algo_metadata_json")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def get_event_identity_type(event):
    """返回可信身份类型 STATISTICAL_ALGORITHM / PERSISTED_MODEL_ARTIFACT（兼容旧事件从字段推断）。"""
    e = event or {}
    t = e.get("model_identity_type")
    if t:
        return t
    if str(e.get("model_name")) in ("statistical_mc", "atr_baseline", "naive"):
        return IDENTITY_STATISTICAL
    if e.get("model_artifact_id"):
        return IDENTITY_ARTIFACT
    return None
