"""Phase 1 训练数据集构造器（Gate A + 第四轮 P0-01/P0-02/P1-01）。

本模块是模型训练数据的**唯一正式入口**（repository/loader 层强制）。

第四轮修复：
- P0-01：原始行情快照进入 Strict PIT。逐样本校验 source_data_snapshot 的存在/内容完整/content_hash
  重算一致/symbol·source·adjust·schema·adjust_factor_version 一致/实际可获得时间(fetched_at 或 vendor vintage)
  <= prediction_cutoff；无法证明历史可获得性 → 拒绝。每样本保存 source_data_pit_evidence。
- P0-02：正式训练全量分页读取标签（load_all_labels），校验数量一致、无重复/遗漏；不完整则 dataset_status=incomplete
  且不返回 Strict PIT 合格集；返回 database_label_count/loaded_label_count/eligible/excluded/pagination_count/
  dataset_complete/dataset_status/truncation_detected 审计。
- P1-01：把 calendar_versions_by_id 传入 PIT，按 label.calendar_version_id 取不可变日历记录（旧标签无 id → 证据不足）。
"""
from __future__ import annotations

import hashlib
import json
import re

from . import phase1_store
from . import pit_validation as pv


def _det(parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
                          .encode("utf-8")).hexdigest()[:24]


def _current_calendar_info():
    try:
        from . import trading_calendar as tcal
        return tcal.calendar_info()
    except Exception:
        return None


def _default_feature_version() -> str:
    try:
        from . import feature_snapshot
        return feature_snapshot.feature_schema_version()
    except Exception:
        return "v1"


def _parse_pdv(price_data_version):
    if not price_data_version:
        return None
    parts = str(price_data_version).split("|")
    if len(parts) < 4:
        return None
    token = None
    for p in parts[3:]:
        if p.startswith("content="):
            token = p[len("content="):]
    if not token:
        return None
    return {"asof": parts[0], "source": parts[1], "adjust": parts[2], "token": token}


# ================= 特征快照匹配 =================
def match_snapshot_for_label(label, snapshots, expected_feature_version=None):
    errors = []
    sym = str(label.get("symbol"))
    anchor = str(label.get("anchor_date"))
    sdv = label.get("price_data_version")
    base = [s for s in snapshots
            if str(s.get("symbol")) == sym and str(s.get("anchor_date")) == anchor]
    if not base:
        return None, ["feature_snapshot_anchor_missing"]
    if not sdv:
        return None, ["label_data_version_missing"]
    cand = [s for s in base if str(s.get("source_data_version")) == str(sdv)]
    if not cand:
        return None, ["feature_snapshot_data_version_mismatch"]
    if expected_feature_version is not None:
        cand2 = [s for s in cand if str(s.get("feature_version")) == str(expected_feature_version)]
        if not cand2:
            return None, ["feature_version_not_found(%s)" % expected_feature_version]
        cand = cand2
    else:
        default_fv = _default_feature_version()
        cand2 = [s for s in cand if str(s.get("feature_version")) == str(default_fv)]
        if cand2:
            cand = cand2
        elif len({str(s.get("feature_version")) for s in cand}) > 1:
            versions = ",".join(sorted({str(s.get("feature_version")) for s in cand}))
            return None, ["feature_snapshot_ambiguous(multiple_versions:%s)" % versions]
    if len(cand) > 1:
        return None, ["feature_snapshot_ambiguous(%d)" % len(cand)]
    snap = cand[0]
    if str(snap.get("symbol")) != sym:
        errors.append("snapshot_symbol_mismatch")
    if str(snap.get("anchor_date")) != anchor:
        errors.append("snapshot_anchor_mismatch")
    if str(snap.get("source_data_version")) != str(sdv):
        errors.append("snapshot_source_data_version_mismatch")
    if errors:
        return None, errors
    return snap, []


# ================= 行情快照匹配 =================
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_full_sha256(x) -> bool:
    """P0-03：是否为完整 64 位十六进制 SHA-256。"""
    return bool(x) and isinstance(x, str) and _SHA256_RE.match(x.strip()) is not None


def _verify_data_snapshot(ds, symbol, parsed) -> list:
    errs = []
    if str(ds.get("symbol")) != str(symbol):
        errs.append("source_data_snapshot_symbol_mismatch")
    ch = str(ds.get("content_hash") or "")
    token = str(parsed["token"] or "")
    # P0-03：Strict PIT 必须完整 64 位十六进制 SHA-256，禁止前缀匹配 / 短 hash 兜底
    if not _is_full_sha256(token):
        errs.append("legacy_short_hash_evidence_insufficient")
    elif not _is_full_sha256(ch):
        errs.append("source_data_snapshot_content_hash_not_full_sha256")
    elif ch != token:
        errs.append("source_data_snapshot_content_hash_mismatch")
    if ds.get("source") not in (None, "") and parsed["source"] not in (None, "") \
            and str(ds.get("source")) != str(parsed["source"]):
        errs.append("source_data_snapshot_source_mismatch")
    if ds.get("adjust") not in (None, "") and parsed["adjust"] not in (None, "") \
            and str(ds.get("adjust")) != str(parsed["adjust"]):
        errs.append("source_data_snapshot_adjust_mismatch")
    return errs


def match_data_snapshot_for_label(label, data_snapshots):
    sym = str(label.get("symbol"))
    parsed = _parse_pdv(label.get("price_data_version"))
    if not parsed:
        return None, ["label_data_version_missing"]
    token = parsed["token"]
    explicit = label.get("source_data_snapshot_id")
    if explicit:
        cand = [d for d in data_snapshots if str(d.get("snapshot_id")) == str(explicit)]
        if not cand:
            return None, ["source_data_snapshot_not_found"]
        errs = _verify_data_snapshot(cand[0], sym, parsed)
        return (None, errs) if errs else (cand[0], [])
    # P0-03：只允许完整 64 位 SHA-256 精确匹配；短 hash 直接证据不足，绝不做前缀候选
    if not _is_full_sha256(token):
        return None, ["legacy_short_hash_evidence_insufficient"]
    cand = [d for d in data_snapshots
            if str(d.get("symbol")) == sym and str(d.get("content_hash")) == token]
    if not cand:
        return None, ["source_data_snapshot_missing"]
    if len(cand) > 1:
        cand = [d for d in cand if d.get("source") in (None, "") or str(d.get("source")) == str(parsed["source"])]
        cand = [d for d in cand if d.get("adjust") in (None, "") or str(d.get("adjust")) == str(parsed["adjust"])]
    if not cand:
        return None, ["source_data_snapshot_version_mismatch"]
    if len(cand) > 1:
        return None, ["source_data_snapshot_ambiguous(%d)" % len(cand)]
    errs = _verify_data_snapshot(cand[0], sym, parsed)
    return (None, errs) if errs else (cand[0], [])


# ================= P0-01：原始行情快照 PIT =================
def _verify_vendor_vintage(ds, prediction_at, lookup=None) -> dict:
    """增量2 P0-02：Vendor Vintage 真实证据校验（无证据/证据不完整/不匹配 → fail-closed）。"""
    vid = ds.get("data_vintage_id")
    if not vid:
        return {"ok": False, "reasons": ["source_data_fetched_at_missing"], "available_at": None}
    if lookup is not None:
        rec = lookup(ds)
    else:
        provider = ds.get("provider") or ds.get("source") or "unknown"
        dataset = ds.get("dataset") or "ohlcv"
        try:
            rec = phase1_store.get_vendor_vintage_evidence(provider, dataset, ds.get("symbol"), vid)
        except Exception:
            rec = None
    if not rec:
        return {"ok": False, "reasons": ["vendor_vintage_evidence_unavailable"], "available_at": None}
    reasons = []
    if rec.get("verification_status") != "verified":
        reasons.append("vendor_evidence_not_verified")
    if str(rec.get("content_hash")) != str(ds.get("content_hash")):
        reasons.append("vendor_evidence_content_hash_mismatch")
    if rec.get("source") not in (None, "") and ds.get("source") not in (None, "") \
            and str(rec.get("source")) != str(ds.get("source")):
        reasons.append("vendor_evidence_source_mismatch")
    if rec.get("adjust_method") not in (None, "") and ds.get("adjust") not in (None, "") \
            and str(rec.get("adjust_method")) != str(ds.get("adjust")):
        reasons.append("vendor_evidence_adjust_method_mismatch")
    if rec.get("adjust_factor_version") not in (None, "") and ds.get("adjust_factor_version") not in (None, "") \
            and str(rec.get("adjust_factor_version")) != str(ds.get("adjust_factor_version")):
        reasons.append("vendor_evidence_adjust_factor_version_mismatch")
    if rec.get("schema_version") not in (None, "") and ds.get("schema_version") not in (None, "") \
            and str(rec.get("schema_version")) != str(ds.get("schema_version")):
        reasons.append("vendor_evidence_schema_version_mismatch")
    if rec.get("provider") and ds.get("provider") and str(rec.get("provider")) != str(ds.get("provider")):
        reasons.append("vendor_evidence_provider_mismatch")
    if rec.get("dataset") and ds.get("dataset") and str(rec.get("dataset")) != str(ds.get("dataset")):
        reasons.append("vendor_evidence_dataset_mismatch")
    if rec.get("symbol") and ds.get("symbol") and str(rec.get("symbol")) != str(ds.get("symbol")):
        reasons.append("vendor_evidence_symbol_mismatch")
    vp = rec.get("vendor_published_at")
    if pv._is_missing(vp):
        reasons.append("vendor_evidence_published_at_missing")
    else:
        try:
            if pv._to_ts(vp) > pv._to_ts(prediction_at, default_end_of_day=True):
                reasons.append("vendor_evidence_published_after_sample_prediction_at(%s > %s)" % (vp, prediction_at))
        except Exception:
            reasons.append("vendor_evidence_published_at_parse_fail(%s)" % vp)
    return {"ok": len(reasons) == 0, "reasons": reasons,
            "available_at": rec.get("vendor_published_at")}


def _sample_prediction_at(anchor_date, rule="close") -> str:
    """增量2 P0-01：由 anchor_date + 信号生成规则推导每条样本的预测时点（Asia/Shanghai）。

    不使用午夜；收盘信号取 15:00，开盘信号 09:30，或显式 "HH:MM"。返回带 +08:00 的时间串。
    """
    day = str(anchor_date).strip()
    if "T" in day:
        day = day.split("T")[0]
    elif " " in day:
        day = day.split(" ")[0]
    from . import config as _cfg
    r = str(rule or "close").lower()
    if r == "open":
        hhmm = "09:30:00"
    elif ":" in r:
        hhmm = r if r.count(":") == 2 else (r + ":00")
    else:
        # 增量12.2 P0-01：不再固定 15:00；默认信号时刻取配置（默认 15:05，与收盘后采集完成一致）
        hhmm = str(getattr(_cfg, "PREDICTION_SIGNAL_TIME", "15:05:00") or "15:05:00")
    return "%sT%s+08:00" % (day, hhmm)


def _validate_source_data_pit(ds, parsed, prediction_cutoff, verify_content=True, vendor_evidence_lookup=None, prediction_at=None) -> dict:
    """原始行情快照 Strict PIT。返回 {ok, reasons, status, available_at, data_asof, fetched_at}。"""
    reasons = []
    if ds is None:
        return {"ok": False, "reasons": ["source_data_snapshot_missing"], "status": "missing",
                "available_at": None, "data_asof": None, "fetched_at": None}
    fetched_at = ds.get("fetched_at")
    data_asof = ds.get("data_asof")
    ch = ds.get("content_hash")
    avail_at = None
    # P0-01：原始行情可获得时间与「样本预测时点」比较（strict 时用 prediction_at，否则回退 cutoff）
    cmp_cutoff = prediction_at if prediction_at is not None else prediction_cutoff
    if not pv._is_missing(fetched_at):
        avail_at = fetched_at
        try:
            if pv._to_ts(fetched_at) > pv._to_ts(cmp_cutoff, default_end_of_day=True):
                if prediction_at is not None:
                    reasons.append("source_data_fetched_after_sample_prediction_at(fetched=%s > sample_prediction_at=%s)" % (fetched_at, cmp_cutoff))
                else:
                    reasons.append("source_data_fetched_after_cutoff(fetched=%s > cutoff=%s)" % (fetched_at, cmp_cutoff))
        except Exception:
            reasons.append("source_data_fetched_at_parse_fail(%s)" % fetched_at)
    else:
        vr = _verify_vendor_vintage(ds, cmp_cutoff, lookup=vendor_evidence_lookup)
        avail_at = vr.get("available_at")
        reasons.extend(vr["reasons"])
    if ch is None:
        reasons.append("source_data_content_hash_missing")
    if not ds.get("schema_version"):
        reasons.append("source_data_schema_version_missing")
    if not ds.get("adjust_factor_version"):
        reasons.append("source_data_adjust_factor_version_missing")
    if parsed:
        if ds.get("source") not in (None, "") and parsed.get("source") not in (None, "") \
                and str(ds.get("source")) != str(parsed["source"]):
            reasons.append("source_data_source_mismatch")
        if ds.get("adjust") not in (None, "") and parsed.get("adjust") not in (None, "") \
                and str(ds.get("adjust")) != str(parsed["adjust"]):
            reasons.append("source_data_adjust_mismatch")
    # 内容完整 + content_hash 重算一致
    cj = ds.get("content_json")
    if not cj and ds.get("snapshot_id"):
        try:
            meta = phase1_store.get_data_snapshot_content(ds.get("snapshot_id"))
            cj = (meta or {}).get("content_json")
        except Exception:
            cj = None
    if not cj:
        reasons.append("source_data_content_missing")
    elif verify_content:
        try:
            from . import data_versioning as dv
            rec_df = dv.df_from_content_json(cj)
            if dv.content_hash(rec_df) != ch:
                reasons.append("source_data_content_hash_mismatch")
        except Exception:
            reasons.append("source_data_content_hash_verify_failed")
    ok = len(reasons) == 0
    return {"ok": ok, "reasons": reasons, "status": "passed" if ok else "failed",
            "available_at": avail_at, "data_asof": data_asof, "fetched_at": fetched_at}


# ================= 逐样本特征/标签/日历 PIT =================
def _validate_matched_sample(label, snapshot, data_snapshot, prediction_cutoff,
                             expected_feature_version, calendar_info, calendar_versions,
                             calendar_versions_by_id=None, sample_prediction_at=None, training_cutoff=None) -> list:
    errors = []
    # P0-01：特征/日历按 sample_prediction_at 校验；标签成熟按 training_cutoff 校验（未提供则回退原 cutoff）
    feat_cutoff = sample_prediction_at if sample_prediction_at is not None else prediction_cutoff
    label_cutoff = training_cutoff if training_cutoff is not None else prediction_cutoff
    if label.get("label_status") != "mature":
        errors.append("label_not_mature(%s)" % label.get("label_status"))
    if snapshot is not None:
        r = pv.validate_feature_snapshot_pit(snapshot, feat_cutoff)
        if not r["ok"]:
            errors.extend(r["reasons"])
        if expected_feature_version is not None:
            r = pv.validate_feature_version_consistency(snapshot, expected_feature_version)
            if not r["ok"]:
                errors.append("feature_version_mismatch")
        if not snapshot.get("feature_values"):
            errors.append("feature_fields_missing")
    if sample_prediction_at is not None:
        tgt = label.get("target_date")
        if pv._is_missing(tgt):
            errors.append("target_date_missing")
        else:
            try:
                if pv._to_ts(tgt) <= pv._to_ts(sample_prediction_at):
                    errors.append("target_date_not_after_sample_prediction_at(target=%s <= %s)" % (tgt, sample_prediction_at))
            except Exception:
                errors.append("target_date_parse_fail(%s)" % tgt)
    r = pv.validate_label_availability([label], label_cutoff)
    if not r["ok"]:
        errors.extend(r["reasons"])
    r = pv.validate_calendar_authority([label], calendar_versions=calendar_versions,
                                       calendar_info=calendar_info, prediction_cutoff=feat_cutoff,
                                       calendar_versions_by_id=calendar_versions_by_id,
                                       require_calendar_version_id=(calendar_versions_by_id is not None),
                                       require_full_content_identity=(sample_prediction_at is not None))
    if not r["ok"]:
        errors.extend(r["reasons"])
    r = pv.validate_data_version_evidence(label.get("price_data_version"))
    if not r["ok"]:
        errors.append("data_version_evidence_insufficient")
    return errors


def _make_sample(label, snapshot, data_snapshot, prediction_cutoff, errors, sd_pit=None, sample_prediction_at=None, training_cutoff=None, calendar_fetched_at=None) -> dict:
    sym = label.get("symbol"); anchor = label.get("anchor_date"); horizon = label.get("horizon")
    fsid = (snapshot or {}).get("snapshot_id"); lid = label.get("label_id")
    dssid = (data_snapshot or {}).get("snapshot_id"); fv = (snapshot or {}).get("feature_version")
    lv = label.get("calculation_version"); sdv = label.get("price_data_version")
    sid = _det(["sample", sym, anchor, horizon, fsid, lid, dssid, str(prediction_cutoff), fv, sdv])
    sd_pit = sd_pit or {}
    avail_map = ((snapshot or {}).get("feature_quality") or {}).get("per_feature_available_at") or {}
    return {
        "sample_id": sid, "symbol": sym, "anchor_date": anchor, "horizon": horizon,
        "prediction_cutoff": str(prediction_cutoff),
        "sample_prediction_at": sample_prediction_at,
        "training_cutoff": (None if training_cutoff is None else str(training_cutoff)),
        "feature_snapshot_available_at": (snapshot or {}).get("available_at"),
        "per_feature_available_at_evidence": avail_map,
        "calendar_fetched_at": calendar_fetched_at,
        "feature_snapshot_id": fsid, "label_id": lid, "source_data_snapshot_id": dssid,
        "feature_version": fv, "label_version": lv, "source_data_version": sdv,
        "label_status": label.get("label_status"), "target_date": label.get("target_date"),
        "label_available_at": label.get("label_available_at"),
        "calendar_version_id": label.get("calendar_version_id"),
        # P0-01 原始行情 PIT 证据
        "source_data_fetched_at": (data_snapshot or {}).get("fetched_at"),
        "source_data_asof": (data_snapshot or {}).get("data_asof"),
        "source_data_available_at": sd_pit.get("available_at"),
        "source_data_pit_status": sd_pit.get("status", "unknown"),
        "source_data_pit_evidence": sd_pit,
        "pit_validation_status": "passed" if not errors else "failed",
        "validation_errors": list(errors),
        "pit_evidence": {
            "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
            "snapshot_available_at": (snapshot or {}).get("available_at"),
            "label_available_at": label.get("label_available_at"),
            "feature_available_evidence_count": len(avail_map),
            "feature_value_count": len((snapshot or {}).get("feature_values") or {}),
            "calendar_version": label.get("trading_calendar_version"),
            "calendar_version_id": label.get("calendar_version_id"),
            "feature_snapshot_id": fsid,
            "source_data_snapshot_id": dssid,
            "source_data_version": sdv,
        },
    }


def _summarize(samples, excluded, input_count):
    by_reason, by_horizon, by_data_version = {}, {}, {}
    for e in excluded:
        for r in e["validation_errors"]:
            key = r.split("(")[0]
            by_reason[key] = by_reason.get(key, 0) + 1
    for s in samples:
        by_horizon[s["horizon"]] = by_horizon.get(s["horizon"], 0) + 1
        by_data_version[s["source_data_version"]] = by_data_version.get(s["source_data_version"], 0) + 1
    return {"total": input_count, "eligible": len(samples), "excluded": len(excluded),
            "excluded_by_reason": by_reason, "by_horizon": by_horizon, "by_data_version": by_data_version}


def build_training_samples_matched(labels, snapshots, data_snapshots, *, prediction_cutoff,
                                    horizon=None, expected_feature_version=None,
                                    calendar_info=None, calendar_versions=None,
                                    calendar_versions_by_id=None, source_data_verify_content=True,
                                    source_data_check=True, vendor_evidence_lookup=None,
                                    training_cutoff=None, signal_time_rule="close") -> dict:
    """逐样本匹配 + 强制 PIT（含原始行情快照 PIT）。prediction_cutoff 缺失直接拒绝。"""
    if prediction_cutoff is None or (isinstance(prediction_cutoff, str) and prediction_cutoff.strip() == ""):
        raise ValueError("prediction_cutoff 不能为空：正式训练必须提供训练截止时点")
    cand = list(labels or [])
    if horizon is not None:
        cand = [l for l in cand if str(l.get("horizon")).upper() == str(horizon).upper()]
    strict = training_cutoff is not None
    samples, excluded = [], []
    for l in cand:
        snap, s_err = match_snapshot_for_label(l, snapshots, expected_feature_version)
        ds, d_err = match_data_snapshot_for_label(l, data_snapshots)
        parsed = _parse_pdv(l.get("price_data_version"))
        sp_at = _sample_prediction_at(l.get("anchor_date"), signal_time_rule) if strict else None
        if source_data_check:
            sd_pit = _validate_source_data_pit(ds, parsed, prediction_cutoff, verify_content=source_data_verify_content,
                                               vendor_evidence_lookup=vendor_evidence_lookup, prediction_at=sp_at)
        else:
            sd_pit = {"ok": True, "reasons": [], "status": "skipped",
                      "available_at": (ds or {}).get("fetched_at"), "data_asof": (ds or {}).get("data_asof"),
                      "fetched_at": (ds or {}).get("fetched_at")}
        errors = list(s_err) + list(d_err)
        if snap is not None and ds is not None:
            errors += _validate_matched_sample(l, snap, ds, prediction_cutoff, expected_feature_version,
                                               calendar_info, calendar_versions, calendar_versions_by_id,
                                               sample_prediction_at=sp_at, training_cutoff=training_cutoff)
        for r in sd_pit["reasons"]:
            if r not in errors:
                errors.append(r)
        cal_fa = None
        if calendar_versions_by_id and l.get("calendar_version_id"):
            _rec = calendar_versions_by_id.get(str(l.get("calendar_version_id")))
            if _rec:
                cal_fa = _rec.get("fetched_at")
        sample = _make_sample(l, snap, ds, prediction_cutoff, errors, sd_pit,
                              sample_prediction_at=sp_at, training_cutoff=training_cutoff, calendar_fetched_at=cal_fa)
        (samples if not errors else excluded).append(sample)
    return {
        "ok": len(samples) > 0 and len(excluded) == 0,
        "prediction_cutoff": str(prediction_cutoff), "horizon": horizon,
        "expected_feature_version": expected_feature_version,
        "samples": samples, "excluded_samples": excluded, "summary": _summarize(samples, excluded, len(cand)),
        "sample_count": len(samples), "excluded_count": len(excluded), "input_count": len(cand),
        "pit_mode": "strict_point_in_time" if strict else "legacy_single_cutoff",
        "training_cutoff": (None if training_cutoff is None else str(training_cutoff)),
        "strict_pit_eligible": bool(strict),
    }


def build_training_dataset_from_store(symbol, *, prediction_cutoff, horizon=None,
                                      expected_feature_version=None, training_cutoff=None,
                                      signal_time_rule="close") -> dict:
    """正式训练唯一入口（repository 层强制）：全量分页读取标签，禁止静默截断（P0-02）。"""
    if prediction_cutoff is None or (isinstance(prediction_cutoff, str) and prediction_cutoff.strip() == ""):
        raise ValueError("prediction_cutoff 不能为空：正式训练必须提供训练截止时点")
    load = phase1_store.load_all_labels(symbol=symbol)
    audit = {"database_label_count": load.get("database_label_count"),
             "loaded_label_count": load.get("loaded_label_count"),
             "pagination_count": load.get("pagination_count"),
             "dataset_complete": load.get("dataset_complete"),
             "dataset_status": load.get("dataset_status"),
             "truncation_detected": load.get("truncation_detected")}
    if not load.get("dataset_complete"):
        return {"ok": False, "dataset_complete": False, "dataset_status": load.get("dataset_status"),
                "samples": [], "excluded_samples": [],
                "summary": {"total": load.get("loaded_label_count", 0), "eligible": 0, "excluded": 0,
                            "excluded_by_reason": {}, "by_horizon": {}, "by_data_version": {}},
                "sample_count": 0, "excluded_count": 0, "input_count": load.get("loaded_label_count", 0),
                "eligible_sample_count": 0, "excluded_sample_count": 0,
                "trainable": False, "strict_pit_eligible": False,
                "reason": "dataset_incomplete", **audit}
    labels = load["labels"]
    snapshots = phase1_store.list_all_feature_snapshots(symbol=symbol)
    data_snapshots = phase1_store.list_all_data_snapshots(symbol=symbol)
    cal_info = _current_calendar_info()
    cal_versions = phase1_store.calendar_versions_map()
    try:
        cal_by_id = phase1_store.calendar_versions_by_id()
    except Exception:
        cal_by_id = {}
    res = build_training_samples_matched(
        labels, snapshots, data_snapshots, prediction_cutoff=prediction_cutoff, horizon=horizon,
        expected_feature_version=expected_feature_version, calendar_info=cal_info,
        calendar_versions=cal_versions, calendar_versions_by_id=cal_by_id, source_data_verify_content=True,
        training_cutoff=training_cutoff, signal_time_rule=signal_time_rule)
    res.update(audit)
    res["dataset_complete"] = True
    res["dataset_status"] = "complete"
    res["eligible_sample_count"] = res["sample_count"]
    res["excluded_sample_count"] = res["excluded_count"]
    # 增量3：training_cutoff 存在 → Strict + Gate；否则 legacy（不可训练，仅供预览/兼容）
    if not pv._is_missing(training_cutoff):
        from . import strict_pit_gate as _gate
        gate = _gate.strict_gate(res, mode=_gate.STRICT_PIT)
        res["strict_gate"] = gate
        res["trainable"] = bool(gate["gate_passed"])
        res["strict_pit_eligible"] = bool(gate["gate_passed"])
    else:
        res["strict_gate"] = None
        res["trainable"] = False
        res["strict_pit_eligible"] = False
    return res


def build_strict_dataset_from_store(symbol, *, training_cutoff, prediction_cutoff=None, horizon=None,
                                    expected_feature_version=None, signal_time_rule="close") -> dict:
    """**唯一正式 Strict 训练数据入口**（增量3）：强制 training_cutoff + 强制 Strict + Gate。

    - training_cutoff 缺失/无效 → 直接 ValueError（不允许 legacy 回退）；
    - 内部强制 source_data_check=True（不接受调用者关闭原始行情 PIT）；
    - 生成 strict_gate 门禁证据；gate 未过 → trainable=False（模型入口 assert_training_dataset 会拒绝）。
    """
    if pv._is_missing(training_cutoff):
        raise ValueError("training_cutoff 不能为空：正式 Strict 训练必须提供 training_cutoff")
    pc = training_cutoff if pv._is_missing(prediction_cutoff) else prediction_cutoff
    return build_training_dataset_from_store(
        symbol, prediction_cutoff=pc, horizon=horizon,
        expected_feature_version=expected_feature_version,
        training_cutoff=training_cutoff, signal_time_rule=signal_time_rule)


# ================= 标签级纯函数（预览 helper，禁止作为正式训练入口）=================
def build_training_samples(labels, *, prediction_cutoff, horizon=None,
                           expected_feature_version=None, snapshot=None,
                           calendar_info=None, calendar_versions=None,
                           price_data_version=None, mode=pv.PREVIEW_MODE) -> dict:
    """标签级预览过滤。**禁止**用于正式训练：mode=STRICT 直接报错。"""
    if mode == pv.STRICT_MODE:
        raise RuntimeError("build_training_samples 是标签级预览 helper，不能作为正式训练入口；"
                           "请使用 build_training_dataset_from_store（含逐样本快照匹配 + 强制 PIT）")
    if prediction_cutoff is None or (isinstance(prediction_cutoff, str) and prediction_cutoff.strip() == ""):
        raise ValueError("prediction_cutoff 不能为空")
    cand = list(labels or [])
    if horizon is not None:
        cand = [l for l in cand if str(l.get("horizon")).upper() == str(horizon).upper()]
    eligible, excluded = [], []
    for l in cand:
        reasons = []
        if l.get("label_status") != "mature":
            reasons.append("label_not_mature(%s)" % l.get("label_status"))
        r = pv.validate_label_availability([l], prediction_cutoff)
        if not r["ok"]:
            reasons.extend(r["reasons"])
        r = pv.validate_calendar_authority([l], calendar_versions=calendar_versions, calendar_info=calendar_info)
        if not r["ok"]:
            reasons.extend(r["reasons"])
        pdv_l = l.get("price_data_version") or price_data_version
        r = pv.validate_data_version_evidence(pdv_l)
        if not r["ok"]:
            reasons.append("data_version_evidence_insufficient")
        if snapshot is not None:
            if expected_feature_version is not None:
                r = pv.validate_feature_version_consistency(snapshot, expected_feature_version)
                if not r["ok"]:
                    reasons.append("feature_version_mismatch")
            r = pv.validate_feature_snapshot_pit(snapshot, prediction_cutoff)
            if not r["ok"]:
                reasons.extend(r["reasons"])
        if reasons:
            excluded.append({"symbol": l.get("symbol"), "anchor_date": l.get("anchor_date"),
                             "horizon": l.get("horizon"), "target_date": l.get("target_date"),
                             "label_available_at": l.get("label_available_at"), "reasons": reasons})
        else:
            eligible.append(l)
    return {"ok": len(eligible) > 0 and len(excluded) == 0, "sample_count": len(eligible),
            "input_count": len(cand), "excluded_count": len(excluded), "eligible_samples": eligible,
            "excluded": excluded, "prediction_cutoff": str(prediction_cutoff), "horizon": horizon,
            "mode": mode}
