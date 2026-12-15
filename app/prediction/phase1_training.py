"""Phase 1 训练数据集构造器（Gate A · P0-01：逐样本匹配 + 强制 PIT）+ 第三轮 P0-01/Item2/P1-05。

本模块是模型训练数据的**唯一正式入口**（repository/loader 层强制）。

第三轮修复：
- P0-01：训练入口必须拒绝空 cutoff；每条样本强制 PIT（cutoff 缺失、available_at 缺失、逐特征证据缺失
  均拒绝）；每样本保存 PIT 证据。旧的标签级 ``build_training_samples`` 降级为 PREVIEW 预览 helper，
  禁止用于正式训练（mode=STRICT 直接报错）。
- Item2：``match_data_snapshot_for_label`` 不再「前缀取排序首条」。优先完整 content_hash；支持标签显式
  绑定 source_data_snapshot_id；多候选时继续按 source/adjust 消歧；仍无法唯一确定则排除；校验
  symbol/content_hash/source/adjust。
- P1-05：逐样本校验把 prediction_cutoff 传入日历权威校验，要求日历版本 fetched_at<=cutoff。
"""
from __future__ import annotations

import hashlib
import json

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
    """解析 price_data_version：asof|source|adjust|content=<token>。返回 dict 或 None。"""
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


# ================= 逐样本匹配 =================

def match_snapshot_for_label(label, snapshots, expected_feature_version=None):
    """为单条标签匹配它自己的特征快照。返回 (snapshot|None, errors)。匹配键：symbol+anchor+source_data_version。"""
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


def _verify_data_snapshot(ds, symbol, parsed) -> list:
    """校验候选行情快照身份：symbol / content_hash / source / adjust。"""
    errs = []
    if str(ds.get("symbol")) != str(symbol):
        errs.append("source_data_snapshot_symbol_mismatch")
    ch = str(ds.get("content_hash") or "")
    token = parsed["token"]
    if len(token) >= 64:
        if ch != token:
            errs.append("source_data_snapshot_content_hash_mismatch")
    else:
        if not ch.startswith(token):
            errs.append("source_data_snapshot_content_hash_mismatch")
    if ds.get("source") not in (None, "") and parsed["source"] not in (None, "") \
            and str(ds.get("source")) != str(parsed["source"]):
        errs.append("source_data_snapshot_source_mismatch")
    if ds.get("adjust") not in (None, "") and parsed["adjust"] not in (None, "") \
            and str(ds.get("adjust")) != str(parsed["adjust"]):
        errs.append("source_data_snapshot_adjust_mismatch")
    return errs


def match_data_snapshot_for_label(label, data_snapshots):
    """匹配原始行情快照（Item2）：唯一匹配/显式绑定；多候选歧义→排除；不做「前缀取首条」。"""
    sym = str(label.get("symbol"))
    parsed = _parse_pdv(label.get("price_data_version"))
    if not parsed:
        return None, ["label_data_version_missing"]
    token = parsed["token"]
    # 1) 标签显式绑定 source_data_snapshot_id → 直接核验
    explicit = label.get("source_data_snapshot_id")
    if explicit:
        cand = [d for d in data_snapshots if str(d.get("snapshot_id")) == str(explicit)]
        if not cand:
            return None, ["source_data_snapshot_not_found"]
        errs = _verify_data_snapshot(cand[0], sym, parsed)
        return (None, errs) if errs else (cand[0], [])
    # 2) 按 symbol + 内容 hash 前缀匹配
    cand = [d for d in data_snapshots
            if str(d.get("symbol")) == sym and str(d.get("content_hash") or "").startswith(token)]
    # 2a) 优先完整 content_hash 精确匹配
    if len(token) >= 64:
        cand = [d for d in cand if str(d.get("content_hash")) == token]
    if not cand:
        return None, ["source_data_snapshot_missing"]
    # 2b) 多候选 → 继续按 source / adjust 消歧（前缀碰撞）
    if len(cand) > 1:
        cand = [d for d in cand if d.get("source") in (None, "") or str(d.get("source")) == str(parsed["source"])]
        cand = [d for d in cand if d.get("adjust") in (None, "") or str(d.get("adjust")) == str(parsed["adjust"])]
    if not cand:
        return None, ["source_data_snapshot_version_mismatch"]
    if len(cand) > 1:
        # 仍无法唯一确定 → 拒绝（不猜、不取排序首条）
        return None, ["source_data_snapshot_ambiguous(%d)" % len(cand)]
    errs = _verify_data_snapshot(cand[0], sym, parsed)
    return (None, errs) if errs else (cand[0], [])


def _pit_evidence(label, snapshot, data_snapshot, prediction_cutoff) -> dict:
    avail_map = ((snapshot or {}).get("feature_quality") or {}).get("per_feature_available_at") or {}
    return {
        "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
        "snapshot_available_at": (snapshot or {}).get("available_at"),
        "label_available_at": label.get("label_available_at"),
        "feature_available_evidence_count": len(avail_map),
        "feature_value_count": len((snapshot or {}).get("feature_values") or {}),
        "calendar_version": label.get("trading_calendar_version"),
        "feature_snapshot_id": (snapshot or {}).get("snapshot_id"),
        "source_data_snapshot_id": (data_snapshot or {}).get("snapshot_id"),
        "source_data_version": label.get("price_data_version"),
    }


def _validate_matched_sample(label, snapshot, data_snapshot, prediction_cutoff,
                             expected_feature_version, calendar_info, calendar_versions) -> list:
    """对已匹配的 (label, snapshot, data_snapshot) 执行逐样本 PIT 校验，返回错误列表。"""
    errors = []
    if label.get("label_status") != "mature":
        errors.append("label_not_mature(%s)" % label.get("label_status"))
    if snapshot is not None:
        r = pv.validate_feature_snapshot_pit(snapshot, prediction_cutoff)  # cutoff/avail/逐特征证据 严格
        if not r["ok"]:
            errors.extend(r["reasons"])
        if expected_feature_version is not None:
            r = pv.validate_feature_version_consistency(snapshot, expected_feature_version)
            if not r["ok"]:
                errors.append("feature_version_mismatch")
        if not snapshot.get("feature_values"):
            errors.append("feature_fields_missing")
    r = pv.validate_label_availability([label], prediction_cutoff)
    if not r["ok"]:
        errors.extend(r["reasons"])
    # P1-05：把 prediction_cutoff 传入日历权威校验（要求 fetched_at<=cutoff）
    r = pv.validate_calendar_authority([label], calendar_versions=calendar_versions,
                                       calendar_info=calendar_info, prediction_cutoff=prediction_cutoff)
    if not r["ok"]:
        errors.extend(r["reasons"])
    r = pv.validate_data_version_evidence(label.get("price_data_version"))
    if not r["ok"]:
        errors.append("data_version_evidence_insufficient")
    return errors


def _make_sample(label, snapshot, data_snapshot, prediction_cutoff, errors) -> dict:
    sym = label.get("symbol"); anchor = label.get("anchor_date"); horizon = label.get("horizon")
    fsid = (snapshot or {}).get("snapshot_id"); lid = label.get("label_id")
    dssid = (data_snapshot or {}).get("snapshot_id"); fv = (snapshot or {}).get("feature_version")
    lv = label.get("calculation_version"); sdv = label.get("price_data_version")
    sid = _det(["sample", sym, anchor, horizon, fsid, lid, dssid, str(prediction_cutoff), fv, sdv])
    return {
        "sample_id": sid, "symbol": sym, "anchor_date": anchor, "horizon": horizon,
        "prediction_cutoff": str(prediction_cutoff),
        "feature_snapshot_id": fsid, "label_id": lid, "source_data_snapshot_id": dssid,
        "feature_version": fv, "label_version": lv, "source_data_version": sdv,
        "label_status": label.get("label_status"), "target_date": label.get("target_date"),
        "label_available_at": label.get("label_available_at"),
        "pit_validation_status": "passed" if not errors else "failed",
        "validation_errors": list(errors),
        "pit_evidence": _pit_evidence(label, snapshot, data_snapshot, prediction_cutoff),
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
                                    calendar_info=None, calendar_versions=None) -> dict:
    """逐样本匹配 + 强制 PIT 的纯函数入口。prediction_cutoff 缺失直接拒绝（抛 ValueError）。"""
    if prediction_cutoff is None or (isinstance(prediction_cutoff, str) and prediction_cutoff.strip() == ""):
        raise ValueError("prediction_cutoff 不能为空：正式训练必须提供训练截止时点")
    cand = list(labels or [])
    if horizon is not None:
        cand = [l for l in cand if str(l.get("horizon")).upper() == str(horizon).upper()]
    samples, excluded = [], []
    for l in cand:
        snap, s_err = match_snapshot_for_label(l, snapshots, expected_feature_version)
        ds, d_err = match_data_snapshot_for_label(l, data_snapshots)
        errors = list(s_err) + list(d_err)
        if snap is not None and ds is not None:
            errors += _validate_matched_sample(l, snap, ds, prediction_cutoff,
                                               expected_feature_version, calendar_info, calendar_versions)
        sample = _make_sample(l, snap, ds, prediction_cutoff, errors)
        (samples if not errors else excluded).append(sample)
    return {
        "ok": len(samples) > 0 and len(excluded) == 0,
        "prediction_cutoff": str(prediction_cutoff), "horizon": horizon,
        "expected_feature_version": expected_feature_version,
        "samples": samples, "excluded_samples": excluded, "summary": _summarize(samples, excluded, len(cand)),
        "sample_count": len(samples), "excluded_count": len(excluded), "input_count": len(cand),
    }


def build_training_dataset_from_store(symbol, *, prediction_cutoff, horizon=None,
                                      expected_feature_version=None) -> dict:
    """正式训练唯一入口（repository 层强制）。prediction_cutoff 缺失直接拒绝。"""
    if prediction_cutoff is None or (isinstance(prediction_cutoff, str) and prediction_cutoff.strip() == ""):
        raise ValueError("prediction_cutoff 不能为空：正式训练必须提供训练截止时点")
    labels = phase1_store.get_labels(symbol)
    snapshots = phase1_store.list_all_feature_snapshots(symbol=symbol)
    data_snapshots = phase1_store.list_all_data_snapshots(symbol=symbol)
    cal_info = _current_calendar_info()
    cal_versions = phase1_store.calendar_versions_map()
    return build_training_samples_matched(
        labels, snapshots, data_snapshots, prediction_cutoff=prediction_cutoff, horizon=horizon,
        expected_feature_version=expected_feature_version, calendar_info=cal_info,
        calendar_versions=cal_versions)


# ================= 标签级纯函数（降级为 PREVIEW 预览 helper，禁止作为正式训练入口）=================

def build_training_samples(labels, *, prediction_cutoff, horizon=None,
                           expected_feature_version=None, snapshot=None,
                           calendar_info=None, calendar_versions=None,
                           price_data_version=None, mode=pv.PREVIEW_MODE) -> dict:
    """标签级预览过滤（不涉及快照匹配）。**禁止**用于正式训练：mode=STRICT 直接报错。

    正式训练必须使用 build_training_dataset_from_store / build_training_samples_matched（含快照匹配）。
    """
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
