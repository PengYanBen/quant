"""Phase 1 训练数据集构造器（Gate A · P0-01：逐样本匹配 + 强制 PIT）。

审查背景（第二轮 P0-01）：
  旧 ``build_training_dataset_from_store`` 只取「一条最新 feature snapshot」去校验多个历史
  anchor_date 标签；且未传 ``expected_feature_version`` 时还会绕过特征 PIT。这是**严重缺陷**。

本模块是模型训练数据的**唯一入口**（repository/loader 层强制）。核心机制：

1) 逐条样本匹配（禁止一条快照复用于多个 anchor）：
   每条标签按唯一组合匹配它自己的特征快照与行情快照：
     symbol + anchor_date + source_data_version（= label.price_data_version）+ feature_version
   以及行情快照（data_snapshot_metadata）按 symbol + content_hash 前缀匹配。

2) 强制 PIT（即使未给 expected_feature_version）：
   feature_available_at <= cutoff；label_available_at <= cutoff；label 必须 mature；
   快照与标签的 symbol/anchor_date/source_data_version 必须一致；日历权威且覆盖；
   数据版本证据充分；特征字段存在。

3) 默认版本选择：未显式指定 expected_feature_version 时，默认用当前已注册特征版本；
   若同一 (symbol,anchor,data_version) 存在多个无法消歧的版本 → 拒绝该样本（不猜）。

4) 可追溯：每条样本返回 sample_id / feature_snapshot_id / label_id / source_data_snapshot_id /
   feature_version / label_version / source_data_version / pit_validation_status / validation_errors；
   数据集返回 total/eligible/excluded/按原因统计/按 horizon/按数据版本统计。

本模块保留标签级 ``build_training_samples``（供纯函数级 PIT 单测）与逐样本匹配层并存。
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
    """系统级默认特征版本 = 当前已注册 schema 版本。"""
    try:
        from . import feature_snapshot
        return feature_snapshot.feature_schema_version()
    except Exception:
        return "v1"


def _extract_content_hash(price_data_version):
    """从 price_data_version（形如 asof|source|adjust|content=<hex>）提取内容 hash 前缀。"""
    if not price_data_version:
        return None
    for part in str(price_data_version).split("|"):
        if part.startswith("content="):
            return part[len("content="):]
    return None


# ================= 逐样本匹配 =================

def match_snapshot_for_label(label, snapshots, expected_feature_version=None):
    """为单条标签匹配它自己的特征快照。返回 (snapshot|None, errors)。

    匹配键：symbol + anchor_date + source_data_version(内容版本) [+ feature_version]。
    缺快照 / 数据版本不一致 / 版本歧义 → 返回 None + 明确原因，绝不回退到「最新快照」。
    """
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
        # 否则仅有单一版本（非 default 但唯一）→ 可接受
    # 去重后仍多于一条（理论上唯一键应避免）→ 歧义
    if len(cand) > 1:
        return None, ["feature_snapshot_ambiguous(%d)" % len(cand)]
    snap = cand[0]
    # 显式交叉校验
    if str(snap.get("symbol")) != sym:
        errors.append("snapshot_symbol_mismatch")
    if str(snap.get("anchor_date")) != anchor:
        errors.append("snapshot_anchor_mismatch")
    if str(snap.get("source_data_version")) != str(sdv):
        errors.append("snapshot_source_data_version_mismatch")
    if errors:
        return None, errors
    return snap, []


def match_data_snapshot_for_label(label, data_snapshots):
    """为单条标签匹配其原始行情快照（data_snapshot_metadata）。返回 (data_snapshot|None, errors)。"""
    sym = str(label.get("symbol"))
    h = _extract_content_hash(label.get("price_data_version"))
    if not h:
        return None, ["label_data_version_missing"]
    cand = [d for d in data_snapshots
            if str(d.get("symbol")) == sym and str(d.get("content_hash") or "").startswith(str(h))]
    if not cand:
        return None, ["source_data_snapshot_missing"]
    cand = sorted(cand, key=lambda d: str(d.get("snapshot_id")))
    return cand[0], []


def _validate_matched_sample(label, snapshot, data_snapshot, prediction_cutoff,
                             expected_feature_version, calendar_info, calendar_versions) -> list:
    """对已匹配的 (label, snapshot, data_snapshot) 执行逐样本 PIT 校验，返回错误列表。"""
    errors = []
    # 标签必须成熟
    if label.get("label_status") != "mature":
        errors.append("label_not_mature(%s)" % label.get("label_status"))
    # 特征 PIT（强制，即使未给 expected_feature_version）
    if snapshot is not None:
        r = pv.validate_feature_snapshot_pit(snapshot, prediction_cutoff)
        if not r["ok"]:
            errors.extend(r["reasons"])
        # 特征版本一致性（显式指定时）
        if expected_feature_version is not None:
            r = pv.validate_feature_version_consistency(snapshot, expected_feature_version)
            if not r["ok"]:
                errors.append("feature_version_mismatch")
        # 必需特征字段存在
        if not snapshot.get("feature_values"):
            errors.append("feature_fields_missing")
    # 标签可用时间 <= cutoff
    r = pv.validate_label_availability([label], prediction_cutoff)
    if not r["ok"]:
        errors.extend(r["reasons"])
    # 日历权威性 + 覆盖
    r = pv.validate_calendar_authority([label], calendar_versions=calendar_versions,
                                       calendar_info=calendar_info)
    if not r["ok"]:
        errors.extend(r["reasons"])
    # 数据版本证据
    r = pv.validate_data_version_evidence(label.get("price_data_version"))
    if not r["ok"]:
        errors.append("data_version_evidence_insufficient")
    return errors


def _make_sample(label, snapshot, data_snapshot, prediction_cutoff, errors) -> dict:
    sym = label.get("symbol")
    anchor = label.get("anchor_date")
    horizon = label.get("horizon")
    fsid = (snapshot or {}).get("snapshot_id")
    lid = label.get("label_id")
    dssid = (data_snapshot or {}).get("snapshot_id")
    fv = (snapshot or {}).get("feature_version")
    lv = label.get("calculation_version")
    sdv = label.get("price_data_version")
    sid = _det(["sample", sym, anchor, horizon, fsid, lid, dssid, str(prediction_cutoff), fv, sdv])
    return {
        "sample_id": sid,
        "symbol": sym,
        "anchor_date": anchor,
        "horizon": horizon,
        "prediction_cutoff": str(prediction_cutoff),
        "feature_snapshot_id": fsid,
        "label_id": lid,
        "source_data_snapshot_id": dssid,
        "feature_version": fv,
        "label_version": lv,
        "source_data_version": sdv,
        "label_status": label.get("label_status"),
        "target_date": label.get("target_date"),
        "label_available_at": label.get("label_available_at"),
        "pit_validation_status": "passed" if not errors else "failed",
        "validation_errors": list(errors),
    }


def _summarize(samples, excluded, input_count):
    by_reason = {}
    for e in excluded:
        for r in e["validation_errors"]:
            key = r.split("(")[0]
            by_reason[key] = by_reason.get(key, 0) + 1
    by_horizon, by_data_version = {}, {}
    for s in samples:
        by_horizon[s["horizon"]] = by_horizon.get(s["horizon"], 0) + 1
        by_data_version[s["source_data_version"]] = by_data_version.get(s["source_data_version"], 0) + 1
    return {
        "total": input_count,
        "eligible": len(samples),
        "excluded": len(excluded),
        "excluded_by_reason": by_reason,
        "by_horizon": by_horizon,
        "by_data_version": by_data_version,
    }


def build_training_samples_matched(labels, snapshots, data_snapshots, *, prediction_cutoff,
                                    horizon=None, expected_feature_version=None,
                                    calendar_info=None, calendar_versions=None) -> dict:
    """逐样本匹配 + 强制 PIT 的纯函数入口（不读库，便于测试与复用）。"""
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
        if errors:
            excluded.append(sample)
        else:
            samples.append(sample)
    summary = _summarize(samples, excluded, len(cand))
    return {
        "ok": len(samples) > 0 and len(excluded) == 0,
        "prediction_cutoff": str(prediction_cutoff),
        "horizon": horizon,
        "expected_feature_version": expected_feature_version,
        "samples": samples,
        "excluded_samples": excluded,
        "summary": summary,
        # 兼容旧字段
        "sample_count": len(samples),
        "excluded_count": len(excluded),
        "input_count": len(cand),
    }


def build_training_dataset_from_store(symbol, *, prediction_cutoff, horizon=None,
                                      expected_feature_version=None) -> dict:
    """从存储层加载标签+快照，逐样本匹配构造 PIT 合格训练集（repository 层强制入口）。"""
    labels = phase1_store.get_labels(symbol)
    snapshots = phase1_store.list_all_feature_snapshots(symbol=symbol)
    data_snapshots = phase1_store.list_all_data_snapshots(symbol=symbol)
    cal_info = _current_calendar_info()
    cal_versions = phase1_store.calendar_versions_map()
    return build_training_samples_matched(
        labels, snapshots, data_snapshots, prediction_cutoff=prediction_cutoff, horizon=horizon,
        expected_feature_version=expected_feature_version, calendar_info=cal_info,
        calendar_versions=cal_versions)


# ================= 标签级纯函数（向后兼容：供纯函数级 PIT 单测） =================

def build_training_samples(labels, *, prediction_cutoff, horizon=None,
                           expected_feature_version=None, snapshot=None,
                           calendar_info=None, calendar_versions=None,
                           price_data_version=None, mode=pv.STRICT_MODE) -> dict:
    """标签级 PIT 过滤（不涉及快照匹配；匹配逻辑见 build_training_samples_matched）。"""
    cand = list(labels or [])
    if horizon is not None:
        cand = [l for l in cand if str(l.get("horizon")).upper() == str(horizon).upper()]

    eligible, excluded = [], []
    for l in cand:
        reasons = []
        if mode != pv.STRICT_MODE:
            reasons.append("mode_not_strict(%s)" % mode)
        if l.get("label_status") != "mature":
            reasons.append("label_not_mature(%s)" % l.get("label_status"))
        r = pv.validate_label_availability([l], prediction_cutoff)
        if not r["ok"]:
            reasons.extend(r["reasons"])
        r = pv.validate_calendar_authority([l], calendar_versions=calendar_versions,
                                           calendar_info=calendar_info)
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
            excluded.append({
                "symbol": l.get("symbol"), "anchor_date": l.get("anchor_date"),
                "horizon": l.get("horizon"), "target_date": l.get("target_date"),
                "label_available_at": l.get("label_available_at"), "reasons": reasons,
            })
        else:
            eligible.append(l)

    return {
        "ok": len(eligible) > 0 and len(excluded) == 0,
        "sample_count": len(eligible),
        "input_count": len(cand),
        "excluded_count": len(excluded),
        "eligible_samples": eligible,
        "excluded": excluded,
        "prediction_cutoff": str(prediction_cutoff),
        "horizon": horizon,
    }
