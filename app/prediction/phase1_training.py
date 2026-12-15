"""Phase 1 训练数据集构造器（P0-1 / P1-1 的强制执行层）。

审查报告 P0-1 核心结论：旧门禁只看 ``label_status == mature``，没有校验训练标签的
``label_available_at`` 是否早于训练截止时点 ``prediction_cutoff``，存在未来标签泄漏。

本模块是模型训练数据的**唯一入口**（repository/loader 层强制，不是 API 展示层）。
Phase 2 各模型不得自行读 SQLite 后过滤，必须经此构造器取 PIT 合格样本。

一条训练样本必须同时满足：
  * feature_available_at <= prediction_cutoff
  * label_available_at <= prediction_cutoff          ← P0-1 防泄漏核心
  * label_status == mature
  * feature_version == expected_feature_version（如提供快照）
  * calendar_is_authoritative == True 且覆盖 target_date（P1-1）
  * data_version_evidence_is_sufficient == True
"""
from __future__ import annotations

from . import phase1_store
from . import pit_validation as pv


def _current_calendar_info():
    try:
        from . import trading_calendar as tcal
        return tcal.calendar_info()
    except Exception:
        return None


def build_training_samples(labels, *, prediction_cutoff, horizon=None,
                           expected_feature_version=None, snapshot=None,
                           calendar_info=None, calendar_versions=None,
                           price_data_version=None, mode=pv.STRICT_MODE) -> dict:
    """纯函数：从给定标签集合构造 PIT 合格训练样本，并逐条给出排除原因。

    返回:
      {ok, sample_count, eligible_samples, excluded:[{...,reasons}], excluded_count,
       input_count, reasons(全局)}。
    """
    cand = list(labels or [])
    if horizon is not None:
        cand = [l for l in cand if str(l.get("horizon")).upper() == str(horizon).upper()]

    eligible, excluded = [], []
    for l in cand:
        reasons = []
        if mode != pv.STRICT_MODE:
            reasons.append("mode_not_strict(%s)" % mode)
        # 1) 必须 mature
        if l.get("label_status") != "mature":
            reasons.append("label_not_mature(%s)" % l.get("label_status"))
        # 2) P0-1：标签可用时间 <= 训练截止时点（防未来标签泄漏）
        r = pv.validate_label_availability([l], prediction_cutoff)
        if not r["ok"]:
            reasons.extend(r["reasons"])
        # 3) P1-1：日历权威性 + 覆盖
        r = pv.validate_calendar_authority([l], calendar_versions=calendar_versions,
                                           calendar_info=calendar_info)
        if not r["ok"]:
            reasons.extend(r["reasons"])
        # 4) 数据版本证据
        pdv_l = l.get("price_data_version") or price_data_version
        r = pv.validate_data_version_evidence(pdv_l)
        if not r["ok"]:
            reasons.append("data_version_evidence_insufficient")
        # 5) 特征版本一致 + 特征 PIT（若有快照）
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


def build_training_dataset_from_store(symbol, *, prediction_cutoff, horizon=None,
                                      expected_feature_version=None) -> dict:
    """从存储层加载标签并构造 PIT 合格训练集（repository 层强制入口）。"""
    labels = phase1_store.get_labels(symbol)
    cal_info = _current_calendar_info()
    cal_versions = phase1_store.calendar_versions_map()
    snap = None
    if expected_feature_version is not None:
        items = phase1_store.list_feature_snapshots(symbol=symbol, page=1, page_size=200)["items"]
        snap = items[0] if items else None
    return build_training_samples(
        labels, prediction_cutoff=prediction_cutoff, horizon=horizon,
        expected_feature_version=expected_feature_version, snapshot=snap,
        calendar_info=cal_info, calendar_versions=cal_versions)
