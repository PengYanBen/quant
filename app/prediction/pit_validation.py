"""严格 PIT 校验原语（Phase 1 · Task D 的支撑函数 + 审查报告 P0-1/P1-1/P1-6 修复）。

提供 D1–D10 所需的可执行校验：
- D1 未来特征拦截：任一特征 available_at > prediction_cutoff → 拒绝。
- D2/D3 标签成熟度：训练只能用 mature；六周期独立成熟（逐标签判定）。
- P0-1 标签未来泄漏：mature 标签的 label_available_at 必须 <= prediction_cutoff。
- P1-1 交易日历权威性：日历来源须权威且覆盖目标日期，否则拒绝进入 Strict PIT。
- D7 特征版本一致性。
- D6 数据版本证据：缺数据版本 → 证据不足（不默认可信）。
- D8 Current Model Replay 不得当作 Strict PIT。
- P1-6 时间点：available_at 允许带时区时刻；date-only cutoff 视为「当日收盘后(EOD)」，
  带时刻 cutoff 可按盘中时点严格拦截。
"""
from __future__ import annotations

import re

import pandas as pd

STRICT_MODE = "strict_point_in_time"
REPLAY_MODE = "current_model_replay"
TZ = "Asia/Shanghai"
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _to_ts(x, default_end_of_day=False):
    """把日期或时间戳解析为带时区 Timestamp。date-only 且 default_end_of_day → 当日 23:59:59。"""
    if x is None:
        return None
    s = str(x).strip()
    ts = pd.Timestamp(s)
    if _DATE_ONLY.match(s) and default_end_of_day:
        ts = ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
    if ts.tzinfo is None:
        ts = ts.tz_localize(TZ)
    else:
        ts = ts.tz_convert(TZ)
    return ts


def _date(x):
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def validate_feature_snapshot_pit(snapshot, prediction_cutoff) -> dict:
    """D1：特征可用时间不得晚于预测截止时间（P1-6：按时间戳比较）。返回 {ok, reasons}。"""
    reasons = []
    if prediction_cutoff is None:
        return {"ok": True, "reasons": []}
    cutoff = _to_ts(prediction_cutoff, default_end_of_day=True)
    avail = snapshot.get("available_at")
    if avail:
        try:
            if _to_ts(avail, default_end_of_day=True) > cutoff:
                reasons.append("snapshot_available_at %s > cutoff %s" % (avail, prediction_cutoff))
        except Exception:
            reasons.append("snapshot_available_at 解析失败(%s)" % avail)
    per = (snapshot.get("feature_quality") or {}).get("per_feature_available_at") or {}
    for feat, a in per.items():
        try:
            if a and _to_ts(a, default_end_of_day=True) > cutoff:
                reasons.append("feature %s available_at %s > cutoff %s" % (feat, a, prediction_cutoff))
        except Exception:
            reasons.append("feature %s available_at 解析失败(%s)" % (feat, a))
    return {"ok": len(reasons) == 0, "reasons": reasons}


def select_training_labels(labels, prediction_cutoff=None) -> list:
    """D2 + P0-1：只允许 mature 标签进入训练；给定 cutoff 时再要求 label_available_at <= cutoff。"""
    out = [l for l in labels if l.get("label_status") == "mature"]
    if prediction_cutoff is None:
        return out
    cutoff = _to_ts(prediction_cutoff, default_end_of_day=True)
    keep = []
    for l in out:
        avail = l.get("label_available_at")
        if avail is None:
            continue
        try:
            if _to_ts(avail, default_end_of_day=True) <= cutoff:
                keep.append(l)
        except Exception:
            continue
    return keep


def validate_labels_trainable(labels) -> dict:
    """D2/D3：存在任何非 mature 标签即视为不可用于训练，逐条给原因。"""
    reasons = []
    for l in labels:
        if l.get("label_status") != "mature":
            reasons.append("non_mature: %s/%s/%s=%s" % (
                l.get("symbol"), l.get("anchor_date"), l.get("horizon"), l.get("label_status")))
    return {"ok": len(reasons) == 0, "reasons": reasons,
            "mature_count": sum(1 for l in labels if l.get("label_status") == "mature"),
            "total": len(labels)}


def validate_label_availability(labels, prediction_cutoff) -> dict:
    """P0-1：mature 标签的 label_available_at 必须 <= prediction_cutoff，防未来标签泄漏。

    非 mature 标签不在此处判定（由 validate_labels_trainable 处理成熟度本身）。
    """
    if prediction_cutoff is None:
        return {"ok": True, "reasons": []}
    cutoff = _to_ts(prediction_cutoff, default_end_of_day=True)
    reasons = []
    for l in labels:
        if l.get("label_status") != "mature":
            continue
        avail = l.get("label_available_at")
        if avail is None:
            reasons.append("label_available_at_missing: %s/%s/%s" % (
                l.get("symbol"), l.get("anchor_date"), l.get("horizon")))
            continue
        try:
            at = _to_ts(avail, default_end_of_day=True)
        except Exception:
            reasons.append("label_available_at_parse_fail: %s" % avail)
            continue
        if at > cutoff:
            reasons.append("label_future_leak: %s/%s/%s target=%s avail=%s > cutoff=%s" % (
                l.get("symbol"), l.get("anchor_date"), l.get("horizon"),
                l.get("target_date"), avail, prediction_cutoff))
    return {"ok": len(reasons) == 0, "reasons": reasons}


def validate_calendar_authority(labels, calendar_versions=None, calendar_info=None) -> dict:
    """P1-1：交易日历必须权威且覆盖目标日期，否则 Strict PIT 不合格。

    - calendar_info：当前生效日历元数据（含 authoritative / source）；非权威→拒绝。
    - calendar_versions：{version: {authoritative, coverage_start, coverage_end}}，闭环核验每条
      标签所用 calendar 版本存在、权威、覆盖 target_date。
    - fallback_weekday / unknown 版本一律拒绝（只能用于非严格预览）。
    """
    reasons = []
    if calendar_info is not None and not calendar_info.get("authoritative", False):
        reasons.append("calendar_not_authoritative(source=%s)" % calendar_info.get("source"))
    for l in labels:
        ver = l.get("trading_calendar_version")
        if not ver or str(ver) in ("unknown", "fallback_weekday"):
            reasons.append("calendar_version_untrusted(%s): %s/%s" % (
                ver, l.get("symbol"), l.get("anchor_date")))
            continue
        if calendar_versions is not None:
            info = calendar_versions.get(str(ver))
            if info is None:
                reasons.append("calendar_version_missing(%s)" % ver)
                continue
            if info.get("coverage_start") in (None, "") or info.get("coverage_end") in (None, ""):
                reasons.append("calendar_coverage_missing(%s)" % ver)
            if not int(info.get("authoritative") or 0):
                reasons.append("calendar_version_not_authoritative(%s)" % ver)
            tgt = l.get("target_date")
            cs, ce = info.get("coverage_start"), info.get("coverage_end")
            if tgt and ((cs and str(tgt) < str(cs)) or (ce and str(tgt) > str(ce))):
                reasons.append("calendar_coverage_insufficient(%s): target=%s range=[%s,%s]" % (
                    ver, tgt, cs, ce))
    return {"ok": len(reasons) == 0, "reasons": reasons}


def maturity_by_horizon(labels) -> dict:
    """D3：逐周期统计成熟度（T+1 mature 不代表 T+20 mature）。"""
    out = {}
    for l in labels:
        h = l.get("horizon")
        out.setdefault(h, {"mature": 0, "pending": 0, "unavailable": 0, "invalid": 0, "total": 0})
        st = l.get("label_status")
        if st in out[h]:
            out[h][st] += 1
        out[h]["total"] += 1
    return out


def validate_feature_version_consistency(snapshot, expected_feature_version) -> dict:
    """D7：快照特征版本须与训练配置一致。"""
    got = snapshot.get("feature_version")
    ok = (got == expected_feature_version)
    return {"ok": ok, "got": got, "expected": expected_feature_version,
            "reason": None if ok else "feature_version_mismatch"}


def validate_data_version_evidence(price_data_version) -> dict:
    """D6：无数据版本证据 → 证据不足（不默认为完全可信）。"""
    pv = str(price_data_version or "")
    parts = pv.split("|")
    asof = parts[0] if parts else ""
    insufficient = (not pv) or asof in ("", "na", "unknown") or "unknown" in pv.lower()
    return {"ok": not insufficient,
            "reason": None if not insufficient else
            "数据版本证据不足：缺少可证明的 data_asof/来源/复权版本（不可宣称完整 PIT 可复现）",
            "price_data_version": pv}


def strict_pit_eligible(mode, snapshot=None, labels=None, prediction_cutoff=None,
                        expected_feature_version=None, price_data_version=None,
                        calendar_info=None, calendar_versions=None) -> dict:
    """综合判定：模式必须 strict；特征 PIT 合格；标签成熟且可用时间<=cutoff；日历权威；
    版本一致；数据版本有证据。"""
    reasons = []
    if mode != STRICT_MODE:
        reasons.append("mode_not_strict(%s)" % mode)          # D8：Replay 不得当作 Strict PIT
    if snapshot is not None and prediction_cutoff is not None:
        r = validate_feature_snapshot_pit(snapshot, prediction_cutoff)
        if not r["ok"]:
            reasons.extend(r["reasons"])                        # D1
    if labels is not None:
        r = validate_labels_trainable(labels)
        if not r["ok"]:
            reasons.extend(r["reasons"][:5])                    # D2/D3
        # P0-1：标签可用时间不得晚于截止时点
        if prediction_cutoff is not None:
            r = validate_label_availability(labels, prediction_cutoff)
            if not r["ok"]:
                reasons.extend(r["reasons"][:5])
        # P1-1：日历权威性（任一来源提供时校验）
        if calendar_info is not None or calendar_versions is not None:
            r = validate_calendar_authority(labels, calendar_versions=calendar_versions,
                                            calendar_info=calendar_info)
            if not r["ok"]:
                reasons.extend(r["reasons"][:5])
    if snapshot is not None and expected_feature_version is not None:
        r = validate_feature_version_consistency(snapshot, expected_feature_version)
        if not r["ok"]:
            reasons.append("feature_version_mismatch")          # D7
    if price_data_version is not None:
        r = validate_data_version_evidence(price_data_version)
        if not r["ok"]:
            reasons.append("data_version_evidence_insufficient")  # D6
    return {"eligible": len(reasons) == 0, "reasons": reasons}
