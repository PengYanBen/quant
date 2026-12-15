"""严格 PIT 校验原语（Phase 1 · Task D 的支撑函数）。

提供 D1–D10 所需的可执行校验：
- D1 未来特征拦截：任一特征 available_at > prediction_cutoff → 拒绝。
- D2/D3 标签成熟度：训练只能用 mature；六周期独立成熟（逐标签判定）。
- D7 特征版本一致性。
- D6 数据版本证据：缺数据版本 → 证据不足（不默认可信）。
- D8 Current Model Replay 不得当作 Strict PIT。
"""
from __future__ import annotations

import pandas as pd

STRICT_MODE = "strict_point_in_time"
REPLAY_MODE = "current_model_replay"


def _date(x):
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def validate_feature_snapshot_pit(snapshot, prediction_cutoff) -> dict:
    """D1：特征可用时间不得晚于预测截止时间。返回 {ok, reasons}。"""
    reasons = []
    cutoff = _date(prediction_cutoff)
    avail = snapshot.get("available_at")
    if avail and _date(avail) > cutoff:
        reasons.append("snapshot_available_at %s > cutoff %s" % (avail, cutoff))
    per = (snapshot.get("feature_quality") or {}).get("per_feature_available_at") or {}
    for feat, a in per.items():
        try:
            if a and _date(a) > cutoff:
                reasons.append("feature %s available_at %s > cutoff %s" % (feat, a, cutoff))
        except Exception:
            reasons.append("feature %s available_at 解析失败(%s)" % (feat, a))
    return {"ok": len(reasons) == 0, "reasons": reasons}


def select_training_labels(labels) -> list:
    """D2：只允许 mature 标签进入训练。"""
    return [l for l in labels if l.get("label_status") == "mature"]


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
                        expected_feature_version=None, price_data_version=None) -> dict:
    """综合判定：模式必须 strict；特征 PIT 合格；标签均可训练；版本一致；数据版本有证据。"""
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
    if snapshot is not None and expected_feature_version is not None:
        r = validate_feature_version_consistency(snapshot, expected_feature_version)
        if not r["ok"]:
            reasons.append("feature_version_mismatch")          # D7
    if price_data_version is not None:
        r = validate_data_version_evidence(price_data_version)
        if not r["ok"]:
            reasons.append("data_version_evidence_insufficient")  # D6
    return {"eligible": len(reasons) == 0, "reasons": reasons}
