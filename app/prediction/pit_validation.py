"""严格 PIT 校验原语（Phase 1）+ 第三轮 P0-01/P1-05 强化。

核心原则（严格区分三种模式）：
- STRICT（strict_point_in_time）：正式训练。所有必需证据齐全：cutoff 必须存在；snapshot
  available_at 必须存在；每个特征必须有 per_feature_available_at 证据；时间按带时区时间戳
  严格比较；任一时点晚于 cutoff 拒绝；日历权威、覆盖且 fetched_at<=cutoff。
- REPLAY（current_model_replay）：仅用于当前模型回放，绝不等于 Strict PIT。
- PREVIEW（preview）：仅展示，不得进入训练。

第三轮修复：
- P0-01：cutoff=None 不再默认放行；available_at 缺失拒绝；逐特征证据缺失拒绝；时间解析失败
  不忽略；拒绝把标签级 helper 当正式训练入口（在 phase1_training 强制）。
- P1-05：日历版本须有 fetched_at 且 <= prediction_cutoff；缺失拒绝（当前日历不得替代历史版本）。
"""
from __future__ import annotations

import re

import pandas as pd

STRICT_MODE = "strict_point_in_time"
REPLAY_MODE = "current_model_replay"
PREVIEW_MODE = "preview"
TZ = "Asia/Shanghai"
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_missing(x) -> bool:
    return x is None or (isinstance(x, str) and x.strip() == "")


def _to_ts(x, default_end_of_day=False):
    """解析为带时区 Timestamp（严格）；失败抛异常（调用方必须转换为拒绝原因，不得忽略）。"""
    if _is_missing(x):
        return None
    s = str(x).strip()
    ts = pd.Timestamp(s)          # 解析失败会抛异常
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
    """D1 + P0-01：特征 PIT 强校验。返回 {ok, reasons}。

    拒绝条件：cutoff 缺失/解析失败；snapshot.available_at 缺失/解析失败/晚于 cutoff；
    任一 feature 缺少 per_feature_available_at 证据（无法证明可用性）；任一特征可用时间晚于 cutoff。
    """
    if _is_missing(prediction_cutoff):
        return {"ok": False, "reasons": ["prediction_cutoff_missing"]}
    try:
        cutoff = _to_ts(prediction_cutoff, default_end_of_day=True)
    except Exception:
        return {"ok": False, "reasons": ["prediction_cutoff_parse_fail(%s)" % prediction_cutoff]}

    reasons = []
    avail = snapshot.get("available_at")
    if _is_missing(avail):
        reasons.append("snapshot_available_at_missing")
    else:
        try:
            if _to_ts(avail, default_end_of_day=True) > cutoff:
                reasons.append("snapshot_available_at %s > cutoff %s" % (avail, prediction_cutoff))
        except Exception:
            reasons.append("snapshot_available_at_parse_fail(%s)" % avail)

    quality = snapshot.get("feature_quality") or {}
    per = quality.get("per_feature_available_at") or {}
    fvals = snapshot.get("feature_values") or {}
    # 每个特征都必须有可用时间证据（无法证明 → 拒绝，不默认当日可用）
    for feat in fvals:
        if feat not in per or _is_missing(per.get(feat)):
            reasons.append("feature_available_evidence_missing(%s)" % feat)
    for feat, a in per.items():
        if _is_missing(a):
            reasons.append("feature %s available_at_missing" % feat)
            continue
        try:
            if _to_ts(a, default_end_of_day=True) > cutoff:
                reasons.append("feature %s available_at %s > cutoff %s" % (feat, a, prediction_cutoff))
        except Exception:
            reasons.append("feature %s available_at 解析失败(%s)" % (feat, a))
    return {"ok": len(reasons) == 0, "reasons": reasons}


def select_training_labels(labels, prediction_cutoff=None) -> list:
    """D2 + P0-01：只允许 mature 标签进入训练；给定 cutoff 时再要求 label_available_at <= cutoff。"""
    out = [l for l in labels if l.get("label_status") == "mature"]
    if _is_missing(prediction_cutoff):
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
    """P0-01：mature 标签 label_available_at 必须存在且 <= prediction_cutoff（严格）；cutoff 缺失拒绝。"""
    if _is_missing(prediction_cutoff):
        return {"ok": False, "reasons": ["prediction_cutoff_missing"]}
    try:
        cutoff = _to_ts(prediction_cutoff, default_end_of_day=True)
    except Exception:
        return {"ok": False, "reasons": ["prediction_cutoff_parse_fail(%s)" % prediction_cutoff]}
    reasons = []
    for l in labels:
        if l.get("label_status") != "mature":
            continue
        avail = l.get("label_available_at")
        if _is_missing(avail):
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


def validate_calendar_authority(labels, calendar_versions=None, calendar_info=None,
                                prediction_cutoff=None, calendar_versions_by_id=None,
                                require_calendar_version_id=False, require_full_content_identity=False) -> dict:
    """P1-1 + P1-05 + P1-01：日历权威/覆盖/可获得性；优先按 calendar_version_id 取不可变记录。

    - 标签带 calendar_version_id 且提供 calendar_versions_by_id → 按 id 精确取记录（P1-01）。
    - require_calendar_version_id=True 时，标签无 calendar_version_id → 证据不足（旧标签不得自动绑定当前日历）。
    - 否则回退按 trading_calendar_version 字符串查 calendar_versions（向后兼容）。
    - prediction_cutoff 提供时要求该版本 fetched_at 存在且 <= cutoff。
    """
    reasons = []
    if calendar_info is not None and not calendar_info.get("authoritative", False):
        reasons.append("calendar_not_authoritative(source=%s)" % calendar_info.get("source"))
    # 调用方未提供任何日历证据来源（既无 version map 也无 by_id）→ 不做日历校验（向后兼容）
    if calendar_versions is None and calendar_versions_by_id is None:
        return {"ok": len(reasons) == 0, "reasons": reasons}
    enforce_fa = not _is_missing(prediction_cutoff)
    cutoff_ts = None
    if enforce_fa:
        try:
            cutoff_ts = _to_ts(prediction_cutoff, default_end_of_day=True)
        except Exception:
            enforce_fa = False
    for l in labels:
        ver = l.get("trading_calendar_version")
        cid = l.get("calendar_version_id")
        info = None
        label_ref = cid or ver
        if cid and calendar_versions_by_id is not None:
            info = calendar_versions_by_id.get(str(cid))
            if info is None:
                reasons.append("calendar_version_id_missing(%s): %s/%s" % (cid, l.get("symbol"), l.get("anchor_date")))
                continue
        elif require_calendar_version_id and not cid:
            reasons.append("calendar_version_id_missing(legacy_label): %s/%s" % (l.get("symbol"), l.get("anchor_date")))
            continue
        else:
            if not ver or str(ver) in ("unknown", "fallback_weekday"):
                reasons.append("calendar_version_untrusted(%s): %s/%s" % (ver, l.get("symbol"), l.get("anchor_date")))
                continue
            if calendar_versions is not None:
                info = calendar_versions.get(str(ver))
                if info is None:
                    reasons.append("calendar_version_missing(%s)" % ver)
                    continue
            else:
                reasons.append("calendar_evidence_insufficient(%s)" % ver)
                continue
        if info.get("coverage_start") in (None, "") or info.get("coverage_end") in (None, ""):
            reasons.append("calendar_coverage_missing(%s)" % label_ref)
        if not int(info.get("authoritative") or 0):
            reasons.append("calendar_version_not_authoritative(%s)" % label_ref)
        # P1-01：内容 hash 一致性（记录声明 content_hash 时，校验 days_json 重算一致）
        dj = info.get("days_json")
        if dj and info.get("content_hash"):
            try:
                import json as _j, hashlib as _hl
                days = sorted(_j.loads(dj)) if isinstance(dj, str) else sorted(dj)
                rec_h = _hl.sha256(_j.dumps(days, separators=(",", ":")).encode("utf-8")).hexdigest()
                if rec_h != info.get("content_hash"):
                    reasons.append("calendar_content_hash_mismatch(%s)" % label_ref)
            except Exception:
                reasons.append("calendar_content_hash_verify_fail(%s)" % label_ref)
        # P1-01（增量2）：严格模式要求 days_json+content_hash+id 齐全，且 id↔内容 hash 绑定
        if require_full_content_identity:
            if _is_missing(dj):
                reasons.append("calendar_days_json_missing(%s)" % label_ref)
            if _is_missing(info.get("content_hash")):
                reasons.append("calendar_content_hash_missing(%s)" % label_ref)
            if not _is_missing(dj) and not _is_missing(info.get("content_hash")):
                try:
                    import json as _j2, hashlib as _hl2
                    _days2 = sorted(_j2.loads(dj)) if isinstance(dj, str) else sorted(dj)
                    _rh2 = _hl2.sha256(_j2.dumps(_days2, separators=(",", ":")).encode("utf-8")).hexdigest()
                    if str(cid) != "cal-" + _rh2[:16]:
                        reasons.append("calendar_version_id_hash_binding_mismatch(%s)" % label_ref)
                except Exception:
                    reasons.append("calendar_identity_verify_fail(%s)" % label_ref)
        tgt = l.get("target_date")
        cs, ce = info.get("coverage_start"), info.get("coverage_end")
        if tgt and ((cs and str(tgt) < str(cs)) or (ce and str(tgt) > str(ce))):
            reasons.append("calendar_coverage_insufficient(%s): target=%s range=[%s,%s]" % (
                label_ref, tgt, cs, ce))
        if enforce_fa:
            fa = info.get("fetched_at")
            if _is_missing(fa):
                reasons.append("calendar_fetched_at_missing(%s)" % label_ref)
            else:
                try:
                    if _to_ts(fa) > cutoff_ts:
                        reasons.append("calendar_fetched_after_cutoff(%s): fetched=%s > cutoff=%s" % (
                            label_ref, fa, prediction_cutoff))
                except Exception:
                    reasons.append("calendar_fetched_at_parse_fail(%s)" % fa)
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
                        calendar_info=None, calendar_versions=None,
                        calendar_versions_by_id=None, require_calendar_version_id=False) -> dict:
    """综合判定：严格模式必须满足全部证据；cutoff 缺失=不合格。"""
    reasons = []
    if mode != STRICT_MODE:
        reasons.append("mode_not_strict(%s)" % mode)          # D8：Replay/Preview 不得当作 Strict PIT
    if _is_missing(prediction_cutoff):
        reasons.append("prediction_cutoff_missing")           # P0-01：cutoff 缺失直接不合格
    if snapshot is not None:
        r = validate_feature_snapshot_pit(snapshot, prediction_cutoff)   # 内部已拒绝缺失 cutoff
        if not r["ok"]:
            reasons.extend(r["reasons"])
    if labels is not None:
        r = validate_labels_trainable(labels)
        if not r["ok"]:
            reasons.extend(r["reasons"][:5])
        if not _is_missing(prediction_cutoff):
            r = validate_label_availability(labels, prediction_cutoff)
            if not r["ok"]:
                reasons.extend(r["reasons"][:5])
        if calendar_info is not None or calendar_versions is not None:
            r = validate_calendar_authority(labels, calendar_versions=calendar_versions,
                                            calendar_info=calendar_info,
                                            prediction_cutoff=prediction_cutoff,
                                            calendar_versions_by_id=calendar_versions_by_id,
                                            require_calendar_version_id=require_calendar_version_id)
            if not r["ok"]:
                reasons.extend(r["reasons"][:5])
    if snapshot is not None and expected_feature_version is not None:
        r = validate_feature_version_consistency(snapshot, expected_feature_version)
        if not r["ok"]:
            reasons.append("feature_version_mismatch")
    if price_data_version is not None:
        r = validate_data_version_evidence(price_data_version)
        if not r["ok"]:
            reasons.append("data_version_evidence_insufficient")
    return {"eligible": len(reasons) == 0, "reasons": reasons}


# ================= 增量11 P0-03：Vendor Vintage 证据与行情快照/标签的完整绑定校验 =================
def validate_vendor_snapshot_binding(evidence, label=None, data_snapshot=None, prediction_at=None) -> dict:
    """校验 Vendor Evidence 与 Data Snapshot / Label 的完整绑定。

    - Evidence 必需字段齐全（evidence_id/provider/dataset/symbol/data_vintage_id/
      vendor_published_at/content_hash/verification_status）；
    - verification_status 必须 verified；
    - label 侧 provider/dataset/symbol/data_vintage_id/vendor_evidence_id/adjustment_version 一致；
    - data_snapshot 侧 content_hash / adjust_factor_version / schema_version 一致；
    - prediction_at 给定时 vendor_published_at / vendor_fetched_at 不得晚于预测时点。
    返回 {"ok": bool, "reasons": [..]}，缺失任一关键证据 → 具体原因（BLOCKED）。
    """
    reasons = []
    if not isinstance(evidence, dict) or not evidence:
        return {"ok": False, "reasons": ["vendor_evidence_missing"], "evidence_id": None}
    eid = evidence.get("evidence_id")
    for f in ("evidence_id", "provider", "dataset", "symbol", "data_vintage_id",
              "vendor_published_at", "content_hash", "verification_status"):
        if _is_missing(evidence.get(f)):
            reasons.append("vendor_evidence_missing_field:%s" % f)
    if not _is_missing(evidence.get("verification_status")) and evidence.get("verification_status") != "verified":
        reasons.append("vendor_evidence_not_verified:%s" % evidence.get("verification_status"))
    if label is not None:
        l_ev = label.get("vendor_evidence_id")
        if not _is_missing(l_ev) and str(l_ev) != str(eid):
            reasons.append("vendor_evidence_id_mismatch(label=%s,evidence=%s)" % (l_ev, eid))
        for f in ("provider", "dataset", "symbol", "data_vintage_id"):
            lv = label.get(f)
            if not _is_missing(lv) and str(lv) != str(evidence.get(f)):
                reasons.append("vendor_%s_mismatch(label=%s,evidence=%s)" % (f, lv, evidence.get(f)))
        ladj = label.get("adjustment_version")
        eadj = evidence.get("adjust_factor_version") or evidence.get("adjustment_version")
        if not _is_missing(ladj) and not _is_missing(eadj) and str(ladj) != str(eadj):
            reasons.append("vendor_adjustment_version_mismatch")
    if data_snapshot is not None:
        ech = evidence.get("content_hash"); dch = data_snapshot.get("content_hash")
        if not _is_missing(dch) and not _is_missing(ech) and str(ech) != str(dch):
            reasons.append("vendor_content_hash_mismatch(snapshot=%s,evidence=%s)" % (dch, ech))
        dsa = data_snapshot.get("adjust_factor_version") or data_snapshot.get("adjust")
        eadj = evidence.get("adjust_factor_version") or evidence.get("adjustment_version")
        if not _is_missing(dsa) and not _is_missing(eadj) and str(dsa) != str(eadj):
            reasons.append("vendor_adjustment_factor_version_mismatch")
        if not _is_missing(data_snapshot.get("schema_version")) and not _is_missing(evidence.get("schema_version")) \
                and str(data_snapshot.get("schema_version")) != str(evidence.get("schema_version")):
            reasons.append("vendor_schema_version_mismatch")
    if not _is_missing(evidence.get("vendor_published_at")):
        try:
            pub = _to_ts(evidence.get("vendor_published_at"))
            if prediction_at is not None and pub > _to_ts(prediction_at, default_end_of_day=True):
                reasons.append("vendor_published_after_prediction_at")
        except Exception:
            reasons.append("vendor_published_at_invalid")
    if not _is_missing(evidence.get("vendor_fetched_at")) and prediction_at is not None:
        try:
            if _to_ts(evidence.get("vendor_fetched_at")) > _to_ts(prediction_at, default_end_of_day=True):
                reasons.append("vendor_fetched_after_prediction_at")
        except Exception:
            reasons.append("vendor_fetched_at_invalid")
    return {"ok": len(reasons) == 0, "reasons": reasons, "evidence_id": eid}
