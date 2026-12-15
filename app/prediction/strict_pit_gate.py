"""统一 Strict PIT 门禁（第五轮增量4A · 完整内容指纹 + 独立 PIT 时间验证）。

最高原则（不可妥协）：
- 任何无法证明在历史样本预测时点真实可获得的数据，都不得进入 Strict PIT 训练集；
- 任何未经完整验证的数据集，都不得被模型训练入口接受。

本模块是训练数据准入的**唯一**权威接口：
  - strict_gate(obj, mode) -> 不可变门禁结果（含完整内容指纹 / checks / failure_reasons）；
  - assert_training_dataset(obj, mode) -> 门禁不通过则抛 StrictPITGateError；
  - verify_pit_times(obj) -> **独立**逐样本验证时间关系（不信任 pit_validation_status）；
  - fingerprint 覆盖 feature/label 数值、各内容 hash、时间证据、日历身份、vendor 证据、schema/计算版本；
  - 门禁**不依赖**调用者传入 strict_pit_eligible=True；任何篡改/复用/伪造都会因重算指纹/时间验证失败而拒绝。

obj 可为 dataset（build_training_dataset_from_store 产出）或严格训练矩阵（strict_training_matrix 产出）；
二者样本均需携带相应证据字段（矩阵额外携带 feature_values / label_values）。
"""
from __future__ import annotations

import hashlib
import json
import time

STRICT_PIT = "STRICT_PIT"
PREVIEW = "PREVIEW"
REPLAY = "REPLAY"
_ALLOWED_MODES = (STRICT_PIT, PREVIEW, REPLAY)
GATE_VERSION = "strict_pit_gate_v2"
_TZ = "Asia/Shanghai"

# 无法证明可获得时点的时间字段（缺失/非法 → 拒绝）
_TS_FIELDS = ("sample_prediction_at",)


class StrictPITGateError(RuntimeError):
    """训练数据集未通过 Strict PIT 门禁。"""


def _is_blank(x) -> bool:
    return x is None or (isinstance(x, str) and x.strip() == "")


def _parse_ts(x):
    """解析为带时区 Timestamp（Asia/Shanghai）；缺失/非法抛异常。"""
    if _is_blank(x):
        raise ValueError("missing_time")
    import pandas as pd
    s = str(x).strip()
    ts = pd.Timestamp(s)          # 解析失败抛异常
    if ts.tzinfo is None:
        ts = ts.tz_localize(_TZ)
    else:
        ts = ts.tz_convert(_TZ)
    return ts


def _canon(v):
    """确定性规范化（用于 canonical JSON 指纹）：dict 排序、float 全精度。"""
    if isinstance(v, dict):
        return {str(k): _canon(v[k]) for k in sorted(v.keys())}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, float):
        return repr(v)
    return v


def _sample_fingerprint_fields(s):
    """单样本指纹字段（完整内容，非仅 id）——覆盖增量4A任务2要求的全部项。"""
    return [
        s.get("sample_id"), s.get("symbol"), s.get("anchor_date"), s.get("horizon"),
        s.get("sample_prediction_at"), s.get("training_cutoff"),
        s.get("feature_snapshot_id"), s.get("source_data_snapshot_id"), s.get("label_id"),
        s.get("calendar_version_id"), s.get("pit_validation_status"), s.get("source_data_pit_status"),
        s.get("feature_snapshot_available_at"), s.get("source_data_available_at"),
        s.get("source_data_fetched_at"), s.get("calendar_fetched_at"), s.get("label_available_at"),
        s.get("target_date"),
        _canon(s.get("per_feature_available_at_evidence") or {}),
        _canon(s.get("feature_values") or {}),
        _canon(s.get("label_values") or {}),
        s.get("source_data_content_hash"), s.get("feature_snapshot_content_hash"),
        s.get("calendar_content_hash"),
        _canon(s.get("vendor_vintage_evidence") or {}),
        s.get("feature_schema_version"), s.get("label_calculation_version"),
        list(s.get("validation_errors") or []),
    ]


def dataset_fingerprint(obj) -> str:
    """**完整内容指纹**：确定性 canonical JSON + 完整 SHA-256。覆盖数值/证据/hash/版本。"""
    samples = obj.get("samples") or []
    rows = [_sample_fingerprint_fields(s) for s in samples]
    payload = {
        "gate_version": GATE_VERSION,
        "training_cutoff": obj.get("training_cutoff"),
        "prediction_cutoff": obj.get("prediction_cutoff"),
        "pit_mode": obj.get("pit_mode"),
        "dataset_complete": obj.get("dataset_complete"),
        "excluded_count": obj.get("excluded_count"),
        "feature_schema_version": obj.get("feature_schema_version"),
        "label_calculation_version": obj.get("label_calculation_version"),
        "matrix_fingerprint": obj.get("matrix_fingerprint"),
        "rows": [_canon(r) for r in rows],   # 保持顺序（X/Y 顺序一致性）
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify_pit_times(obj):
    """**独立**逐样本验证 PIT 时间关系（不信任 pit_validation_status）。返回 reasons 列表。"""
    reasons = []
    training_cutoff = obj.get("training_cutoff")
    for s in (obj.get("samples") or []):
        sid = s.get("sample_id")
        try:
            sp = _parse_ts(s.get("sample_prediction_at"))
        except Exception as e:
            reasons.append("sample_prediction_at_invalid(%s):%s" % (sid, type(e).__name__))
            continue
        tc = s.get("training_cutoff") if not _is_blank(s.get("training_cutoff")) else training_cutoff
        # 1) 原始行情可获得时间 <= sample_prediction_at
        src_avail = s.get("source_data_available_at") or s.get("source_data_fetched_at")
        if _is_blank(src_avail):
            reasons.append("source_data_available_at_missing(%s)" % sid)
        else:
            try:
                if _parse_ts(src_avail) > sp:
                    reasons.append("source_data_after_sample_prediction_at(%s)" % sid)
            except Exception:
                reasons.append("source_data_available_at_invalid(%s)" % sid)
        # 2) 特征快照 available_at <= sample_prediction_at
        fa = s.get("feature_snapshot_available_at")
        if _is_blank(fa):
            reasons.append("feature_snapshot_available_at_missing(%s)" % sid)
        else:
            try:
                if _parse_ts(fa) > sp:
                    reasons.append("feature_after_sample_prediction_at(%s)" % sid)
            except Exception:
                reasons.append("feature_snapshot_available_at_invalid(%s)" % sid)
        # 3) 逐特征证据 <= sample_prediction_at
        per = s.get("per_feature_available_at_evidence") or {}
        if not per:
            reasons.append("per_feature_evidence_missing(%s)" % sid)
        for feat, a in per.items():
            if _is_blank(a):
                reasons.append("per_feature_available_missing(%s:%s)" % (sid, feat))
            else:
                try:
                    if _parse_ts(a) > sp:
                        reasons.append("per_feature_after_sample_prediction_at(%s:%s)" % (sid, feat))
                except Exception:
                    reasons.append("per_feature_available_invalid(%s:%s)" % (sid, feat))
        # 4) label_available_at <= training_cutoff
        la = s.get("label_available_at")
        if _is_blank(la):
            reasons.append("label_available_at_missing(%s)" % sid)
        elif _is_blank(tc):
            reasons.append("training_cutoff_missing(%s)" % sid)
        else:
            try:
                if _parse_ts(la) > _parse_ts(tc):
                    reasons.append("label_after_training_cutoff(%s)" % sid)
            except Exception:
                reasons.append("label_available_at_invalid(%s)" % sid)
        # 5) target_date > sample_prediction_at
        tgt = s.get("target_date")
        if _is_blank(tgt):
            reasons.append("target_date_missing(%s)" % sid)
        else:
            try:
                if _parse_ts(tgt) <= sp:
                    reasons.append("target_not_after_sample_prediction_at(%s)" % sid)
            except Exception:
                reasons.append("target_date_invalid(%s)" % sid)
        # 6) calendar_fetched_at <= sample_prediction_at
        cf = s.get("calendar_fetched_at")
        if _is_blank(cf):
            reasons.append("calendar_fetched_at_missing(%s)" % sid)
        else:
            try:
                if _parse_ts(cf) > sp:
                    reasons.append("calendar_after_sample_prediction_at(%s)" % sid)
            except Exception:
                reasons.append("calendar_fetched_at_invalid(%s)" % sid)
        # 7) vendor_published_at (若声明) <= sample_prediction_at
        vv = s.get("vendor_vintage_evidence") or {}
        vp = vv.get("vendor_published_at") if isinstance(vv, dict) else None
        if not _is_blank(vp):
            try:
                if _parse_ts(vp) > sp:
                    reasons.append("vendor_published_after_sample_prediction_at(%s)" % sid)
            except Exception:
                reasons.append("vendor_published_at_invalid(%s)" % sid)
    return reasons


def strict_gate(obj, mode=STRICT_PIT) -> dict:
    """执行 Strict PIT 门禁（含完整指纹 + 独立时间验证），返回不可变结果。"""
    checks, reasons = [], []

    def add(name, ok, reason=None):
        checks.append({"name": name, "ok": bool(ok), "reason": (None if ok else reason)})
        if not ok:
            reasons.append(reason or name)

    if not isinstance(obj, dict):
        return {"gate_version": GATE_VERSION, "gate_passed": False, "mode": mode,
                "dataset_fingerprint": None, "sample_count": 0, "eligible_sample_count": 0,
                "rejected_sample_count": 0,
                "checks": [{"name": "dataset_is_dict", "ok": False, "reason": "dataset_not_dict"}],
                "failure_reasons": ["dataset_not_dict"], "pit_time_failures": [],
                "strict_gate_status": "failed", "strict_gate_verified_at": time.time()}

    samples = obj.get("samples") or []
    excluded = int(obj.get("excluded_count") or 0)

    add("mode_is_strict", mode == STRICT_PIT, "mode_not_strict:%s" % mode)
    add("pit_mode_strict", obj.get("pit_mode") == "strict_point_in_time",
        "pit_mode_not_strict:%s" % obj.get("pit_mode"))
    add("dataset_complete", obj.get("dataset_complete") is True,
        "dataset_incomplete:%s" % obj.get("dataset_status"))
    add("training_cutoff_present", not _is_blank(obj.get("training_cutoff")), "training_cutoff_missing")
    add("no_excluded_samples", excluded == 0, "excluded_samples=%d" % excluded)
    add("has_samples", len(samples) > 0, "sample_count=0")

    bad = []
    any_skipped = False
    for s in samples:
        sid = s.get("sample_id")
        if s.get("pit_validation_status") != "passed":
            bad.append([sid, "pit_not_passed"])
        if (s.get("validation_errors") or []):
            bad.append([sid, "has_validation_errors"])
        if _is_blank(s.get("sample_prediction_at")):
            bad.append([sid, "sample_prediction_at_missing"])
        sd_status = s.get("source_data_pit_status")
        if sd_status == "skipped":
            any_skipped = True
            bad.append([sid, "source_data_pit_skipped"])
        elif sd_status != "passed":
            bad.append([sid, "source_data_pit_%s" % sd_status])
        if _is_blank(s.get("calendar_version_id")):
            bad.append([sid, "calendar_version_id_missing"])
    add("all_samples_marked_passed", len(bad) == 0, "bad_samples=%s" % (bad[:5],))
    add("no_skipped_pit", not any_skipped, "source_data_pit_skipped")

    # 独立 PIT 时间验证（不信任 pit_validation_status）
    pit_fail = verify_pit_times(obj)
    add("independent_pit_time_check", len(pit_fail) == 0, "pit_time_failures=%s" % (pit_fail[:5],))

    gate_passed = all(c["ok"] for c in checks)
    return {
        "gate_version": GATE_VERSION,
        "gate_passed": gate_passed,
        "mode": mode,
        "dataset_fingerprint": dataset_fingerprint(obj),
        "sample_count": len(samples),
        "eligible_sample_count": len(samples),
        "rejected_sample_count": excluded,
        "checks": checks,
        "pit_time_failures": pit_fail[:20],
        "failure_reasons": [] if gate_passed else reasons,
        "strict_gate_status": "passed" if gate_passed else "failed",
        "strict_gate_verified_at": time.time(),
    }


def assert_training_dataset(obj, mode=STRICT_PIT) -> dict:
    """训练入口唯一准入接口：按当前内容**重算**门禁 + 校验指纹；未过即抛错（fail-closed）。"""
    recomputed = strict_gate(obj, mode=mode)
    if not recomputed["gate_passed"]:
        raise StrictPITGateError(
            "training data failed Strict PIT gate: %s" % (recomputed.get("failure_reasons"),))
    stored = obj.get("strict_gate")
    if isinstance(stored, dict) and stored.get("dataset_fingerprint") not in (None, recomputed["dataset_fingerprint"]):
        raise StrictPITGateError("strict_gate fingerprint mismatch: content changed since gate (fail-closed)")
    return recomputed
