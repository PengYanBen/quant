"""统一 Strict PIT 门禁（第五轮增量3）。

最高原则（不可妥协）：
- 任何无法证明在历史样本预测时点真实可获得的数据，都不得进入 Strict PIT 训练集；
- 任何未经完整验证的数据集，都不得被模型训练入口接受。

本模块是训练数据准入的**唯一**权威接口：
  - strict_gate(dataset, mode) -> 不可变门禁结果（含 fingerprint / checks / failure_reasons）；
  - assert_training_dataset(dataset, mode) -> 门禁不通过则抛 StrictPITGateError；
  - 门禁**不依赖**调用者传入 strict_pit_eligible=True；由系统在全部检查通过后生成；
  - 任何试图复用旧 dataset、篡改样本、或把 PREVIEW/REPLAY/legacy 数据集当 Strict 传入，
    都会因重新计算 fingerprint / pit_mode 不符而被拒绝（fail-closed）。
"""
from __future__ import annotations

import hashlib
import json
import time

STRICT_PIT = "STRICT_PIT"
PREVIEW = "PREVIEW"
REPLAY = "REPLAY"
_ALLOWED_MODES = (STRICT_PIT, PREVIEW, REPLAY)
GATE_VERSION = "strict_pit_gate_v1"


class StrictPITGateError(RuntimeError):
    """训练数据集未通过 Strict PIT 门禁。"""


def _is_blank(x) -> bool:
    return x is None or (isinstance(x, str) and x.strip() == "")


def dataset_fingerprint(dataset) -> str:
    """数据集内容指纹：用于验证门禁结果与数据集内容一致、且不可被篡改/替换。"""
    rows = []
    for s in (dataset.get("samples") or []):
        rows.append([s.get("sample_id"), s.get("symbol"), s.get("anchor_date"), s.get("horizon"),
                     s.get("sample_prediction_at"), s.get("label_id"), s.get("feature_snapshot_id"),
                     s.get("source_data_snapshot_id"), s.get("calendar_version_id"),
                     s.get("pit_validation_status"), list(s.get("validation_errors") or []),
                     s.get("source_data_pit_status")])
    payload = {
        "training_cutoff": dataset.get("training_cutoff"),
        "prediction_cutoff": dataset.get("prediction_cutoff"),
        "pit_mode": dataset.get("pit_mode"),
        "dataset_complete": dataset.get("dataset_complete"),
        "excluded_count": dataset.get("excluded_count"),
        "samples": sorted(json.dumps(r, sort_keys=True, default=str) for r in rows),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def strict_gate(dataset, mode=STRICT_PIT) -> dict:
    """对数据集执行 Strict PIT 门禁，返回不可变门禁结果（含指纹与检查明细）。"""
    checks, reasons = [], []

    def add(name, ok, reason=None):
        checks.append({"name": name, "ok": bool(ok), "reason": (None if ok else reason)})
        if not ok:
            reasons.append(reason or name)

    if not isinstance(dataset, dict):
        return {"gate_version": GATE_VERSION, "gate_passed": False, "mode": mode,
                "dataset_fingerprint": None, "sample_count": 0, "eligible_sample_count": 0,
                "rejected_sample_count": 0, "checks": [{"name": "dataset_is_dict", "ok": False,
                "reason": "dataset_not_dict"}], "failure_reasons": ["dataset_not_dict"],
                "strict_gate_status": "failed", "strict_gate_verified_at": time.time()}

    samples = dataset.get("samples") or []
    excluded = int(dataset.get("excluded_count") or 0)

    add("mode_is_strict", mode == STRICT_PIT, "mode_not_strict:%s" % mode)
    add("pit_mode_strict", dataset.get("pit_mode") == "strict_point_in_time",
        "pit_mode_not_strict:%s" % dataset.get("pit_mode"))
    add("dataset_complete", dataset.get("dataset_complete") is True,
        "dataset_incomplete:%s" % dataset.get("dataset_status"))
    add("training_cutoff_present", not _is_blank(dataset.get("training_cutoff")),
        "training_cutoff_missing")
    add("no_excluded_samples", excluded == 0, "excluded_samples=%d" % excluded)
    add("has_samples", len(samples) > 0, "sample_count=0（Strict 数据集可合法为空，但空集不可进入训练）")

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
        if _is_blank(s.get("feature_snapshot_available_at")):
            bad.append([sid, "feature_snapshot_available_at_missing"])
        if not (s.get("per_feature_available_at_evidence") or {}):
            bad.append([sid, "per_feature_available_at_evidence_missing"])
        if _is_blank(s.get("calendar_fetched_at")):
            bad.append([sid, "calendar_fetched_at_missing"])
        if _is_blank(s.get("calendar_version_id")):
            bad.append([sid, "calendar_version_id_missing"])
        if _is_blank(s.get("label_available_at")):
            bad.append([sid, "label_available_at_missing"])
    add("all_samples_pit_passed", len(bad) == 0, "bad_samples=%s" % (bad[:5],))
    add("no_skipped_pit", not any_skipped, "source_data_pit_skipped")

    gate_passed = all(c["ok"] for c in checks)
    return {
        "gate_version": GATE_VERSION,
        "gate_passed": gate_passed,
        "mode": mode,
        "dataset_fingerprint": dataset_fingerprint(dataset),
        "sample_count": len(samples),
        "eligible_sample_count": len(samples),
        "rejected_sample_count": excluded,
        "checks": checks,
        "failure_reasons": [] if gate_passed else reasons,
        "strict_gate_status": "passed" if gate_passed else "failed",
        "strict_gate_verified_at": time.time(),
    }


def assert_training_dataset(dataset, mode=STRICT_PIT) -> dict:
    """模型训练入口唯一准入接口：重新计算门禁并校验指纹，未通过则 fail-closed 抛错。

    不信任 dataset['strict_gate'] 的既有结论——总是按当前内容重算，防止篡改/复用旧门禁结果。
    """
    recomputed = strict_gate(dataset, mode=mode)
    if not recomputed["gate_passed"]:
        raise StrictPITGateError(
            "training dataset failed Strict PIT gate: %s" % (recomputed.get("failure_reasons"),))
    stored = dataset.get("strict_gate")
    if isinstance(stored, dict) and stored.get("dataset_fingerprint") not in (None, recomputed["dataset_fingerprint"]):
        raise StrictPITGateError(
            "strict_gate fingerprint mismatch: dataset content changed since gate (fail-closed)")
    return recomputed
