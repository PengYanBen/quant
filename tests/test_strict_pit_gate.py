"""第五轮增量3 · 统一 Strict PIT 门禁测试（tests/test_strict_pit_gate.py）。

覆盖任务「六、测试」关键反例（构造数据集用于门禁单元测试；非真实供应商证据）：
- training_cutoff 缺失 → 拒绝；
- source_data_check=False / PIT skipped → 不能成为 Strict；
- 原始行情/特征/标签/日历/目标日期 晚于时点（体现为 validation_errors）→ 拒绝；
- dataset_complete=False → 拒绝；
- Preview / Replay / legacy 进入训练 → 拒绝；
- 调用者伪造 strict_pit_eligible / 篡改门禁结果 → 拒绝；
- 空 Strict 集不进入训练；
- 有效 Strict 数据集通过。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import strict_pit_gate as G
from app.prediction import phase1_training as pt


def _sample(**over):
    s = {"sample_id": "S1", "symbol": "600519", "anchor_date": "2020-06-01", "horizon": "T+1",
         "sample_prediction_at": "2020-06-01T15:00:00+08:00", "label_id": "L1",
         "feature_snapshot_id": "F1", "source_data_snapshot_id": "D1",
         "calendar_version_id": "cal-" + "a" * 16, "pit_validation_status": "passed",
         "validation_errors": [], "source_data_pit_status": "passed",
         "feature_snapshot_available_at": "2020-06-01T15:00:00+08:00",
         "per_feature_available_at_evidence": {"close": "2020-06-01T15:00:00+08:00"},
         "calendar_fetched_at": "2020-01-01T00:00:00", "label_available_at": "2020-06-02T15:00:00+08:00",
         "source_data_available_at": "2020-06-01T15:00:00+08:00", "target_date": "2020-06-02"}
    s.update(over)
    return s


def _dataset(samples=None, **over):
    d = {"samples": samples if samples is not None else [_sample()],
         "excluded_count": 0, "dataset_complete": True, "pit_mode": "strict_point_in_time",
         "training_cutoff": "2028-12-31", "prediction_cutoff": "2028-12-31", "dataset_status": "complete"}
    d.update(over)
    return d


# ---- 门禁正向 ----
def test_gate_valid_dataset_passes():
    g = G.strict_gate(_dataset(), mode=G.STRICT_PIT)
    assert g["gate_passed"] is True, g["failure_reasons"]
    assert g["dataset_fingerprint"] and g["gate_version"] == G.GATE_VERSION


# ---- 模式 / 完整性 ----
def test_gate_preview_mode_rejected():
    g = G.strict_gate(_dataset(), mode=G.PREVIEW)
    assert g["gate_passed"] is False


def test_gate_dataset_complete_false_rejected():
    assert G.strict_gate(_dataset(dataset_complete=False), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_training_cutoff_missing_rejected():
    g = G.strict_gate(_dataset(training_cutoff=None), mode=G.STRICT_PIT)
    assert g["gate_passed"] is False and any("training_cutoff" in r for r in g["failure_reasons"])


def test_gate_excluded_samples_rejected():
    assert G.strict_gate(_dataset(excluded_count=2), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_empty_dataset_not_trainable():
    assert G.strict_gate(_dataset(samples=[]), mode=G.STRICT_PIT)["gate_passed"] is False


# ---- source_data_check=False / skipped PIT ----
def test_gate_skipped_source_data_rejected():
    g = G.strict_gate(_dataset([_sample(source_data_pit_status="skipped")]), mode=G.STRICT_PIT)
    assert g["gate_passed"] is False and any("skip" in r.lower() for r in g["failure_reasons"])


# ---- 各 PIT 反例体现为 validation_errors ----
@pytest.mark.parametrize("err", [
    "source_data_fetched_after_sample_prediction_at",   # 原始行情晚于时点
    "feature available_at > sample_prediction_at",      # 特征晚于时点
    "label_future_leak",                                # 标签晚于 training_cutoff
    "target_date_not_after_sample_prediction_at",       # target 不晚于时点
    "calendar_fetched_after_cutoff",                    # 日历抓取晚于时点
    "calendar_content_hash_mismatch",                   # 日历 Hash 错
    "calendar_version_id_hash_binding_mismatch",        # 日历 id 与内容不符
    "vendor_vintage_evidence_unavailable",              # Vendor 无真实证据
    "vendor_evidence_content_hash_mismatch",            # Vendor 字段不符
])
def test_gate_sample_validation_error_rejected(err):
    g = G.strict_gate(_dataset([_sample(pit_validation_status="failed", validation_errors=[err])]),
                      mode=G.STRICT_PIT)
    assert g["gate_passed"] is False


# ---- 缺失证据字段 ----
def test_gate_feature_available_missing_rejected():
    assert G.strict_gate(_dataset([_sample(feature_snapshot_available_at=None)]), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_per_feature_evidence_missing_rejected():
    assert G.strict_gate(_dataset([_sample(per_feature_available_at_evidence={})]), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_calendar_fetched_missing_rejected():
    assert G.strict_gate(_dataset([_sample(calendar_fetched_at=None)]), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_calendar_version_id_missing_rejected():
    assert G.strict_gate(_dataset([_sample(calendar_version_id=None)]), mode=G.STRICT_PIT)["gate_passed"] is False


def test_gate_sample_prediction_at_missing_rejected():
    assert G.strict_gate(_dataset([_sample(sample_prediction_at=None)]), mode=G.STRICT_PIT)["gate_passed"] is False


# ---- assert_training_dataset：训练入口唯一准入口径 ----
def test_assert_rejects_preview_dataset():
    with pytest.raises(G.StrictPITGateError):
        G.assert_training_dataset(_dataset(), mode=G.PREVIEW)


def test_assert_rejects_legacy_pit_mode():
    with pytest.raises(G.StrictPITGateError):
        G.assert_training_dataset(_dataset(pit_mode="legacy_single_cutoff"), mode=G.STRICT_PIT)


def test_assert_rejects_replay_pit_mode():
    with pytest.raises(G.StrictPITGateError):
        G.assert_training_dataset(_dataset(pit_mode="current_model_replay"), mode=G.STRICT_PIT)


def test_assert_pass_valid():
    g = G.assert_training_dataset(_dataset(), mode=G.STRICT_PIT)
    assert g["gate_passed"] is True


def test_assert_fingerprint_tamper_detected():
    d = _dataset()
    d["strict_gate"] = G.strict_gate(d, mode=G.STRICT_PIT)   # 记录门禁结果
    d["samples"].append(_sample(sample_id="S2"))             # 篡改内容
    with pytest.raises(G.StrictPITGateError):                # 原 fingerprint 失效
        G.assert_training_dataset(d, mode=G.STRICT_PIT)


def test_assert_rejects_caller_forged_eligibility():
    d = _dataset(pit_mode="legacy_single_cutoff")
    d["strict_pit_eligible"] = True
    d["strict_gate"] = {"gate_passed": True, "dataset_fingerprint": "forged"}
    with pytest.raises(G.StrictPITGateError):
        G.assert_training_dataset(d, mode=G.STRICT_PIT)


# ---- 正式 Strict 入口强制 training_cutoff ----
def test_build_strict_dataset_requires_training_cutoff():
    with pytest.raises(ValueError):
        pt.build_strict_dataset_from_store("600519", training_cutoff=None)
    with pytest.raises(ValueError):
        pt.build_strict_dataset_from_store("600519", training_cutoff="   ")
