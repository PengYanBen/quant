"""第五轮增量4A · 严格训练矩阵测试（tests/test_strict_training_matrix.py）。

仅用构造快照/标签做单元测试（非真实供应商证据）：验证 X/y 构建、对齐、NaN/Inf 拒绝、
证据缺失拒绝、指纹稳定与随数值变化、列不一致拒绝、Strict 入口强制 training_cutoff。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import strict_training_matrix as M
from app.prediction import strict_pit_gate as G


def _sample(**over):
    s = {"sample_id": "S1", "symbol": "600519", "anchor_date": "2020-06-01", "horizon": "T+1",
         "sample_prediction_at": "2020-06-01T15:00:00+08:00", "training_cutoff": "2028-12-31",
         "feature_snapshot_id": "F1", "label_id": "L1", "source_data_snapshot_id": "D1",
         "calendar_version_id": "cal-" + "a" * 16, "pit_validation_status": "passed",
         "validation_errors": [], "source_data_pit_status": "passed",
         "feature_snapshot_available_at": "2020-06-01T15:00:00+08:00",
         "source_data_available_at": "2020-06-01T15:00:00+08:00",
         "per_feature_available_at_evidence": {"close": "2020-06-01T15:00:00+08:00"},
         "calendar_fetched_at": "2020-01-01T00:00:00", "label_available_at": "2020-06-02T15:00:00+08:00",
         "target_date": "2020-06-02"}
    s.update(over)
    return s


def _maps():
    snaps = {"F1": {"snapshot_id": "F1", "feature_values": {"close": 10.0, "pe": 15.0}, "feature_version": "v2"}}
    labels = {"L1": {"label_id": "L1", "adjusted_return": 0.02, "calculation_version": "v1"}}
    return snaps, labels


def test_matrix_builds_and_gate_passes():
    snaps, labels = _maps()
    m = M.build_matrix_from_samples([_sample()], snaps, labels)
    assert m["n_rows"] == 1 and m["columns"] == ["close", "pe"]
    assert m["matrix_fingerprint"]
    assert G.strict_gate(m, mode=G.STRICT_PIT)["gate_passed"] is True


def test_matrix_rejects_nan_feature():
    snaps, labels = _maps()
    snaps["F1"]["feature_values"]["close"] = float("nan")
    with pytest.raises(M.TrainingMatrixError):
        M.build_matrix_from_samples([_sample()], snaps, labels)


def test_matrix_rejects_inf_label():
    snaps, labels = _maps()
    labels["L1"]["adjusted_return"] = float("inf")
    with pytest.raises(M.TrainingMatrixError):
        M.build_matrix_from_samples([_sample()], snaps, labels)


def test_matrix_rejects_missing_snapshot():
    snaps, labels = _maps()
    snaps.clear()
    with pytest.raises(M.TrainingMatrixError):
        M.build_matrix_from_samples([_sample()], snaps, labels)


def test_matrix_rejects_missing_evidence_ids():
    snaps, labels = _maps()
    with pytest.raises(M.TrainingMatrixError):
        M.build_matrix_from_samples([_sample(feature_snapshot_id=None)], snaps, labels)


def test_matrix_rejects_column_mismatch():
    snaps, labels = _maps()
    snaps["F2"] = {"snapshot_id": "F2", "feature_values": {"close": 10.0, "rsi": 50.0}, "feature_version": "v2"}
    labels["L2"] = {"label_id": "L2", "adjusted_return": 0.03, "calculation_version": "v1"}
    with pytest.raises(M.TrainingMatrixError):
        M.build_matrix_from_samples(
            [_sample(), _sample(sample_id="S2", feature_snapshot_id="F2", label_id="L2")], snaps, labels)


def test_matrix_fingerprint_stable_and_sensitive():
    snaps, labels = _maps()
    f0 = M.build_matrix_from_samples([_sample()], snaps, labels)["matrix_fingerprint"]
    assert M.build_matrix_from_samples([_sample()], snaps, labels)["matrix_fingerprint"] == f0
    s2, l2 = _maps(); l2["L1"]["adjusted_return"] = 0.05
    assert M.build_matrix_from_samples([_sample()], s2, l2)["matrix_fingerprint"] != f0
    s3, l3 = _maps(); s3["F1"]["feature_values"]["close"] = 11.0
    assert M.build_matrix_from_samples([_sample()], s3, l3)["matrix_fingerprint"] != f0


def test_build_strict_matrix_requires_training_cutoff():
    with pytest.raises(ValueError):
        M.build_strict_training_matrix("600519", training_cutoff=None)
    with pytest.raises(ValueError):
        M.build_strict_training_matrix("600519", training_cutoff="   ")
