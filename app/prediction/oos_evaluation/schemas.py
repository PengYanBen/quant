"""增量13.8 · OOS Evaluation 数据结构、状态枚举与记录构造。

字段覆盖规格要求的概念（身份 / 模型 / 预测 / 真实标签 / 指标 / 证据状态），可按现有
Schema 微调但不得删除概念。所有值均为服务器端可核验的评估证据；缺证据一律 BLOCKED。
"""
from __future__ import annotations

import json

# ---- eligibility / oos / evaluation 状态 ----
ELIGIBLE = "ELIGIBLE"          # 通过全部准入条件，可用于统计/正式决策
BLOCKED = "BLOCKED"            # 关键时间/证据无法验证 → 阻断（fail-closed）
REJECTED = "REJECTED"          # 明确不合法（symbol/horizon/标签状态/时间序）→ 拒绝
UNKNOWN = "UNKNOWN"

OOS_VALID = "valid"
OOS_BLOCKED = "blocked"
OOS_MISSING = "missing"

EVAL_EVALUATED = "EVALUATED"
EVAL_NOT_EVALUATED = "NOT_EVALUATED"

# ---- 版本 ----
EVALUATOR_VERSION = "oos_evaluator_v1"
CALCULATION_VERSION = "oos_calculation_v1"

# ---- 证据模式（沿用 prediction_events 语义）----
EVIDENCE_STRICT = "STRICT_PIT"
EVIDENCE_LIVE = "LIVE_OBSERVED"
EVIDENCE_NONE = "NONE"

# ---- 列定义：name -> sqlite 类型 ----
OOS_COLUMN_TYPES = {
    # 身份
    "evaluation_id": "TEXT PRIMARY KEY",
    "prediction_event_id": "TEXT",
    "label_id": "TEXT",
    "symbol": "TEXT",
    "horizon": "TEXT",
    # 模型信息
    "model_name": "TEXT",
    "model_version": "TEXT",
    "model_artifact_id": "TEXT",
    "model_training_cutoff": "TEXT",
    "training_dataset_fingerprint": "TEXT",
    "artifact_purpose": "TEXT",
    "feature_version": "TEXT",
    "feature_schema_version": "TEXT",
    "calibration_version": "TEXT",
    # 预测信息
    "prediction_started_at": "TEXT",
    "prediction_completed_at": "TEXT",
    "prediction_cutoff": "TEXT",
    "prediction_distribution_json": "TEXT",
    "prediction_input_snapshot_id": "TEXT",
    "feature_snapshot_id": "TEXT",
    # 真实标签信息
    "label_date": "TEXT",
    "label_target_date": "TEXT",
    "label_available_at": "TEXT",
    "label_observed_at": "TEXT",
    "label_maturity_status": "TEXT",
    "actual_data_snapshot_id": "TEXT",
    "actual_data_content_hash": "TEXT",
    "actual_provider": "TEXT",
    "actual_vendor_evidence_id": "TEXT",
    "actual_local_capture_evidence_id": "TEXT",
    "actual_ohlc_json": "TEXT",
    "actual_path_metrics_json": "TEXT",
    # 评估指标
    "high_mae": "REAL",
    "low_mae": "REAL",
    "close_mae": "REAL",
    "high_pinball_json": "TEXT",
    "low_pinball_json": "TEXT",
    "close_pinball_json": "TEXT",
    "coverage_50": "REAL",
    "coverage_80": "REAL",
    "interval_width_80": "REAL",
    # P1-04：high/low/close 独立覆盖率与区间宽度
    "high_coverage_50": "REAL",
    "high_coverage_80": "REAL",
    "low_coverage_50": "REAL",
    "low_coverage_80": "REAL",
    "close_coverage_50": "REAL",
    "close_coverage_80": "REAL",
    "high_interval_width_80": "REAL",
    "low_interval_width_80": "REAL",
    "close_interval_width_80": "REAL",
    "path_mae": "REAL",
    "path_mfe": "REAL",
    "path_min_return": "REAL",
    "path_max_return": "REAL",
    "endpoint_return": "REAL",
    "reference_return": "REAL",
    "executable_return": "REAL",
    # 证据及状态
    "pit_status": "TEXT",
    "oos_status": "TEXT",
    "label_status": "TEXT",
    "evaluation_status": "TEXT",
    "eligibility_status": "TEXT",
    "eligibility_reasons_json": "TEXT",
    "validation_evidence_json": "TEXT",
    "evidence_fingerprint": "TEXT",
    "evaluation_attempt_id": "TEXT",
    "evidence_revision": "INTEGER",
    "calculation_version": "TEXT",
    "evaluator_version": "TEXT",
    "is_test_fixture": "INTEGER DEFAULT 0",
    "sample_date": "TEXT",
    "created_at": "REAL",
}

OOS_COLUMNS = list(OOS_COLUMN_TYPES.keys())


def empty_record() -> dict:
    rec = {c: None for c in OOS_COLUMNS}
    rec["is_test_fixture"] = 0
    return rec


def dumps(x):
    try:
        return json.dumps(x, ensure_ascii=False, default=str)
    except Exception:
        return None
