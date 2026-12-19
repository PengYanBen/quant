"""概率与区间校准包（含校准证据库 store）。

`get_calibration_evidence` 供 decision_service._resolve_calibration 使用：仅当存在“已验证且未过期”的
校准证据时，才允许把概率标记为 split_conformal_oos_validated（否则 nominal_uncalibrated）。
"""
from . import store
from .store import (get_calibration_evidence, register_evidence, list_evidence,
                    make_evidence_id, init_table as init_calibration_tables,
                    reset_for_tests)

__all__ = ["store", "get_calibration_evidence", "register_evidence", "list_evidence",
           "make_evidence_id", "init_calibration_tables", "reset_for_tests"]
