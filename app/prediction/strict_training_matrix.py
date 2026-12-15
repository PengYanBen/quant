"""严格训练矩阵构建（第五轮增量4A · 任务1）。

职责：**只能**从 Phase 1 已持久化的历史快照构建 X/y 训练矩阵，可追溯到原始数据库记录；
禁止从当前行情 DataFrame 重新生成历史训练样本。

- feature_values 由 feature_snapshot_id 读取；
- 标签数值由 label_id 读取；
- 行情证据由 source_data_snapshot_id 读取（通过 strict 样本携带的证据字段）；
- 保留 symbol/anchor_date/horizon/training_cutoff/sample_prediction_at、feature schema、label 计算版本；
- 缺任意必要证据 / NaN / Infinity / 非法数值 / X/Y 行数或顺序不一致 → 拒绝；
- 生成可被 strict_pit_gate 校验的完整内容指纹。
"""
from __future__ import annotations

import hashlib
import json
import math

from . import phase1_store

MATRIX_VERSION = "strict_training_matrix_v1"


class TrainingMatrixError(RuntimeError):
    """训练矩阵构建失败（证据缺失 / 数值非法 / 对齐失败等）。"""


def _bad_number(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return True
    return math.isnan(f) or math.isinf(f)


def matrix_fingerprint(X, y, columns, sample_ids, training_cutoff) -> str:
    """确定性矩阵指纹（X/y 全精度 + 列 + 样本顺序 + 截止时点）。"""
    payload = {
        "v": MATRIX_VERSION,
        "columns": list(columns),
        "X": [repr(float(a)) for row in X for a in row],
        "y": [repr(float(a)) for a in y],
        "sample_ids": list(sample_ids),
        "training_cutoff": training_cutoff,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_matrix_from_samples(samples, snapshot_map, label_map) -> dict:
    """由 strict 样本 + {snapshot_id: snapshot} + {label_id: label} 构建 X/y 矩阵。

    纯函数（可用构造数据单元测试）。任何证据缺失 / 数值非法 / 列或行不对齐 → TrainingMatrixError。
    """
    rows, X, y, sample_ids = [], [], [], []
    columns = None
    for s in (samples or []):
        fsid = s.get("feature_snapshot_id")
        lid = s.get("label_id")
        dsid = s.get("source_data_snapshot_id")
        if not fsid or not lid or not dsid:
            raise TrainingMatrixError("sample_evidence_ids_missing")  # 必须可追溯到 DB 记录
        snap = snapshot_map.get(str(fsid))
        lab = label_map.get(str(lid))
        if snap is None:
            raise TrainingMatrixError("feature_snapshot_not_found:%s" % fsid)
        if lab is None:
            raise TrainingMatrixError("label_not_found:%s" % lid)
        fv = snap.get("feature_values") or {}
        if not fv:
            raise TrainingMatrixError("feature_values_empty:%s" % fsid)
        cols = sorted(fv.keys())
        if columns is None:
            columns = cols
        elif cols != columns:
            raise TrainingMatrixError("feature_columns_mismatch:%s" % fsid)
        xrow = []
        for c in columns:
            v = fv.get(c)
            if _bad_number(v):
                raise TrainingMatrixError("bad_feature_value:%s:%s" % (fsid, c))
            xrow.append(float(v))
        yv = lab.get("adjusted_return", lab.get("raw_return"))
        if yv is None or _bad_number(yv):
            raise TrainingMatrixError("bad_label_value:%s" % lid)
        row = dict(s)  # 保留样本全部证据字段（供 gate verify_pit_times 独立校验）
        row["feature_values"] = {c: float(fv[c]) for c in columns}
        row["label_values"] = {"adjusted_return": float(yv)}
        row["feature_schema_version"] = snap.get("feature_schema_version") or snap.get("feature_version")
        row["label_calculation_version"] = lab.get("calculation_version")
        rows.append(row)
        X.append(xrow)
        y.append(float(yv))
        sample_ids.append(s.get("sample_id"))
    if not rows:
        raise TrainingMatrixError("no_samples")
    # X/Y 严格对齐
    if len(X) != len(y) or len(X) != len(sample_ids):
        raise TrainingMatrixError("X_y_alignment_mismatch")
    if len(set(sample_ids)) != len(sample_ids):
        raise TrainingMatrixError("duplicate_sample_id")
    tc = rows[0].get("training_cutoff")
    mfp = matrix_fingerprint(X, y, columns, sample_ids, tc)
    return {
        "matrix_version": MATRIX_VERSION,
        "X": X, "y": y, "columns": columns, "sample_ids": sample_ids, "rows": rows,
        "n_rows": len(X),
        "matrix_fingerprint": mfp,
        "training_cutoff": tc,
        "prediction_cutoff": rows[0].get("prediction_cutoff"),
        "feature_schema_version": rows[0].get("feature_schema_version"),
        "label_calculation_version": rows[0].get("label_calculation_version"),
        # 供 strict_pit_gate 使用（与 dataset 同构）
        "samples": rows, "pit_mode": "strict_point_in_time",
        "dataset_complete": True, "excluded_count": 0,
        "feature_columns": columns,
    }


def build_strict_training_matrix(symbol, *, training_cutoff, prediction_cutoff=None, horizon=None,
                                 expected_feature_version=None, signal_time_rule="close") -> dict:
    """正式 Strict 训练矩阵入口：从 phase1 持久化快照构建 X/y 并过 Strict Gate。

    - training_cutoff 缺失 → ValueError；
    - 从 store 读取 feature_snapshots / labels，按 id 精确匹配；
    - 构建矩阵后跑 strict_gate；gate 未过 / 构建失败 → trainable=False（fail-closed，不伪造）。
    """
    from . import phase1_training as pt
    from . import strict_pit_gate as gate

    if training_cutoff is None or (isinstance(training_cutoff, str) and training_cutoff.strip() == ""):
        raise ValueError("training_cutoff 不能为空：正式 Strict 训练矩阵必须提供 training_cutoff")
    res = pt.build_strict_dataset_from_store(
        symbol, training_cutoff=training_cutoff, prediction_cutoff=prediction_cutoff,
        horizon=horizon, expected_feature_version=expected_feature_version, signal_time_rule=signal_time_rule)
    snaps = {str(s.get("snapshot_id")): s for s in phase1_store.list_all_feature_snapshots(symbol=symbol)}
    labels = {str(l.get("label_id")): l for l in phase1_store.get_labels(symbol, limit=1_000_000)}
    try:
        matrix = build_matrix_from_samples(res.get("samples") or [], snaps, labels)
    except TrainingMatrixError as e:
        return {"trainable": False, "X": [], "y": [], "sample_ids": [], "n_rows": 0,
                "matrix_fingerprint": None, "samples": [], "pit_mode": "strict_point_in_time",
                "dataset_complete": False, "excluded_count": 0, "training_cutoff": str(training_cutoff),
                "matrix_build_error": str(e),
                "strict_gate": {"gate_version": gate.GATE_VERSION, "gate_passed": False,
                                "failure_reasons": ["matrix_build_failed:%s" % e],
                                "strict_gate_status": "failed"}}
    matrix["prediction_cutoff"] = res.get("prediction_cutoff")
    g = gate.strict_gate(matrix, mode=gate.STRICT_PIT)
    matrix["strict_gate"] = g
    matrix["trainable"] = bool(g["gate_passed"])
    return matrix


def assert_training_matrix(matrix):
    """训练矩阵准入：过 Strict Gate 且指纹一致，否则抛错（fail-closed）。"""
    from . import strict_pit_gate as gate
    if not isinstance(matrix, dict) or "X" not in matrix or "y" not in matrix:
        raise gate.StrictPITGateError("not a strict training matrix")
    g = gate.assert_training_dataset(matrix, mode=gate.STRICT_PIT)
    if matrix.get("matrix_fingerprint"):
        recomputed = matrix_fingerprint(matrix["X"], matrix["y"], matrix["columns"],
                                        matrix["sample_ids"], matrix.get("training_cutoff"))
        if recomputed != matrix["matrix_fingerprint"]:
            raise gate.StrictPITGateError("matrix_fingerprint mismatch: X/y changed (fail-closed)")
    return g
