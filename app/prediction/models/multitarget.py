"""增量7/8 / P0-01：Strict PIT 多目标分位模型 —— 训练 → 持久化 → Reload → 预测 闭环。

目标：high / low / close 三目标 × P10/P25/P50/P75/P90 五分位 = 15 个分位回归模型。

★ 本轮（round3 审查修复）关键变更：
  - 模型产物按用途隔离：``ModelArtifactRegistry(purpose=production|backtest|fixture)``，
    各自独立目录与 latest 指针；生产 load 只接受 purpose=production 且拒绝 dataset_source=frame_fixture，
    生产 save 也拒绝把 frame_fixture 数据集存成生产产物。杜绝回测/夹具产物污染生产模型。
  - 新增 ``build_multitarget_dataset_from_store()``：生产严格多目标数据集的正式入口。
    当前 phase1 仅持久化 close 单目标标签、无 high/low/close 三目标快照标签 →
    如实返回 BLOCKED（fail-closed），绝不补造、绝不用 fixture 冒充生产。

数据来源（两种，均强制「无未来泄漏」）：
  1) 工程链路 / 测试夹具：``build_dataset_from_frame(df, ..., fixture_mode=True)``（source=frame_fixture，仅测试）
  2) 生产 Strict PIT：``build_multitarget_dataset_from_store()``（真实快照标签缺失→BLOCKED）
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from .. import feature_engineering as fe
from .. import config as pconfig
from ._common import build_price_targets, QuantileCrossError, QKEYS

TARGETS = ("high", "low", "close")
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
LABEL_SCHEMA_VERSION = "multitarget_label_v1"
DATASET_VERSION = "multitarget_dataset_v1"
ARTIFACT_MANIFEST_VERSION = 1
VALID_PURPOSES = ("production", "backtest", "fixture")


class DatasetError(RuntimeError):
    """多目标训练数据集构建/校验失败。"""


class ArtifactError(RuntimeError):
    """模型产物保存/加载失败。"""


# ---------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------
def _bad(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return True
    return (f != f) or (f in (float("inf"), float("-inf")))


def _feature_columns():
    try:
        return list(fe.feature_columns())
    except Exception:
        return list(getattr(fe, "FEATURE_COLUMNS", []))


def _feature_schema_version():
    return str(getattr(fe, "FEATURE_SCHEMA_VERSION", "v1"))


def _deps_versions():
    out = {}
    for m in ("lightgbm", "xgboost", "numpy", "pandas", "scikit-learn"):
        try:
            out[m] = getattr(__import__(m), "__version__", "?")
        except Exception:
            out[m] = None
    return out


def _objective_of(kind) -> str:
    return "quantile" if kind == "lightgbm" else "reg:quantileerror"


def matrix_fingerprint(X, y, columns, sample_ids, training_cutoff) -> str:
    payload = {
        "v": DATASET_VERSION, "columns": list(columns),
        "X": [repr(float(a)) for row in X for a in row],
        "y": {t: [repr(float(a)) for a in y[t]] for t in TARGETS},
        "ids": [str(s) for s in sample_ids], "cutoff": str(training_cutoff),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def assert_dataset(dataset) -> bool:
    """结构 + 指纹校验：三目标齐全、等长、无重复样本、指纹可重算一致（篡改即拒绝）。"""
    if not isinstance(dataset, dict):
        raise DatasetError("not_a_dataset")
    for k in ("X", "y", "columns", "sample_ids", "training_cutoff", "matrix_fingerprint"):
        if k not in dataset:
            raise DatasetError("missing_%s" % k)
    if not isinstance(dataset["y"], dict) or set(dataset["y"].keys()) != set(TARGETS):
        raise DatasetError("targets_incomplete")
    n = len(dataset["X"])
    if n < 1:
        raise DatasetError("empty_training_matrix")
    for t in TARGETS:
        if len(dataset["y"][t]) != n:
            raise DatasetError("target_length_mismatch:%s" % t)
    if len(dataset["sample_ids"]) != n:
        raise DatasetError("sample_ids_length_mismatch")
    if len(set(dataset["sample_ids"])) != n:
        raise DatasetError("duplicate_sample_id")
    fp = matrix_fingerprint(dataset["X"], dataset["y"], dataset["columns"],
                            dataset["sample_ids"], dataset["training_cutoff"])
    if fp != dataset["matrix_fingerprint"]:
        raise DatasetError("matrix_fingerprint_mismatch")
    return True


# ---------------------------------------------------------------
# 数据集构建（工程链路 / 测试夹具）
# ---------------------------------------------------------------
def build_dataset_from_frame(df, *, symbol, training_cutoff, prediction_cutoff=None,
                             fixture_mode=False, min_samples=120, allow_non_qfq=False,
                             horizon="T+1") -> dict:
    """从价格帧因果构建三目标多目标训练数据集（**仅**工程链路 / 测试夹具）。

    强制无未来泄漏：仅在 anchor_date（特征日）与 target_date（下一日，标签日）都 <= training_cutoff 时纳入。
    ``fixture_mode`` 必须显式为 True，以明确标注这不是真实不可变快照/Vendor Vintage。
    """
    if not fixture_mode:
        raise DatasetError("build_dataset_from_frame 仅用于工程链路/测试夹具(fixture_mode=True)；"
                           "生产严格训练必须使用 build_multitarget_dataset_from_store()")
    if training_cutoff is None or str(training_cutoff).strip() == "":
        raise ValueError("training_cutoff 不能为空")
    if df is None or len(df) < 2:
        raise DatasetError("empty_frame")
    attrs = dict(getattr(df, "attrs", {}) or {})
    adj = str(attrs.get("adjust") or "").lower()
    if adj and adj != "qfq" and not allow_non_qfq:
        raise DatasetError("adjust_not_qfq(%s)" % adj)
    cols = _feature_columns()
    feats = fe.build_features(df).reset_index(drop=True)
    labels = fe.build_labels(df).reset_index(drop=True)
    miss = [c for c in cols if c not in feats.columns]
    if miss:
        raise DatasetError("feature_columns_missing:%s" % ",".join(miss[:5]))
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    cutoff = str(training_cutoff)
    rows = []
    for i in range(len(df) - 1):
        if dates[i] > cutoff:              # 特征日超过截止
            continue
        if dates[i + 1] > cutoff:          # 标签目标日超过截止 → 未来泄漏，剔除
            continue
        lab = labels.iloc[i]
        if any(_bad(lab.get(t)) for t in ("y_high", "y_low", "y_close")):
            continue
        frow = feats.iloc[i]
        if any(_bad(frow.get(c)) for c in cols):
            continue
        rows.append(i)
    if len(rows) < int(min_samples):
        raise DatasetError("insufficient_samples(%d<%d,after_cutoff=%s)" % (len(rows), int(min_samples), cutoff))
    X = [[float(feats.iloc[i][c]) for c in cols] for i in rows]
    y = {"high": [float(labels.iloc[i]["y_high"]) for i in rows],
         "low": [float(labels.iloc[i]["y_low"]) for i in rows],
         "close": [float(labels.iloc[i]["y_close"]) for i in rows]}
    sample_ids = [dates[i] for i in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise DatasetError("duplicate_sample_id")
    fp = matrix_fingerprint(X, y, cols, sample_ids, cutoff)
    return {
        "dataset_version": DATASET_VERSION, "symbol": str(symbol), "source": "frame_fixture",
        "horizon": str(horizon),
        "X": X, "y": y, "columns": cols, "sample_ids": sample_ids,
        "training_cutoff": cutoff,
        "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
        "feature_schema_version": _feature_schema_version(),
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "n_train": len(rows), "matrix_fingerprint": fp,
        "adjust": adj or "unknown",
        "first_anchor": sample_ids[0], "last_anchor": sample_ids[-1],
        "quantiles": list(QUANTILES), "targets": list(TARGETS),
    }


def build_multitarget_dataset_from_store(symbol, *, horizon_id, training_cutoff,
                                         prediction_cutoff=None, expected_feature_version=None) -> dict:
    """生产严格多目标数据集的正式入口：从 Phase1 不可变快照 / 成熟标签构建三目标数据集。

    当前 phase1 ``label_engine`` 仅持久化 close 单目标标签（target_price/raw_return/adjusted_return），
    没有 high/low/close 三目标快照标签。因此本函数在无真实三目标快照标签时**如实返回 BLOCKED**
    （fail-closed，绝不补造、绝不用 fixture 冒充生产）。当 label_engine 扩展为三目标快照标签后，
    此处即可组装 ValidatedMultiTargetDataset 并过 Strict PIT Gate。
    """
    if training_cutoff is None or str(training_cutoff).strip() == "":
        raise ValueError("training_cutoff 不能为空：正式训练必须提供 training_cutoff")
    if horizon_id is None or str(horizon_id).strip() == "":
        return {"trainable": False, "status": "blocked", "reason": "horizon_id_required"}
    try:
        from .. import phase1_training as pt
        res = pt.build_strict_dataset_from_store(
            symbol, training_cutoff=training_cutoff, prediction_cutoff=prediction_cutoff,
            horizon=horizon_id, expected_feature_version=expected_feature_version)
    except Exception as e:  # noqa
        return {"trainable": False, "status": "blocked",
                "reason": "store_build_error:%s: %s" % (type(e).__name__, e)}
    samples = res.get("samples") or []

    def _has3(s):
        lv = s.get("label_values") or {}
        return all(k in lv for k in ("y_high", "y_low", "y_close"))

    gate = res.get("strict_gate")
    if not samples:
        return {"trainable": False, "status": "blocked",
                "reason": "strict_dataset_empty_or_not_eligible", "strict_gate": gate}
    if not all(_has3(s) for s in samples):
        return {"trainable": False, "status": "blocked",
                "reason": "phase1_multitarget_snapshot_labels_unavailable: label_engine 目前仅 close 单目标标签，"
                          "需扩展 high/low/close 三目标快照标签；生产严格多目标训练暂不可用（不补造、不用 fixture）",
                "strict_gate": gate}
    # 未来：三目标快照标签齐备时，在此组装 X/y_multi 并过 Strict Gate 返回 ValidatedMultiTargetDataset
    return {"trainable": False, "status": "blocked",
            "reason": "multitarget_store_dataset_assembly_pending", "strict_gate": gate}


# ---------------------------------------------------------------
# 训练：15 个分位模型
# ---------------------------------------------------------------
def train_quantile_models(dataset, kind, n_estimators=None) -> dict:
    """训练 high/low/close × 5 分位 = 15 个真实模型；返回 {target: {q: model}}。"""
    assert_dataset(dataset)
    from .machine_learning import gbdt as _gbdt
    Xa = np.asarray(dataset["X"], dtype=float)
    if Xa.shape[0] < 1:
        raise DatasetError("empty_training_matrix")
    models = {}
    for t in TARGETS:
        ya = np.asarray(dataset["y"][t], dtype=float)
        models[t] = {}
        for q in QUANTILES:
            m = _gbdt._make_model(kind, q)
            if n_estimators is not None:
                try:
                    m.set_params(n_estimators=int(n_estimators))
                except Exception:
                    pass
            m.fit(Xa, ya)
            models[t][q] = m
    return models


# ---------------------------------------------------------------
# 模型产物注册表：save / load / validate（按 purpose 隔离）
# ---------------------------------------------------------------
class ModelArtifactRegistry:
    def __init__(self, base_dir=None, purpose="production"):
        if purpose not in VALID_PURPOSES:
            raise ArtifactError("invalid_purpose:%s" % purpose)
        self.base = base_dir or getattr(pconfig, "PREDICTION_MODEL_DIR", None)
        if not self.base:
            raise ArtifactError("no_model_dir")
        self.purpose = purpose

    def _dir(self, code, kind):
        # 用途隔离：<base>/<purpose>/<code>/multitarget_<kind>
        d = os.path.join(self.base, self.purpose, str(code), "multitarget_%s" % kind)
        os.makedirs(d, exist_ok=True)
        return d

    def _artifact_id(self, code, kind, dataset):
        payload = {"code": str(code), "kind": kind, "fp": dataset.get("matrix_fingerprint"),
                   "label_schema": dataset.get("label_schema_version"),
                   "feature_schema": dataset.get("feature_schema_version"),
                   "model_version": str(getattr(pconfig, "PREDICTION_MODEL_VERSION", "v1")),
                   "horizon": dataset.get("horizon"), "purpose": self.purpose,
                   "n": dataset.get("n_train")}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def save(self, code, kind, dataset, models) -> dict:
        if models is None or not isinstance(models, dict) or set(models.keys()) != set(TARGETS):
            raise ArtifactError("no_or_incomplete_models")
        # P0 隔离：禁止把 fixture 数据集存成生产产物
        if self.purpose == "production" and str(dataset.get("source")) == "frame_fixture":
            raise ArtifactError("production_artifact_requires_strict_source: 拒绝将 frame_fixture 数据集保存为生产模型")
        d = self._dir(code, kind)
        aid = self._artifact_id(code, kind, dataset)
        pkl = os.path.join(d, "%s.pkl" % aid)
        mani = os.path.join(d, "%s.json" % aid)
        tmp = pkl + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(models, f)
            f.flush()
            os.fsync(f.fileno())
        with open(tmp, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        os.replace(tmp, pkl)
        manifest = {
            "artifact_manifest_version": ARTIFACT_MANIFEST_VERSION, "artifact_id": aid,
            "symbol": str(code), "model_type": kind, "purpose": self.purpose,
            "horizon": dataset.get("horizon"),
            "targets": list(TARGETS), "quantiles": list(QUANTILES),
            "objective": _objective_of(kind),
            "training_cutoff": dataset.get("training_cutoff"),
            "prediction_cutoff": dataset.get("prediction_cutoff"),
            "matrix_fingerprint": dataset.get("matrix_fingerprint"),
            "feature_schema_version": dataset.get("feature_schema_version"),
            "label_schema_version": dataset.get("label_schema_version"),
            "model_version": str(getattr(pconfig, "PREDICTION_MODEL_VERSION", "v1")),
            "training_sample_count": dataset.get("n_train"),
            "feature_columns": list(dataset.get("columns") or []),
            "dependency_versions": _deps_versions(),
            "pickle_sha256": sha, "created_at": time.time(),
            "dataset_source": dataset.get("source"),
        }
        with open(mani, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        with open(os.path.join(d, "latest.json"), "w", encoding="utf-8") as f:
            json.dump({"artifact_id": aid}, f)
        return manifest

    def load(self, code, kind, expected_fingerprint=None):
        """逐项校验（用途/数据来源/版本/Schema/指纹/pickle SHA-256/结构）后返回 (models, manifest)，否则 None。"""
        d = self._dir(code, kind)
        latest = os.path.join(d, "latest.json")
        if not os.path.exists(latest):
            return None
        try:
            with open(latest, encoding="utf-8") as f:
                aid = json.load(f).get("artifact_id")
        except Exception:
            return None
        if not aid:
            return None
        mani = os.path.join(d, "%s.json" % aid)
        pkl = os.path.join(d, "%s.pkl" % aid)
        if not (os.path.exists(mani) and os.path.exists(pkl)):
            return None
        try:
            with open(mani, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("artifact_manifest_version") != ARTIFACT_MANIFEST_VERSION:
                return None
            if meta.get("purpose") != self.purpose:                       # 用途隔离
                return None
            # 生产用途：拒绝夹具产物 & 要求 Strict 来源标记
            if self.purpose == "production" and str(meta.get("dataset_source")) == "frame_fixture":
                return None
            if meta.get("model_version") != str(getattr(pconfig, "PREDICTION_MODEL_VERSION", "v1")):
                return None
            if meta.get("label_schema_version") != LABEL_SCHEMA_VERSION:
                return None
            if meta.get("feature_schema_version") != _feature_schema_version():
                return None
            if list(meta.get("feature_columns") or []) != _feature_columns():      # 特征 Schema 不匹配 → 拒绝
                return None
            if set(meta.get("targets") or []) != set(TARGETS):
                return None
            if list(meta.get("quantiles") or []) != list(QUANTILES):
                return None
            if meta.get("model_type") == "xgboost" and meta.get("objective") != "reg:quantileerror":
                return None                                                   # 拒绝非分位 objective
            if expected_fingerprint is not None and meta.get("matrix_fingerprint") != expected_fingerprint:
                return None
            with open(pkl, "rb") as f:
                blob = f.read()
            if hashlib.sha256(blob).hexdigest() != meta.get("pickle_sha256"):       # 产物损坏 → 拒绝
                return None
            models = pickle.loads(blob)
            if not isinstance(models, dict) or set(models.keys()) != set(TARGETS):
                return None
            for t in TARGETS:
                if set(models[t].keys()) != set(QUANTILES):
                    return None
            return models, meta
        except Exception:
            return None

    def list(self, code=None):
        out = []
        base = os.path.join(self.base, self.purpose)
        try:
            codes = [str(code)] if code else os.listdir(base)
        except Exception:
            return out
        for c in codes:
            cd = os.path.join(base, str(c))
            if not os.path.isdir(cd):
                continue
            for sub in os.listdir(cd):
                if not sub.startswith("multitarget_"):
                    continue
                sd = os.path.join(cd, sub)
                for fn in os.listdir(sd):
                    if fn.endswith(".json") and fn != "latest.json":
                        try:
                            with open(os.path.join(sd, fn), encoding="utf-8") as f:
                                out.append(json.load(f))
                        except Exception:
                            pass
        return out


# ---------------------------------------------------------------
# 预测
# ---------------------------------------------------------------
def predict(models, X_row, cur_close, rule=None, cross_tol=None):
    """给定一行特征（按 feature_columns 顺序）与现价，输出三目标五档分位价。"""
    Xa = np.asarray(X_row, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa.reshape(1, -1)
    preds = {t: {q: float(models[t][q].predict(Xa)[0]) for q in QUANTILES} for t in TARGETS}
    return build_price_targets(preds, float(cur_close), rule=rule, cross_tol=cross_tol)


def predict_from_frame_last_row(models, manifest, df, rule=None, cross_tol=None):
    feats = fe.build_features(df).reset_index(drop=True)
    cols = list(manifest.get("feature_columns") or [])
    row = [float(feats.iloc[-1][c]) for c in cols]
    cur = float(df["close"].iloc[-1])
    return predict(models, row, cur, rule=rule, cross_tol=cross_tol)


# ---------------------------------------------------------------
# 一站式：训练 + 持久化 + Reload 自校验
# ---------------------------------------------------------------
def train_and_persist_artifact(dataset, code, kind, n_estimators=None, purpose="production"):
    """训练 15 模型 → 保存真实产物（按 purpose 隔离）→ 立即 Reload 校验，返回 (models, manifest)。"""
    assert_dataset(dataset)
    models = train_quantile_models(dataset, kind, n_estimators=n_estimators)
    reg = ModelArtifactRegistry(purpose=purpose)
    manifest = reg.save(code, kind, dataset, models)
    reloaded = reg.load(code, kind, expected_fingerprint=dataset["matrix_fingerprint"])
    if reloaded is None:
        raise ArtifactError("reload_verify_failed: 产物保存后无法通过校验加载")
    return models, manifest
