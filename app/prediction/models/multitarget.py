"""增量7/8/9 · P0-01 多目标分位模型 —— 训练 → 持久化 → Reload → 预测 闭环。

high / low / close 三目标 × P10/P25/P50/P75/P90 = 15 个分位回归模型。

增量9 关键变更：
  - Task F：``build_dataset_from_frame`` 真正用**交易日历**计算 T+1/T+3/T+5 目标日（不再用下一行数据），
            不支持的 horizon 直接报错；target_date 必须 <= training_cutoff（无未来泄漏）。
  - Task E：``matrix_fingerprint`` 纳入 provenance（symbol/horizon/schemas/prediction_cutoff/adjust/source），
            稳定排序 + 确定性；``assert_dataset`` 可检测 provenance 篡改。
  - Task D：Production Registry 只接受**已验证数据集**（validation_receipt），并**重算 Strict PIT Gate**
            校验 receipt 指纹；拒绝 frame_fixture/manual/raw_frame 及无 receipt 的数据集；fixture/backtest 与 production 目录隔离。
  - Task C：``build_multitarget_dataset_from_store`` 真实读取 phase1 多目标快照标签 + 特征/行情快照 + vendor vintage + 日历/复权，
            逐样本校验；缺任一证据 → BLOCKED 并返回**样本级失败原因**（真实环境无三目标快照标签/vendor vintage → BLOCKED）。

数据来源：fixture 仅用于测试工程链路；生产必须是带 PIT 证据的不可变快照（缺失→BLOCKED，绝不补造）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import time

import numpy as np
import pandas as pd

from .. import feature_engineering as fe
from .. import config as pconfig
from ._common import build_price_targets, QuantileCrossError, QKEYS

TARGETS = ("high", "low", "close")
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
LABEL_SCHEMA_VERSION = "multitarget_label_v2"
DATASET_VERSION = "multitarget_dataset_v2"
ARTIFACT_MANIFEST_VERSION = 2
VALID_PURPOSES = ("production", "backtest", "fixture")
SUPPORTED_HORIZONS = ("T+1", "T+3", "T+5")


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


def _canon(v):
    if isinstance(v, dict):
        return {str(k): _canon(v[k]) for k in sorted(v.keys())}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, float):
        return repr(v)
    return v


def _parse_horizon_days(horizon) -> int:
    s = str(horizon or "").strip().upper().replace(" ", "")
    m = re.fullmatch(r"T\+?(\d+)", s)
    if not m:
        raise DatasetError("unsupported_horizon:%s (仅支持 T+1/T+3/T+5)" % horizon)
    n = int(m.group(1))
    if n not in (1, 3, 5):
        raise DatasetError("unsupported_horizon:%s (仅支持 T+1/T+3/T+5)" % horizon)
    return n


def matrix_fingerprint(X, y, columns, sample_ids, training_cutoff, provenance=None) -> str:
    payload = {
        "v": DATASET_VERSION, "columns": list(columns),
        "X": [repr(float(a)) for row in X for a in row],
        "y": {t: [repr(float(a)) for a in y[t]] for t in TARGETS},
        "ids": [str(s) for s in sample_ids], "cutoff": str(training_cutoff),
        "provenance": _canon(provenance or {}),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def assert_dataset(dataset) -> bool:
    """结构 + 指纹（含 provenance）校验：三目标齐全、等长、无重复、指纹可重算一致（篡改即拒绝）。"""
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
                            dataset["sample_ids"], dataset["training_cutoff"],
                            dataset.get("provenance"))
    if fp != dataset["matrix_fingerprint"]:
        raise DatasetError("matrix_fingerprint_mismatch")
    return True


def make_validated_dataset(dataset, gate_receipt) -> dict:
    """受控构造：仅当 Strict PIT Gate 通过后由 Store Builder 调用，附加不可伪造成分（receipt）。"""
    if not (isinstance(gate_receipt, dict) and gate_receipt.get("gate_passed")):
        raise DatasetError("cannot_make_validated_dataset: gate_not_passed")
    d = dict(dataset)
    d["_validated"] = True
    d["validation_receipt"] = {
        "gate_version": gate_receipt.get("gate_version"),
        "dataset_fingerprint": gate_receipt.get("dataset_fingerprint"),
        "sample_count": gate_receipt.get("sample_count"),
        "validation_receipt_id": gate_receipt.get("dataset_fingerprint"),
    }
    return d


# ---------------------------------------------------------------
# 数据集构建（工程链路 / 测试夹具）—— Task F：日历 T+N
# ---------------------------------------------------------------
def build_dataset_from_frame(df, *, symbol, training_cutoff, prediction_cutoff=None,
                             fixture_mode=False, min_samples=120, allow_non_qfq=False,
                             horizon="T+1") -> dict:
    """从价格帧因果构建三目标多目标训练数据集（**仅**工程链路 / 测试夹具）。

    真正用交易日历计算 T+1/T+3/T+5 目标日；target_date 必须 <= training_cutoff（避免未来泄漏）；
    目标日缺该股 K 线（停牌/缺失）→ 剔除该样本（不用更晚的下一行替代）。
    """
    if not fixture_mode:
        raise DatasetError("build_dataset_from_frame 仅用于工程链路/测试夹具(fixture_mode=True)；"
                           "生产严格训练必须使用 build_multitarget_dataset_from_store()")
    if training_cutoff is None or str(training_cutoff).strip() == "":
        raise ValueError("training_cutoff 不能为空")
    if df is None or len(df) < 2:
        raise DatasetError("empty_frame")
    N = _parse_horizon_days(horizon)
    attrs = dict(getattr(df, "attrs", {}) or {})
    adj = str(attrs.get("adjust") or "").lower()
    if adj and adj != "qfq" and not allow_non_qfq:
        raise DatasetError("adjust_not_qfq(%s)" % adj)
    from .. import trading_calendar as tcal
    cols = _feature_columns()
    feats = fe.build_features(df).reset_index(drop=True)
    miss = [c for c in cols if c not in feats.columns]
    if miss:
        raise DatasetError("feature_columns_missing:%s" % ",".join(miss[:5]))
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    d2i = {d: k for k, d in enumerate(dates)}
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    cutoff = str(training_cutoff)
    idx_rows, target_dates = [], []
    for i in range(len(df)):
        ad = dates[i]
        if ad > cutoff:
            continue
        try:
            td = tcal.next_trading_day(ad, N)
        except Exception:
            td = None
        if td is None:
            continue
        td = str(td)
        if td > cutoff:          # 目标日必须已成熟（<= 训练截止），否则未来泄漏 → 剔除
            continue
        ti = d2i.get(td)
        if ti is None or ti <= i:   # 目标交易日无该股 K 线（停牌/缺失）→ 剔除，不用更晚 K 线替代
            continue
        ac = float(close[i])
        if _bad(ac) or ac <= 0:
            continue
        yh = math.log(float(high[ti]) / ac)
        yl = math.log(float(low[ti]) / ac)
        yc = math.log(float(close[ti]) / ac)
        if any(_bad(v) for v in (yh, yl, yc)):
            continue
        frow = feats.iloc[i]
        if any(_bad(frow.get(c)) for c in cols):
            continue
        idx_rows.append(i)
        target_dates.append(td)
    if len(idx_rows) < int(min_samples):
        raise DatasetError("insufficient_samples(%d<%d,after_cutoff=%s,horizon=%s)"
                           % (len(idx_rows), int(min_samples), cutoff, horizon))
    X = [[float(feats.iloc[i][c]) for c in cols] for i in idx_rows]
    y = {"high": [], "low": [], "close": []}
    for i, td in zip(idx_rows, target_dates):
        ti = d2i[td]
        ac = float(close[i])
        y["high"].append(math.log(float(high[ti]) / ac))
        y["low"].append(math.log(float(low[ti]) / ac))
        y["close"].append(math.log(float(close[ti]) / ac))
    sample_ids = [dates[i] for i in idx_rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise DatasetError("duplicate_sample_id")
    provenance = {
        "symbol": str(symbol), "horizon": str(horizon), "horizon_days": N,
        "source": "frame_fixture",
        "feature_schema_version": _feature_schema_version(),
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
        "adjust": adj or "unknown",
    }
    fp = matrix_fingerprint(X, y, cols, sample_ids, cutoff, provenance)
    return {
        "dataset_version": DATASET_VERSION, "symbol": str(symbol), "source": "frame_fixture",
        "horizon": str(horizon), "horizon_days": N,
        "X": X, "y": y, "columns": cols, "sample_ids": sample_ids,
        "target_dates": target_dates,
        "training_cutoff": cutoff,
        "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
        "feature_schema_version": _feature_schema_version(),
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "n_train": len(idx_rows), "matrix_fingerprint": fp, "provenance": provenance,
        "adjust": adj or "unknown",
        "first_anchor": sample_ids[0], "last_anchor": sample_ids[-1],
        "quantiles": list(QUANTILES), "targets": list(TARGETS),
    }


# ---------------------------------------------------------------
# Task C：生产严格多目标数据集（从 phase1 Store，带 PIT 证据）
# ---------------------------------------------------------------
def build_multitarget_dataset_from_store(symbol, *, horizon_id, training_cutoff,
                                         prediction_cutoff=None, expected_feature_version=None) -> dict:
    """从 Phase1 Store 读取多目标快照标签 + 特征/行情快照 + vendor vintage + 日历/复权，逐样本 PIT 校验。

    真实环境当前无三目标快照标签 / vendor vintage → 返回 BLOCKED 且给出**样本级失败原因**，
    绝不补造、绝不用 fixture 冒充生产。全部证据齐备且过 Strict PIT Gate 才返回 ValidatedMultiTargetDataset。
    """
    if training_cutoff is None or str(training_cutoff).strip() == "":
        raise ValueError("training_cutoff 不能为空：正式训练必须提供 training_cutoff")
    N = _parse_horizon_days(horizon_id)
    from .. import phase1_store as _ps
    try:
        labels = _ps.list_multitarget_labels(symbol=str(symbol), horizon=str(horizon_id))
    except Exception as e:  # noqa
        return {"trainable": False, "status": "blocked", "reason": "store_read_error:%s" % type(e).__name__,
                "sample_failures": []}
    if not labels:
        return {"trainable": False, "status": "blocked",
                "reason": "no_multitarget_labels_in_store(symbol=%s,horizon=%s): phase1 尚未持久化 "
                          "high/low/close 三目标快照标签（label_engine 目前仅 close 单目标）" % (symbol, horizon_id),
                "sample_failures": []}
    cols = _feature_columns()
    samples, failures = [], []
    for l in labels:
        sid = l.get("symbol"); anc = l.get("anchor_date"); td = l.get("target_date")

        def fail(reason):
            failures.append({"label_id": l.get("label_id"), "anchor_date": anc,
                             "horizon": l.get("horizon"), "reason": reason})

        if str(l.get("horizon", "")).upper() != str(horizon_id).upper():
            fail("horizon_mismatch"); continue
        if l.get("label_status") != "mature":
            fail("label_not_mature:%s" % l.get("label_status")); continue
        if td is None or str(td) > str(training_cutoff):
            fail("target_after_training_cutoff"); continue
        la = l.get("label_available_at")
        if la is None or str(la) > str(training_cutoff):
            fail("label_not_available_before_cutoff"); continue
        fs = _ps.find_feature_snapshots(sid, anc)
        if not fs:
            fail("feature_snapshot_missing"); continue
        fs = fs[0]
        if expected_feature_version and str(fs.get("feature_version")) != str(expected_feature_version):
            fail("feature_version_mismatch"); continue
        dsid = l.get("snapshot_id")
        ds = _ps.get_data_snapshot_content(dsid) if dsid else None
        if not ds:
            fail("data_snapshot_missing"); continue
        vv = _ps.get_vendor_vintage_evidence(l.get("provider") or "unknown", l.get("dataset") or "ohlcv",
                                             sid, l.get("data_vintage_id"))
        if not vv:
            fail("vendor_vintage_evidence_missing"); continue
        if vv.get("verification_status") != "verified":
            fail("vendor_vintage_not_verified"); continue
        vp = vv.get("vendor_published_at")
        sp_at = "%sT15:00:00+08:00" % anc
        try:
            if pd.Timestamp(vp) > pd.Timestamp(sp_at):
                fail("vendor_published_after_prediction_at"); continue
        except Exception:
            fail("vendor_published_at_invalid"); continue
        if not l.get("adjustment_version"):
            fail("adjustment_version_missing"); continue
        if not l.get("calendar_version_id"):
            fail("calendar_version_id_missing"); continue
        fv = fs.get("feature_values") or {}
        if any(c not in fv or _bad(fv.get(c)) for c in cols):
            fail("feature_values_invalid"); continue
        gh = l.get("target_high"); gl = l.get("target_low"); gc = l.get("target_close"); ap = l.get("anchor_price")
        if any(_bad(x) or float(x) <= 0 for x in (gh, gl, gc, ap)):
            fail("target_ohlc_invalid"); continue
        ac = float(ap)
        samples.append({
            "sample_id": l.get("label_id"), "symbol": sid, "anchor_date": anc, "horizon": l.get("horizon"),
            "feature_values": {c: float(fv[c]) for c in cols},
            "label_values": {"high": math.log(float(gh) / ac), "low": math.log(float(gl) / ac),
                             "close": math.log(float(gc) / ac)},
            "target_date": td, "label_available_at": la, "calendar_version_id": l.get("calendar_version_id"),
            "source_data_snapshot_id": dsid,
        })
    if failures:
        return {"trainable": False, "status": "blocked", "reason": "strict_pit_sample_failures",
                "failed_count": len(failures), "eligible_count": len(samples),
                "sample_failures": failures[:20]}
    if len(samples) < 1:
        return {"trainable": False, "status": "blocked", "reason": "no_eligible_samples", "sample_failures": []}
    X = [[s["feature_values"][c] for c in cols] for s in samples]
    y = {t: [s["label_values"][t] for s in samples] for t in TARGETS}
    sample_ids = [s["anchor_date"] for s in samples]
    provenance = {"symbol": str(symbol), "horizon": str(horizon_id), "horizon_days": N,
                  "source": "strict_store", "feature_schema_version": _feature_schema_version(),
                  "label_schema_version": LABEL_SCHEMA_VERSION,
                  "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
                  "label_ids": sorted(str(s["sample_id"]) for s in samples)}
    fp = matrix_fingerprint(X, y, cols, sample_ids, str(training_cutoff), provenance)
    dataset = {
        "dataset_version": DATASET_VERSION, "symbol": str(symbol), "source": "strict_store",
        "horizon": str(horizon_id), "horizon_days": N, "X": X, "y": y, "columns": cols,
        "sample_ids": sample_ids, "training_cutoff": str(training_cutoff),
        "prediction_cutoff": (None if prediction_cutoff is None else str(prediction_cutoff)),
        "feature_schema_version": _feature_schema_version(), "label_schema_version": LABEL_SCHEMA_VERSION,
        "n_train": len(samples), "matrix_fingerprint": fp, "provenance": provenance,
        "samples": samples,
    }
    from .. import strict_pit_gate as _g
    gate = _g.strict_gate(dataset, mode=_g.STRICT_PIT)
    if not gate.get("gate_passed"):
        return {"trainable": False, "status": "blocked", "reason": "strict_gate_failed",
                "gate_failures": gate.get("failure_reasons"), "pit_time_failures": gate.get("pit_time_failures"),
                "sample_failures": []}
    return {"trainable": True, "status": "validated",
            "dataset": make_validated_dataset(dataset, gate), "strict_gate": gate}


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
# 模型产物注册表：save / load / validate（Task D：production 需验证 receipt）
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
        d = os.path.join(self.base, self.purpose, str(code), "multitarget_%s" % kind)
        os.makedirs(d, exist_ok=True)
        return d

    def _verify_receipt(self, dataset):
        """生产用途：必须是 ValidatedMultiTargetDataset 且重算 Strict PIT Gate 通过、receipt 指纹一致。"""
        if str(dataset.get("source")) in ("frame_fixture", "manual", "raw_frame"):
            raise ArtifactError("production_artifact_requires_strict_source: 拒绝 source=%s 数据集存为生产模型"
                                % dataset.get("source"))
        receipt = dataset.get("validation_receipt")
        if not dataset.get("_validated") or not isinstance(receipt, dict):
            raise ArtifactError("production_artifact_requires_validation_receipt")
        from .. import strict_pit_gate as _g
        recomputed = _g.strict_gate(dataset, mode=_g.STRICT_PIT)
        if not recomputed.get("gate_passed"):
            raise ArtifactError("production_gate_reverify_failed:%s" % (recomputed.get("failure_reasons"),))
        if receipt.get("dataset_fingerprint") != recomputed.get("dataset_fingerprint"):
            raise ArtifactError("validation_receipt_fingerprint_mismatch")
        return receipt

    def save(self, code, kind, dataset, models) -> dict:
        if models is None or not isinstance(models, dict) or set(models.keys()) != set(TARGETS):
            raise ArtifactError("no_or_incomplete_models")
        receipt = None
        if self.purpose == "production":
            receipt = self._verify_receipt(dataset)      # Task D：拒绝 dict/manual/raw_frame/无 receipt
        d = self._dir(code, kind)
        aid = hashlib.sha256(json.dumps(
            {"code": str(code), "kind": kind, "fp": dataset.get("matrix_fingerprint"),
             "horizon": dataset.get("horizon"), "purpose": self.purpose,
             "label_schema": dataset.get("label_schema_version"),
             "feature_schema": dataset.get("feature_schema_version"),
             "model_version": str(getattr(pconfig, "PREDICTION_MODEL_VERSION", "v1")),
             "n": dataset.get("n_train")},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]
        pkl = os.path.join(d, "%s.pkl" % aid)
        mani = os.path.join(d, "%s.json" % aid)
        tmp = pkl + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(models, f); f.flush(); os.fsync(f.fileno())
        with open(tmp, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        os.replace(tmp, pkl)
        manifest = {
            "artifact_manifest_version": ARTIFACT_MANIFEST_VERSION, "artifact_id": aid,
            "symbol": str(code), "model_type": kind, "purpose": self.purpose,
            "horizon": dataset.get("horizon"), "targets": list(TARGETS), "quantiles": list(QUANTILES),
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
            "validation_receipt": receipt,
            "strict_gate_status": (receipt.get("gate_version") if receipt else None),
            "validation_receipt_id": (receipt.get("validation_receipt_id") if receipt else None),
            "dataset_fingerprint": (receipt.get("dataset_fingerprint") if receipt else dataset.get("matrix_fingerprint")),
        }
        with open(mani, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, sort_keys=True); f.flush(); os.fsync(f.fileno())
        with open(os.path.join(d, "latest.json"), "w", encoding="utf-8") as f:
            json.dump({"artifact_id": aid}, f)
        return manifest

    def load(self, code, kind, expected_fingerprint=None):
        """逐项校验（用途/来源/版本/Schema/指纹/pickle SHA）后返回 (models, manifest)，否则 None。"""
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
            if meta.get("purpose") != self.purpose:
                return None
            if self.purpose == "production":
                if str(meta.get("dataset_source")) in ("frame_fixture", "manual", "raw_frame"):
                    return None
                if not meta.get("validation_receipt"):
                    return None
            if meta.get("model_version") != str(getattr(pconfig, "PREDICTION_MODEL_VERSION", "v1")):
                return None
            if meta.get("label_schema_version") != LABEL_SCHEMA_VERSION:
                return None
            if meta.get("feature_schema_version") != _feature_schema_version():
                return None
            if list(meta.get("feature_columns") or []) != _feature_columns():
                return None
            if set(meta.get("targets") or []) != set(TARGETS):
                return None
            if list(meta.get("quantiles") or []) != list(QUANTILES):
                return None
            if meta.get("model_type") == "xgboost" and meta.get("objective") != "reg:quantileerror":
                return None
            if expected_fingerprint is not None and meta.get("matrix_fingerprint") != expected_fingerprint:
                return None
            with open(pkl, "rb") as f:
                blob = f.read()
            if hashlib.sha256(blob).hexdigest() != meta.get("pickle_sha256"):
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
