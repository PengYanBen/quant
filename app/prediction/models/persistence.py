"""模型训练/推理分离与版本化产物持久化（P2-08 / P2-04）。

训练与推理分离：
  - 训练任务把某 (code, kind) 的「分位模型集合」+ 元数据持久化到
    PREDICTION_MODEL_DIR/<code>/<kind>.pkl + .json(manifest)。

安全与可重复（P2-04）：
  - 用完整 artifact_fingerprint（规范化 JSON -> SHA-256）标识产物：覆盖模型类型/版本、
    特征列及顺序、数学特征配置、训练窗口(n_rows)、全部关键超参、分位集合、关键依赖版本、
    数据源/复权口径、data_asof。任一变化 -> 指纹不同 -> cache miss 必须重训。
  - save_bundle 先写临时文件并 fsync，再用 os.replace 原子替换；manifest 记录 pickle SHA-256。
  - load_bundle 逐项校验指纹/ data_asof / TTL / pickle 完整性，任何不符都拒绝加载；
    旧 manifest（无完整指纹或无 pickle 校验）一律失效，不默认兼容。
  - 任何异常都返回 None（退化为现场训练），绝不因缓存失败中断预测。
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import threading
from contextlib import contextmanager

from .. import config

_DEPS = ("lightgbm", "xgboost", "numpy", "pandas", "scikit-learn")
_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
# R5-P2-01：模型输入列（须覆盖 feature_engineering 实际使用的全部列，含 pct_chg）
MODEL_INPUT_COLUMNS = ("date", "open", "high", "low", "close", "volume", "amount", "pct_chg")
_MANIFEST_VERSION = 2
_LOCKS = threading.RLock()


@contextmanager
def _bundle_lock(code, kind):
    d = _dir(code)
    lock_path = os.path.join(d, kind + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        with _LOCKS:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_END)
                if os.path.getsize(lock_path) == 0:
                    os.write(fd, b"\0")
                    os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _feature_version(include_math=None) -> str:
    try:
        from .. import feature_engineering as fe
        if hasattr(fe, "feature_columns"):
            cols = fe.feature_columns(include_math=include_math)
        else:
            cols = getattr(fe, "FEATURE_COLUMNS", [])
    except Exception:
        cols = []
    spec = "|".join(list(cols)) + "|nest=%s|q=0.1-0.9" % getattr(config, "PREDICTION_ML_N_EST", 120)
    return hashlib.md5(spec.encode("utf-8")).hexdigest()[:12]


def feature_version() -> str:
    return _feature_version()


def _deps_versions() -> dict:
    out = {}
    for m in _DEPS:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:
            out[m] = None
    return out


def _module_source_hash(mod) -> str:
    try:
        import inspect
        return hashlib.sha256(inspect.getsource(mod).encode("utf-8")).hexdigest()[:16]
    except Exception:
        return "na"


def _feature_impl_hashes() -> dict:
    """R5-P2-02：把特征计算实现版本纳入指纹（改公式但不改列名也会触发重训）。"""
    out = {"feature_implementation_hash": "na", "math_feature_implementation_hash": "na",
           "feature_schema_version": "v1"}
    try:
        from .. import feature_engineering as fe
        out["feature_schema_version"] = getattr(fe, "FEATURE_SCHEMA_VERSION", "v1")
        out["feature_implementation_hash"] = _module_source_hash(fe)
    except Exception:
        pass
    try:
        from ..models import math_features as mf
        out["math_feature_implementation_hash"] = _module_source_hash(mf)
    except Exception:
        pass
    return out


def _ml_hyperparams() -> dict:
    """与 gbdt._make_model 对应的关键超参；任一变化都会改变指纹 -> 触发重训。"""
    return {
        "n_estimators": int(getattr(config, "PREDICTION_ML_N_EST", 120)),
        "quantiles": list(_QUANTILES),
        "lightgbm": {"num_leaves": 15, "learning_rate": 0.05, "subsample": 0.8,
                     "colsample_bytree": 0.8, "min_child_samples": 20,
                     "objective": "quantile"},
        "xgboost": {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
                    "colsample_bytree": 0.8, "objective": "reg:quantileerror"},
    }


def _data_digest(df):
    """对参与训练的全部模型输入列计算稳定 SHA-256 摘要（R5-P2-01）。

    覆盖 feature_engineering 实际使用的全部列（含 pct_chg）。失败返回 None（fail-closed，
    由 build_fingerprint 强制 cache miss），不再静默返回空字符串。
    """
    if df is None:
        return None
    try:
        d = df.copy().reset_index(drop=True)
        d = d.sort_values("date") if "date" in d.columns else d
        cols = [c for c in MODEL_INPUT_COLUMNS if c in d.columns]
        if not any(c in cols for c in ("close", "open", "high", "low")):
            return None
        norm = d[cols].copy()
        for c in cols:
            if c != "date":
                norm[c] = pd_to_float(norm[c])
        payload = norm.to_json(orient="records", date_format="iso")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    except Exception:
        return None


def pd_to_float(series):
    try:
        import pandas as pd
        return pd.to_numeric(series, errors="coerce").round(12)
    except Exception:
        return series


def build_fingerprint(kind, *, data_asof=None, n_rows=None, source=None, adjust=None,
                      model_version=None, df=None, data_digest=None):
    """P2-04：构建完整 artifact_fingerprint（规范化 JSON -> SHA-256），返回 (hash, components)。"""
    try:
        use_math = bool(getattr(config, "PREDICTION_USE_MATH_FEATURES", False))
        from .. import feature_engineering as fe
        cols = list(fe.feature_columns(include_math=use_math))
    except Exception:
        use_math = False
        cols = []
    # R5-P2-01：data_digest fail-closed —— 摘要失败给唯一哨兵值，强制 cache miss（不静默复用）
    if data_digest is not None:
        _digest = str(data_digest)
        _digest_status = "provided"
    elif df is not None:
        _computed = _data_digest(df)
        if _computed is None:
            import uuid as _uuid
            _digest = "ERR:" + _uuid.uuid4().hex
            _digest_status = "error"
        else:
            _digest = _computed
            _digest_status = "ok"
    else:
        _digest = ""
        _digest_status = "no_data"
    _impl = _feature_impl_hashes()
    comp = {
        "manifest_version": _MANIFEST_VERSION,
        "kind": str(kind),
        "model_version": str(model_version or getattr(config, "PREDICTION_MODEL_VERSION", "v1")),
        "feature_columns": cols,
        "feature_schema_version": _impl["feature_schema_version"],
        "feature_implementation_hash": _impl["feature_implementation_hash"],
        "math_feature_implementation_hash": _impl["math_feature_implementation_hash"],
        "use_math": use_math,
        "math_step": int(getattr(config, "PREDICTION_MATH_STEP", 20)),
        "math_window": int(getattr(config, "PREDICTION_MATH_WINDOW", 250)),
        "n_rows": int(n_rows) if n_rows is not None else None,
        "hyperparams": _ml_hyperparams(),
        "deps": _deps_versions(),
        "data_asof": str(data_asof) if data_asof else None,
        "source": (None if source is None else str(source)),
        "adjust": (None if adjust is None else str(adjust)),
        "data_digest": _digest,
        "data_digest_status": _digest_status,
        "data_columns": [c for c in MODEL_INPUT_COLUMNS if df is not None and c in df.columns],
    }
    blob = json.dumps(comp, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest(), comp


def model_cache_enabled() -> bool:
    return bool(getattr(config, "PREDICTION_MODEL_CACHE", True))


def _dir(code) -> str:
    d = os.path.join(config.PREDICTION_MODEL_DIR, str(code))
    os.makedirs(d, exist_ok=True)
    return d


def _paths(code, kind):
    d = _dir(code)
    return os.path.join(d, kind + ".pkl"), os.path.join(d, kind + ".json")


def _immutable_paths(code, kind, fingerprint):
    d = _dir(code)
    stem = "%s.%s" % (kind, fingerprint)
    return os.path.join(d, stem + ".pkl"), os.path.join(d, stem + ".json")


def save_bundle(code, kind, fingerprint, data_asof, models, fingerprint_components=None, extra=None):
    """P2-04/P2-06：按 fingerprint 隔离产物，并用进程锁协调当前指针更新。"""
    if not model_cache_enabled() or not code or models is None:
        return None
    tmp_pkl = tmp_mani = None
    try:
        with _LOCKS, _bundle_lock(code, kind):
            pkl, mani = _immutable_paths(code, kind, fingerprint)
            current_pkl, current_mani = _paths(code, kind)
            tmp_pkl = pkl + ".tmp"
            tmp_mani = mani + ".tmp"
            with open(tmp_pkl, "wb") as f:
                pickle.dump(models, f)
                f.flush()
                os.fsync(f.fileno())
            with open(tmp_pkl, "rb") as f:
                pkl_sha = hashlib.sha256(f.read()).hexdigest()
            meta = {"code": str(code), "kind": kind,
                    "manifest_version": _MANIFEST_VERSION,
                    "artifact_fingerprint": fingerprint,
                    "fingerprint_components": fingerprint_components or {},
                    "data_asof": str(data_asof) if data_asof else None,
                    "data_digest_status": (fingerprint_components or {}).get("data_digest_status"),
                    "pickle_sha256": pkl_sha,
                    "deps": _deps_versions(), "created": time.time()}
            if extra:
                meta.update(extra)
            with open(tmp_mani, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_pkl, pkl)
            os.replace(tmp_mani, mani)
            # Current pointer is published only after the versioned pair is complete.
            tmp_current_pkl = current_pkl + ".tmp"
            tmp_current_mani = current_mani + ".tmp"
            with open(tmp_current_pkl, "wb") as src:
                with open(pkl, "rb") as dst:
                    src.write(dst.read())
                src.flush()
                os.fsync(src.fileno())
            with open(tmp_current_mani, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_current_pkl, current_pkl)
            os.replace(tmp_current_mani, current_mani)
            return meta
    except Exception:
        for _t in (tmp_pkl, tmp_mani):
            try:
                if _t and os.path.exists(_t):
                    os.remove(_t)
            except Exception:
                pass
        return None


def load_bundle(code, kind, fingerprint, data_asof=None, max_age_days=None):
    """P2-04：逐项校验 manifest（完整指纹 + data_asof + TTL + pickle SHA-256），任一不符拒绝加载。"""
    if not model_cache_enabled() or not code:
        return None
    try:
        pkl, mani = _immutable_paths(code, kind, fingerprint)
        if not (os.path.exists(pkl) and os.path.exists(mani)):
            pkl, mani = _paths(code, kind)
        if not (os.path.exists(pkl) and os.path.exists(mani)):
            return None
        with open(mani, encoding="utf-8") as f:
            meta = json.load(f)
        # 旧 manifest（无完整指纹 / 无 pickle 校验）明确失效，不默认兼容
        if "artifact_fingerprint" not in meta or "pickle_sha256" not in meta:
            return None
        if meta.get("artifact_fingerprint") != fingerprint:
            return None
        if meta.get("data_digest_status") == "error":
            return None
        if data_asof is not None and meta.get("data_asof") != str(data_asof):
            return None
        ma = max_age_days if max_age_days is not None else getattr(config, "PREDICTION_MODEL_TTL_DAYS", 5)
        if ma and (time.time() - meta.get("created", 0)) > ma * 86400:
            return None
        with open(pkl, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() != meta.get("pickle_sha256"):
            return None
        return pickle.loads(blob)
    except Exception:
        return None


def list_models(code=None) -> list:
    base = config.PREDICTION_MODEL_DIR
    out = []
    try:
        codes = [str(code)] if code else os.listdir(base)
    except Exception:
        return out
    for cd in codes:
        d = os.path.join(base, str(cd))
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(d, fn), encoding="utf-8") as f:
                        out.append(json.load(f))
                except Exception:
                    pass
    return out
