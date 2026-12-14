"""模型训练/推理分离与版本化产物持久化（P2-08）。

训练与推理分离：
  - 训练任务把某 (code, kind) 的「分位模型集合」+ 元数据（特征版本、训练区间、数据截止日 data_asof、
    依赖版本、n_estimators 等参数）持久化到 PREDICTION_MODEL_DIR/<code>/<kind>.pkl + .json(manifest)。
  - 预测时若存在「特征版本 + data_asof + 参数」匹配且未过期的产物，则直接加载模型做推理，
    避免每次点击都重新训练大量 estimator。

安全：任何异常都返回 None（退化为现场训练），绝不因缓存失败中断预测。
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

from .. import config

_DEPS = ("lightgbm", "xgboost")


def _feature_version() -> str:
    try:
        from .. import feature_engineering as fe
        cols = fe.feature_columns() if hasattr(fe, "feature_columns") else fe.FEATURE_COLUMNS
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


def model_cache_enabled() -> bool:
    return bool(getattr(config, "PREDICTION_MODEL_CACHE", True))


def _dir(code) -> str:
    d = os.path.join(config.PREDICTION_MODEL_DIR, str(code))
    os.makedirs(d, exist_ok=True)
    return d


def _paths(code, kind):
    d = _dir(code)
    return os.path.join(d, kind + ".pkl"), os.path.join(d, kind + ".json")


def save_bundle(code, kind, fv, data_asof, models, extra=None):
    if not model_cache_enabled() or not code or models is None:
        return None
    try:
        pkl, mani = _paths(code, kind)
        meta = {"code": str(code), "kind": kind, "feature_version": fv,
                "data_asof": str(data_asof) if data_asof else None,
                "n_est": getattr(config, "PREDICTION_ML_N_EST", 120),
                "deps": _deps_versions(), "created": time.time()}
        if extra:
            meta.update(extra)
        with open(pkl, "wb") as f:
            pickle.dump(models, f)
        with open(mani, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        return meta
    except Exception:
        return None


def load_bundle(code, kind, fv, data_asof, max_age_days=None):
    if not model_cache_enabled() or not code:
        return None
    try:
        pkl, mani = _paths(code, kind)
        if not (os.path.exists(pkl) and os.path.exists(mani)):
            return None
        with open(mani, encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("feature_version") != fv:
            return None
        if data_asof is not None and meta.get("data_asof") != str(data_asof):
            return None
        ma = max_age_days if max_age_days is not None else getattr(config, "PREDICTION_MODEL_TTL_DAYS", 5)
        if ma and (time.time() - meta.get("created", 0)) > ma * 86400:
            return None
        with open(pkl, "rb") as f:
            return pickle.load(f)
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
