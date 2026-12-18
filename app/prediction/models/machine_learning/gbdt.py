"""LightGBM / XGBoost 分位回归（组B）。

对 high/low/close 三个目标各训练 P10/25/50/75/90（每目标 5 个分位模型）。
训练样本 = 该股历史特征(t) -> t+1 对数收益标签；预测最后一行(当前日)特征的次日。
严格无未来泄漏（特征因果、标签仅训练用、训练集排除最后一行）。

P1-05：分位数分别训练可能交叉，统一经 _common.build_price_targets 做单调重排；交叉超阈值抛错。
P1-03：价格最终由 runner 统一施加涨跌停约束（此处不做，避免重复）。
P2-08：训练/推理分离——当 use_cache 且有版本化产物(特征版本+data_asof+参数匹配)时直接加载推理，
       避免每次点击重新训练大量 estimator；否则训练并按需持久化。缺库/样本不足 available=False。
"""
from __future__ import annotations

import numpy as np

from ... import feature_engineering as fe
from .._common import build_price_targets, QuantileCrossError
from ... import config as pconfig
from .. import persistence

_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
_TARGET_MAP = {"high": "y_high", "low": "y_low", "close": "y_close"}


def _xy(df):
    feats = fe.build_features(df)
    labels = fe.build_labels(df)
    Xall = feats.iloc[:-1]          # 行 0..T-1
    yall = labels.iloc[:-1]         # 对应 t+1 已知
    xpred = feats.iloc[-1:]         # 行 T（当前日）
    mask = yall.notna().all(axis=1).values
    Xtr = Xall[mask]
    ytr = yall[mask]
    _max = getattr(pconfig, "PREDICTION_ML_MAX_TRAIN", 0)
    if _max and len(Xtr) > _max:
        Xtr = Xtr.iloc[-_max:]
        ytr = ytr.iloc[-_max:]
    cur_close = float(df["close"].iloc[-1])
    return Xtr, ytr, xpred, cur_close


def _make_model(kind, q):
    if kind == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=q,
                                 n_estimators=getattr(pconfig, "PREDICTION_ML_N_EST", 120),
                                 num_leaves=15, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, min_child_samples=20,
                                 random_state=42, verbosity=-1)
    import xgboost as xgb
    try:
        return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                                n_estimators=getattr(pconfig, "PREDICTION_ML_N_EST", 120), max_depth=3,
                                learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                random_state=42, verbosity=0)
    except TypeError:
        # round3 §7：禁止静默退化为平方误差冒充分位模型，必须 fail-closed
        raise ValueError("backend_unsupported_quantile: 当前 xgboost 不支持 reg:quantileerror 分位目标，"
                         "拒绝用平方误差(reg:squarederror)冒充分位模型")


def _fit(df, kind):
    """训练三目标×五分位模型，返回 (models, cur_close, xpred, n_train)。"""
    Xtr, ytr, xpred, cur_close = _xy(df)
    if len(Xtr) < 120:
        raise ValueError("训练样本不足(<120)")
    models = {}
    for tgt, col in _TARGET_MAP.items():
        yv = ytr[col].values
        models[tgt] = {}
        for q in _QUANTILES:
            m = _make_model(kind, q)
            m.fit(Xtr.values, yv)
            models[tgt][q] = m
    return models, cur_close, xpred, int(len(Xtr))


def _predict_targets(models, xpred, cur_close):
    preds = {}
    for tgt in _TARGET_MAP:
        preds[tgt] = {q: float(models[tgt][q].predict(xpred.values)[0]) for q in _QUANTILES}
    return build_price_targets(preds, cur_close,
                               cross_tol=getattr(pconfig, "PREDICTION_QUANTILE_CROSS_TOL", 0.05))


def _run(df, kind, code=None, use_cache=False, precomputed=None, no_training=False):
    try:
        if kind == "lightgbm":
            import lightgbm  # noqa: F401
        else:
            import xgboost  # noqa: F401
    except Exception as e:
        return {"available": False, "error": "%s 未安装: %s" % (kind, e)}
    try:
        # P2-06：rolling_refit —— 复用调用方按训练截止日缓存的模型，避免每个预测日重训
        if precomputed is not None:
            # P0-07（15.1）：precomputed 可为 {"models":..,"manifest":..} 捆绑，携带真实训练元数据
            _pm = precomputed
            _pman = None
            if isinstance(precomputed, dict) and precomputed.get("models") is not None:
                _pm = precomputed.get("models")
                _pman = precomputed.get("manifest") or {}
            _, _, xpred, cur_close = _xy(df)
            targets, qmeta = _predict_targets(_pm, xpred, cur_close)
            out = {"available": True, "targets": targets, "source": "rolling_refit",
                   "quantile_check": qmeta}
            if _pman:
                out.update({
                    "training_cutoff": _pman.get("training_cutoff"),
                    "training_data_available_at": _pman.get("training_data_available_at"),
                    "training_dataset_fingerprint": (_pman.get("dataset_fingerprint")
                                                     or _pman.get("matrix_fingerprint")),
                    "feature_schema_version": _pman.get("feature_schema_version"),
                    "dependency_versions": _pman.get("dependency_versions"),
                    "model_version": _pman.get("model_version"),
                })
            return out
        if no_training:
            return {"available": False, "error": "%s 模型未训练，当前回测日未使用可用缓存" % kind,
                    "low_confidence": True}
        dasof = str(df["date"].iloc[-1]) if "date" in df.columns and len(df) else None
        _attrs = dict(getattr(df, "attrs", {}) or {})
        fp, _comp = persistence.build_fingerprint(
            kind, data_asof=dasof, n_rows=int(len(df)),
            source=_attrs.get("source"), adjust=_attrs.get("adjust"), df=df)
        models = None
        source = "train"
        n_train = None
        _manifest = None
        if use_cache and code:
            models = persistence.load_bundle(code, kind, fp, dasof)
            if models is not None:
                source = "cache"
            else:
                # 增量7：尝试加载经 Strict 训练链持久化的「多目标分位模型」真实产物
                try:
                    from .. import multitarget as _mt
                    _r = _mt.ModelArtifactRegistry(purpose="production").load(code, kind)
                    if _r is not None:
                        models = _r[0]
                        _manifest = _r[1] or {}
                        source = "multitarget_artifact"
                        n_train = _manifest.get("training_sample_count")
                except Exception:
                    pass
        if models is None:
            # 增量4A：禁止用原始 DataFrame 训练（绕过 PIT Gate）→ fail-closed
            return {"available": False, "low_confidence": True, "source": "gate_blocked",
                    "error": "禁止用原始 DataFrame 训练（绕过 Strict PIT Gate）；须先经 Strict 训练链生成合格模型"}
        else:
            _, _, xpred, cur_close = _xy(df)
        targets, qmeta = _predict_targets(models, xpred, cur_close)
        return {"available": True, "targets": targets, "n_train": n_train,
                "quantile_check": qmeta, "source": source,
                # P0-01：从真实持久化产物 manifest 带出训练元数据（供 runner 登记溯源）
                "training_cutoff": (_manifest or {}).get("training_cutoff"),
                "training_data_available_at": (_manifest or {}).get("training_data_available_at"),
                "training_dataset_fingerprint": ((_manifest or {}).get("dataset_fingerprint")
                                                 or (_manifest or {}).get("matrix_fingerprint")),
                "feature_schema_version": (_manifest or {}).get("feature_schema_version"),
                "dependency_versions": (_manifest or {}).get("dependency_versions")}
    except QuantileCrossError as e:
        return {"available": False, "error": str(e), "low_confidence": True}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}


def run_lightgbm(df, code=None, use_cache=False, precomputed=None, no_training=False):
    return _run(df, "lightgbm", code, use_cache, precomputed, no_training)


def run_xgboost(df, code=None, use_cache=False, precomputed=None, no_training=False):
    return _run(df, "xgboost", code, use_cache, precomputed, no_training)


def fit_models(obj, kind):
    """增量4A：拒绝原始 DataFrame，只接受经 Gate 的训练矩阵。"""
    from app.prediction import strict_pit_gate as _g
    import pandas as _pd
    if isinstance(obj, _pd.DataFrame) or not (isinstance(obj, dict) and obj.get("X") is not None):
        raise _g.StrictPITGateError("fit_models 拒绝原始 DataFrame：正式训练必须经 Strict PIT Gate 的训练矩阵")
    from app.prediction import strict_training_matrix as _stm
    _stm.assert_training_matrix(obj)
    return _train_matrix(obj, kind)
def train_and_persist(obj, code):
    """训练任务入口（增量4A）：**只接受经 Strict PIT Gate 的训练矩阵**，拒绝原始 DataFrame。"""
    from app.prediction import strict_pit_gate as _g
    import pandas as _pd
    if isinstance(obj, _pd.DataFrame) or not (isinstance(obj, dict) and obj.get("X") is not None):
        raise _g.StrictPITGateError(
            "train_and_persist 拒绝原始 DataFrame：正式训练必须传入 strict_training_matrix 构建且经 Gate 通过的训练矩阵")
    from app.prediction import strict_training_matrix as _stm
    _stm.assert_training_matrix(obj)   # gate + 指纹（未过即抛错 fail-closed）
    res = {}
    for kind in ("lightgbm", "xgboost"):
        try:
            res[kind] = _train_matrix(obj, kind, code)
        except Exception as e:
            res[kind] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}
    return res


def _train_matrix(matrix, kind, code=None):
    """训练多目标(high/low/close×5分位)或旧单目标训练矩阵。禁止原始 df。"""
    import numpy as np
    # 增量7：多目标训练矩阵（y 为 {target: [...]}）→ 训练 15 个真实模型并持久化产物
    if isinstance(matrix.get("y"), dict) and set(matrix["y"].keys()) >= {"high", "low", "close"}:
        from .. import multitarget as _mt
        models = _mt.train_quantile_models(matrix, kind)
        art = None
        if code:
            art = _mt.ModelArtifactRegistry().save(code, kind, matrix, models)
        return {"available": True, "trained": True, "models": models, "artifact": art,
                "n_train": int(len(matrix["X"])), "columns": matrix.get("columns"),
                "matrix_fingerprint": matrix.get("matrix_fingerprint"),
                "schema": "multitarget_v1", "code": code}
    Xa = np.asarray(matrix["X"], dtype=float)
    ya = np.asarray(matrix["y"], dtype=float)
    if Xa.shape[0] < 1:
        raise ValueError("empty_training_matrix")
    if kind == "lightgbm":
        import lightgbm as _lgb
        model = _lgb.LGBMRegressor(n_estimators=60)
    elif kind == "xgboost":
        import xgboost as _xgb
        model = _xgb.XGBRegressor(n_estimators=60)
    else:
        raise ValueError("unknown_kind:%s" % kind)
    model.fit(Xa, ya)
    return {"available": True, "trained": True, "n_train": int(Xa.shape[0]),
            "columns": matrix.get("columns"), "matrix_fingerprint": matrix.get("matrix_fingerprint"),
            "schema": "strict_matrix_v1", "code": code}
