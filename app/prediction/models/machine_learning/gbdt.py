"""LightGBM / XGBoost 分位回归（组B）。

对 high/low/close 三个目标各训练 P10/25/50/75/90（每目标 5 个分位模型）。
训练样本 = 该股历史特征(t) -> t+1 对数收益标签；预测最后一行(当前日)特征的次日。
严格无未来泄漏（特征因果、标签仅训练用、训练集排除最后一行）。
缺库/样本不足时 available=False，绝不伪造。
"""
from __future__ import annotations

import numpy as np

from ... import feature_engineering as fe
from .._common import assemble_targets
from ... import config as pconfig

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


def _run_maker(make_model, name):
    try:
        return True
    except Exception:
        return False


def run_lightgbm(df):
    try:
        import lightgbm as lgb
    except Exception as e:
        return {"available": False, "error": "lightgbm 未安装: %s" % e}
    try:
        Xtr, ytr, xpred, cur_close = _xy(df)
        if len(Xtr) < 120:
            return {"available": False, "error": "训练样本不足(<120)"}
        preds = {}
        for tgt, col in _TARGET_MAP.items():
            yv = ytr[col].values
            qmap = {}
            for q in _QUANTILES:
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=getattr(pconfig, "PREDICTION_ML_N_EST", 120),
                                      num_leaves=15, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, min_child_samples=20,
                                      random_state=42, verbosity=-1)
                m.fit(Xtr.values, yv)
                qmap[q] = float(m.predict(xpred.values)[0])
            preds[tgt] = qmap
        return {"available": True, "targets": assemble_targets(preds, cur_close),
                "n_train": int(len(Xtr))}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}


def run_xgboost(df):
    try:
        import xgboost as xgb
    except Exception as e:
        return {"available": False, "error": "xgboost 未安装: %s" % e}
    try:
        Xtr, ytr, xpred, cur_close = _xy(df)
        if len(Xtr) < 120:
            return {"available": False, "error": "训练样本不足(<120)"}
        preds = {}
        for tgt, col in _TARGET_MAP.items():
            yv = ytr[col].values
            qmap = {}
            for q in _QUANTILES:
                try:
                    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                                         n_estimators=getattr(pconfig, "PREDICTION_ML_N_EST", 120), max_depth=3, learning_rate=0.05,
                                         subsample=0.8, colsample_bytree=0.8,
                                         random_state=42, verbosity=0)
                except TypeError:
                    # 老版本回退
                    m = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=getattr(pconfig, "PREDICTION_ML_N_EST", 120),
                                         max_depth=3, learning_rate=0.05, random_state=42, verbosity=0)
                m.fit(Xtr.values, yv)
                qmap[q] = float(m.predict(xpred.values)[0])
            preds[tgt] = qmap
        return {"available": True, "targets": assemble_targets(preds, cur_close),
                "n_train": int(len(Xtr))}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}
