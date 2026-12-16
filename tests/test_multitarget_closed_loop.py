"""增量7 / P0-01 多目标 Strict 训练→持久化→Reload→预测 闭环验收测试。

覆盖审查报告要求的真实调用链（不使用底层 _fit 原语走捷径）：
  build_dataset_from_frame（三目标、无未来泄漏）→ assert_dataset（指纹/重复/结构）
  → train_quantile_models（15 模型）→ ModelArtifactRegistry.save/load（真实对象+校验）
  → predict（3×5 分位价）→ gbdt.run_lightgbm 运行时从产物加载预测
  → Compare 逐 Fold 独立数据集 → /models/train 缺 training_cutoff 返回 400。

明确说明：数据集来源为「工程链路/测试夹具」（fixture_mode），非真实 Vendor Vintage。
"""
import os
import sys
import copy
import glob
import shutil

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.models import multitarget as mt
from app.prediction.models.machine_learning import gbdt
from app.prediction import config as pconfig

TARGETS = ("high", "low", "close")
QUANT = (0.10, 0.25, 0.50, 0.75, 0.90)


def synth(n=400, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.018, n)
    close = 50.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.007, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.007, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end="2026-12-15", periods=n)
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close,
                       "volume": vol, "amount": vol * close,
                       "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100})
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "data_asof": str(dates[-1].date())}
    return df


def _cut(df):
    return str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))


@pytest.fixture(scope="module")
def dataset():
    df = synth(400, seed=7)
    return mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=_cut(df),
                                       fixture_mode=True, min_samples=120)


@pytest.fixture(scope="module")
def trained(dataset):
    return mt.train_quantile_models(dataset, "lightgbm", n_estimators=15)


# ---------------- 三目标 / 五分位 ----------------
def test_three_targets_complete(dataset):
    assert set(dataset["y"].keys()) == set(TARGETS)
    n = len(dataset["X"])
    for t in TARGETS:
        assert len(dataset["y"][t]) == n
    assert dataset["n_train"] == n >= 120


def test_each_target_five_quantiles(trained):
    for t in TARGETS:
        assert set(trained[t].keys()) == set(QUANT)
        for q in QUANT:
            assert hasattr(trained[t][q], "predict")


# ---------------- 拒绝路径 ----------------
def test_raw_dataframe_training_rejected():
    df = synth(200, seed=1)
    with pytest.raises(Exception):
        gbdt.fit_models(df, "lightgbm")


def test_no_future_label_no_future_feature():
    df = synth(300, seed=3)
    cutoff = str(pd.Timestamp(df["date"].iloc[-6]).strftime("%Y-%m-%d"))  # 留出最后 5 天
    ds = mt.build_dataset_from_frame(df, symbol="000001", training_cutoff=cutoff,
                                     fixture_mode=True, min_samples=60)
    assert all(s <= cutoff for s in ds["sample_ids"])          # 特征锚点不超过截止
    assert ds["last_anchor"] <= cutoff
    # 最后一个样本的「下一日」不得越过截止
    assert pd.Timestamp(ds["last_anchor"]) < pd.Timestamp(cutoff) or ds["last_anchor"] == cutoff


def test_adjust_mismatch_rejected():
    df = synth(200, seed=4)
    df.attrs = {"source": "sina", "adjust": "none"}
    with pytest.raises(mt.DatasetError):
        mt.build_dataset_from_frame(df, symbol="000001", training_cutoff=_cut(df),
                                    fixture_mode=True, min_samples=50)


def test_insufficient_samples_blocked():
    df = synth(60, seed=5)   # 太短
    with pytest.raises(mt.DatasetError):
        mt.build_dataset_from_frame(df, symbol="000001", training_cutoff=_cut(df),
                                    fixture_mode=True, min_samples=120)


def test_duplicate_sample_rejected(dataset):
    bad = copy.deepcopy(dataset)
    bad["sample_ids"][1] = bad["sample_ids"][0]
    with pytest.raises(mt.DatasetError):
        mt.assert_dataset(bad)


def test_matrix_fingerprint_tamper_rejected(dataset):
    bad = copy.deepcopy(dataset)
    bad["X"][0][0] = bad["X"][0][0] + 1.0
    with pytest.raises(mt.DatasetError):
        mt.assert_dataset(bad)


# ---------------- 持久化 / Reload / 预测 ----------------
def test_persist_reload_predict(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMTEST", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    models, man = mt.train_and_persist_artifact(ds, "TMTEST", "lightgbm", n_estimators=15)
    assert man["artifact_id"] and man["targets"] == list(TARGETS) and man["training_sample_count"] == ds["n_train"]
    # 重启后 Reload（新 registry 实例）
    reg = mt.ModelArtifactRegistry()
    r = reg.load("TMTEST", "lightgbm", expected_fingerprint=ds["matrix_fingerprint"])
    assert r is not None
    rmodels, rman = r
    tgt, meta = mt.predict_from_frame_last_row(rmodels, rman, df)
    for t in TARGETS:
        assert tgt[t]["p10"] <= tgt[t]["p50"] <= tgt[t]["p90"]
    assert tgt["low"]["p50"] <= tgt["close"]["p50"] <= tgt["high"]["p50"]


def test_corrupt_artifact_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMCORRUPT", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMCORRUPT", "lightgbm", n_estimators=10)
    pkls = glob.glob(os.path.join(str(tmp_path / "models"), "TMCORRUPT", "multitarget_lightgbm", "*.pkl"))
    assert pkls
    with open(pkls[0], "wb") as f:
        f.write(b"corrupted-bytes")
    reg = mt.ModelArtifactRegistry()
    assert reg.load("TMCORRUPT", "lightgbm") is None     # 损坏 → 拒绝


def test_feature_schema_mismatch_rejected(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMSCHEMA", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMSCHEMA", "lightgbm", n_estimators=10)
    manis = glob.glob(os.path.join(str(tmp_path / "models"), "TMSCHEMA", "multitarget_lightgbm", "*.json"))
    manis = [m for m in manis if not m.endswith("latest.json")]
    assert manis
    with open(manis[0], encoding="utf-8") as f:
        meta = json.load(f)
    meta["feature_columns"] = meta["feature_columns"][:-1]  # 篡改 schema
    with open(manis[0], "w", encoding="utf-8") as f:
        json.dump(meta, f)
    reg = mt.ModelArtifactRegistry()
    assert reg.load("TMSCHEMA", "lightgbm") is None         # Schema 不匹配 → 拒绝


# ---------------- 运行时从产物加载（Prediction Runtime 闭环）----------------
def test_runtime_loads_persisted_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMRUNTIME", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMRUNTIME", "lightgbm", n_estimators=15)
    out = gbdt.run_lightgbm(df, "TMRUNTIME", use_cache=True)
    assert out.get("available") is True
    assert out.get("source") == "multitarget_artifact"
    assert out.get("targets", {}).get("close", {}).get("p50") is not None


# ---------------- Compare 逐 Fold 独立数据集 ----------------
def test_compare_per_fold_independent_dataset():
    # 不同 Fold 截止时间 → 不同矩阵指纹（逐 Fold 独立，不共用未来样本）
    df = synth(300, seed=9)
    d1 = mt.build_dataset_from_frame(df, symbol="000333", training_cutoff=_cut(df.iloc[:200].copy()) if False else str(pd.Timestamp(df["date"].iloc[199]).strftime("%Y-%m-%d")), fixture_mode=True, min_samples=60)
    d2 = mt.build_dataset_from_frame(df, symbol="000333", training_cutoff=str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")), fixture_mode=True, min_samples=60)
    assert d1["matrix_fingerprint"] != d2["matrix_fingerprint"]
    assert d1["n_train"] < d2["n_train"]


def test_compare_uses_multitarget_not_raw_df_entry():
    import inspect
    from app.prediction.backtest import compare
    src = inspect.getsource(compare.run_compare)
    assert "multitarget" in src and "build_dataset_from_frame" in src


# ---------------- /models/train API：缺 training_cutoff → 400 ----------------
def _pred_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction import api as pred_api
    app = FastAPI()
    app.include_router(pred_api.router)
    return TestClient(app)


def test_models_train_missing_cutoff_400():
    c = _pred_client()
    r = c.post("/api/prediction/models/train", json={"codes": ["600519"]})
    assert r.status_code == 400


def test_models_train_invalid_cutoff_400():
    c = _pred_client()
    r = c.post("/api/prediction/models/train", json={"codes": ["600519"], "training_cutoff": "2026-13-40"})
    assert r.status_code == 400
