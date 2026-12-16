"""增量7/8 · P0-01 多目标 Strict 训练→持久化→Reload→预测 闭环验收 + 产物用途隔离 + CI 可选依赖。

CI 约束（round3）：本文件含依赖 LightGBM/XGBoost 的用例；在未安装可选 ML 后端的 core-pytest 环境下
CI 各 pytest job（core-pytest / ml-integration）均安装 requirements-prediction.txt，用例全量真实执行（不跳过）。
纯数据集/指纹/原始DF拒绝/用途隔离(伪模型)/API 校验等不需要 ML 的用例在任何环境都执行。
"""
import os
import sys
import copy
import glob
import inspect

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
from app.prediction import trading_calendar as _tcal
@pytest.fixture(scope="module", autouse=True)
def _module_calendar():
    _tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-01", "2027-12-31")])
    yield
    _tcal._reset_for_test()

TARGETS = ("high", "low", "close")
QUANT = (0.10, 0.25, 0.50, 0.75, 0.90)


def _require_ml():
    # ML 依赖已在 CI(core-pytest/ml-integration) 与本地安装；用例全量真实执行、不跳过
    return None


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


# ---------------- 三目标 / 五分位（数据集无需 ML；训练需 ML）----------------
def test_three_targets_complete(dataset):
    assert set(dataset["y"].keys()) == set(TARGETS)
    n = len(dataset["X"])
    for t in TARGETS:
        assert len(dataset["y"][t]) == n
    assert dataset["n_train"] == n >= 120


def test_each_target_five_quantiles(dataset):
    _require_ml()
    trained = mt.train_quantile_models(dataset, "lightgbm", n_estimators=15)
    for t in TARGETS:
        assert set(trained[t].keys()) == set(QUANT)
        for q in QUANT:
            assert hasattr(trained[t][q], "predict")


# ---------------- 拒绝路径（无需 ML）----------------
def test_raw_dataframe_training_rejected():
    df = synth(200, seed=1)
    with pytest.raises(Exception):
        gbdt.fit_models(df, "lightgbm")


def test_no_future_label_no_future_feature():
    df = synth(300, seed=3)
    cutoff = str(pd.Timestamp(df["date"].iloc[-6]).strftime("%Y-%m-%d"))
    ds = mt.build_dataset_from_frame(df, symbol="000001", training_cutoff=cutoff,
                                     fixture_mode=True, min_samples=60)
    assert all(s <= cutoff for s in ds["sample_ids"])
    assert ds["last_anchor"] <= cutoff


def test_adjust_mismatch_rejected():
    df = synth(200, seed=4)
    df.attrs = {"source": "sina", "adjust": "none"}
    with pytest.raises(mt.DatasetError):
        mt.build_dataset_from_frame(df, symbol="000001", training_cutoff=_cut(df),
                                    fixture_mode=True, min_samples=50)


def test_insufficient_samples_blocked():
    df = synth(60, seed=5)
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


# ---------------- 持久化 / Reload / 预测（fixture 用途，需 ML）----------------
def test_persist_reload_predict(tmp_path, monkeypatch):
    _require_ml()
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMTEST", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    models, man = mt.train_and_persist_artifact(ds, "TMTEST", "lightgbm", n_estimators=15, purpose="fixture")
    assert man["artifact_id"] and man["targets"] == list(TARGETS) and man["training_sample_count"] == ds["n_train"]
    assert man["purpose"] == "fixture"
    reg = mt.ModelArtifactRegistry(purpose="fixture")
    r = reg.load("TMTEST", "lightgbm", expected_fingerprint=ds["matrix_fingerprint"])
    assert r is not None
    rmodels, rman = r
    tgt, meta = mt.predict_from_frame_last_row(rmodels, rman, df)
    for t in TARGETS:
        assert tgt[t]["p10"] <= tgt[t]["p50"] <= tgt[t]["p90"]
    assert tgt["low"]["p50"] <= tgt["close"]["p50"] <= tgt["high"]["p50"]


def test_corrupt_artifact_rejected(tmp_path, monkeypatch):
    _require_ml()
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMCORRUPT", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMCORRUPT", "lightgbm", n_estimators=10, purpose="fixture")
    pkls = glob.glob(os.path.join(str(tmp_path / "models"), "fixture", "TMCORRUPT", "multitarget_lightgbm", "*.pkl"))
    assert pkls
    with open(pkls[0], "wb") as f:
        f.write(b"corrupted-bytes")
    reg = mt.ModelArtifactRegistry(purpose="fixture")
    assert reg.load("TMCORRUPT", "lightgbm") is None


def test_feature_schema_mismatch_rejected(tmp_path, monkeypatch):
    _require_ml()
    import json
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMSCHEMA", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMSCHEMA", "lightgbm", n_estimators=10, purpose="fixture")
    manis = glob.glob(os.path.join(str(tmp_path / "models"), "fixture", "TMSCHEMA", "multitarget_lightgbm", "*.json"))
    manis = [m for m in manis if not m.endswith("latest.json")]
    assert manis
    with open(manis[0], encoding="utf-8") as f:
        meta = json.load(f)
    meta["feature_columns"] = meta["feature_columns"][:-1]
    with open(manis[0], "w", encoding="utf-8") as f:
        json.dump(meta, f)
    reg = mt.ModelArtifactRegistry(purpose="fixture")
    assert reg.load("TMSCHEMA", "lightgbm") is None


# ---------------- 产物用途隔离（P0，非 ML 用伪模型即可）----------------
def test_production_save_rejects_fixture_dataset(dataset):
    fake_models = {t: {} for t in TARGETS}
    with pytest.raises(mt.ArtifactError):
        mt.ModelArtifactRegistry(purpose="production").save("ISOPROD", "lightgbm", dataset, fake_models)


def test_production_load_isolated_from_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="ISOLOAD", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    fake_models = {t: {} for t in TARGETS}
    mt.ModelArtifactRegistry(purpose="fixture").save("ISOLOAD", "lightgbm", ds, fake_models)
    # 生产用途从独立目录读取 → 看不到 fixture 产物
    assert mt.ModelArtifactRegistry(purpose="production").load("ISOLOAD", "lightgbm") is None


def test_compare_uses_backtest_purpose_not_production():
    from app.prediction.backtest import compare
    src = inspect.getsource(compare.run_compare)
    assert "build_dataset_from_frame" in src and 'purpose="backtest"' in src


# ---------------- 运行时：生产拒绝 fixture 产物（需 ML 造产物）----------------
def test_runtime_rejects_fixture_artifact(tmp_path, monkeypatch):
    _require_ml()
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    df = synth(400, seed=7)
    ds = mt.build_dataset_from_frame(df, symbol="TMRT", training_cutoff=_cut(df),
                                     fixture_mode=True, min_samples=120)
    mt.train_and_persist_artifact(ds, "TMRT", "lightgbm", n_estimators=10, purpose="fixture")
    out = gbdt.run_lightgbm(df, "TMRT", use_cache=True)   # 生产 runtime（production 用途）
    assert out.get("available") is False                   # 拒绝加载 fixture 产物


# ---------------- XGBoost 必须真分位（§7）----------------
def test_xgboost_uses_quantile_objective():
    m = gbdt._make_model("xgboost", 0.10)
    p = m.get_params()
    assert p.get("objective") == "reg:quantileerror"
    assert abs(float(p.get("quantile_alpha")) - 0.10) < 1e-9


def test_lightgbm_uses_quantile_objective():
    m = gbdt._make_model("lightgbm", 0.25)
    p = m.get_params()
    assert p.get("objective") == "quantile"
    assert abs(float(p.get("alpha")) - 0.25) < 1e-9


# ---------------- Compare 逐 Fold 独立数据集（无需 ML）----------------
def test_compare_per_fold_independent_dataset():
    df = synth(300, seed=9)
    c1 = str(pd.Timestamp(df["date"].iloc[199]).strftime("%Y-%m-%d"))
    c2 = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
    d1 = mt.build_dataset_from_frame(df, symbol="000333", training_cutoff=c1, fixture_mode=True, min_samples=60)
    d2 = mt.build_dataset_from_frame(df, symbol="000333", training_cutoff=c2, fixture_mode=True, min_samples=60)
    assert d1["matrix_fingerprint"] != d2["matrix_fingerprint"]
    assert d1["n_train"] < d2["n_train"]


# ---------------- /models/train API：缺 training_cutoff → 400（无需 ML）----------------
def _pred_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction import api as pred_api
    app = FastAPI()
    app.include_router(pred_api.router)
    return TestClient(app)


def test_models_train_missing_cutoff_400():
    r = _pred_client().post("/api/prediction/models/train", json={"codes": ["600519"]})
    assert r.status_code == 400


def test_models_train_invalid_cutoff_400():
    r = _pred_client().post("/api/prediction/models/train", json={"codes": ["600519"], "training_cutoff": "2026-13-40"})
    assert r.status_code == 400
