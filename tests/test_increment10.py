"""增量10 回归测试：真实数据链路修复（P0-01 ~ P0-04 + Task B/D/E/F/I）。

诚实原则（对齐审核报告 §13/§15）：
- 真实生产训练依赖真实 vendor vintage / 前向采集成熟标签。本测试库**无真实历史 Vintage**，
  因此**真实链路断言 BLOCKED**（如实，不补造）。
- 用**明确标注为测试用途的合成证据**验证 Strict PIT Gate PASS / 生产 Registry / 15 模型训练 /
  Reload / Predict 的**工程闭环**；这不等于真实生产数据通过，报告中单独区分。
"""
import os
import sys
import json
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

from app.prediction import label_engine as le
from app.prediction import phase1_store as ps
from app.prediction import trading_calendar as tcal
from app.prediction import config as pconfig
from app.prediction.models import multitarget as mt
from app.prediction import strict_pit_gate as gate_mod

TARGETS = ("high", "low", "close")
QUANT = (0.10, 0.25, 0.50, 0.75, 0.90)


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    yield tmp_path
    ps._inited[0] = False


@pytest.fixture
def cal():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, fetched_at="2020-01-01T00:00:00")
    yield
    tcal._reset_for_test()


def _df(prices, dates, attrs=None):
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "open": [p[0] for p in prices], "high": [p[1] for p in prices],
        "low": [p[2] for p in prices], "close": [p[3] for p in prices],
        "volume": [1e6] * len(prices), "amount": [1e8] * len(prices),
        "pct_chg": [0.0] * len(prices),
    })
    df.attrs = attrs or {"source": "test", "adjust": "qfq"}
    return df


# ----------------------------------------------------------------------------- Task F：标签质量
def test_F_normalization_rejects_bad_ohlc(cal):
    # 第 2 行 high(11.0) < close(12) → OHLC 关系错误，必须拒绝
    prices = [(10, 10.5, 9.5, 10), (11, 11.0, 10.5, 12), (12, 12.5, 11.5, 12)]
    df = _df(prices, ["2026-12-07", "2026-12-08", "2026-12-09"])
    with pytest.raises(ValueError) as ei:
        le.compute_multitarget_labels("600519", df, ["2026-12-07"], horizon_ids=["T+1"], today="2026-12-31")
    assert "ohlcv_relation" in str(ei.value)


def test_F_normalization_duplicate_dates_rejected(cal):
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11)]
    df = _df(prices, ["2026-12-07", "2026-12-07"])  # 重复日期
    with pytest.raises(ValueError) as ei:
        le.compute_multitarget_labels("600519", df, ["2026-12-07"], horizon_ids=["T+1"], today="2026-12-31")
    assert "duplicate_dates" in str(ei.value)


def test_F_normalization_sorts_unsorted(cal):
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12),
              (9, 9.5, 8.5, 9), (13, 13.5, 12.5, 13), (14, 14.5, 13.5, 14)]
    dates = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]
    df_sorted = _df(prices, dates)
    labs = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df_sorted, ["2026-12-07"], horizon_ids=["T+3"], today="2026-12-31")}
    # 乱序行（同样数据），内部应排序后得到一致路径极值
    order = [3, 0, 5, 2, 4, 1]
    df_shuf = _df([prices[i] for i in order], [dates[i] for i in order])
    labs2 = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df_shuf, ["2026-12-07"], horizon_ids=["T+3"], today="2026-12-31")}
    assert labs["T+3"]["path_max_high"] == labs2["T+3"]["path_max_high"]
    assert labs["T+3"]["path_min_low"] == labs2["T+3"]["path_min_low"]


def test_F_missing_bar_not_guessed_as_suspension(cal):
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12)]
    df = _df(prices, ["2026-12-07", "2026-12-08", "2026-12-09"])
    # 日历延伸到 df 之后：T+3/T+5 目标日在日历内但个股无 K 线
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-04", "2026-12-22")],
                               fetched_at="2020-01-01T00:00:00")
    labs = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df, ["2026-12-07"], horizon_ids=["T+1", "T+3", "T+5"], today="2026-12-31")}
    assert labs["T+1"]["label_status"] == "mature"
    assert labs["T+5"]["label_status"] == "unavailable"
    reason = str(labs["T+5"]["label_reason"]).lower()
    assert "suspension" not in reason, "目标日缺 K 线不得臆断为停牌: %s" % reason


def test_F_reference_vs_executable_return(cal):
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11)]
    df = _df(prices, ["2026-12-07", "2026-12-08"])
    labs = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df, ["2026-12-07"], horizon_ids=["T+1"], today="2026-12-31")}
    rec = labs["T+1"]
    assert rec["label_status"] == "mature"
    # 参考收益：target_close/anchor_close - 1 = 11/10 - 1 = 0.1
    assert abs(rec["reference_return_from_anchor_close"] - 0.1) < 1e-9
    assert rec["reference_return_from_anchor_close"] == rec["target_return"]
    # 可执行收益：target_close / 次日开盘(11) - 1 = 0.0
    assert rec["executable_return_from_next_open"] is not None
    assert abs(rec["executable_return_from_next_open"] - 0.0) < 1e-9


# ----------------------------------------------------------------------------- P0-04：Vendor 证据列贯通
def test_P0_04_vendor_evidence_columns_roundtrip(fresh_db):
    rec = {
        "label_id": "mtl_ev_test", "symbol": "600519", "anchor_date": "2026-12-07", "horizon": "T+1",
        "target_date": "2026-12-08", "anchor_price": 10.0, "target_close": 11.0,
        "label_status": "mature", "price_data_version": "v1|test|qfq|content=abc",
        "calculation_version": "mtl_v1", "label_schema_version": "multitarget_label_v2",
        "calendar_version_id": "cal-x", "adjustment_version": "qfq_v1",
        "provider": "eastmoney", "dataset": "ohlcv",
        "data_vintage_id": "vint-1", "vendor_evidence_id": "ev-1",
    }
    ps.save_multitarget_labels([rec])
    rows = ps.list_multitarget_labels("600519")
    assert len(rows) == 1
    r = rows[0]
    assert r["provider"] == "eastmoney" and r["dataset"] == "ohlcv"
    assert r["data_vintage_id"] == "vint-1" and r["vendor_evidence_id"] == "ev-1"


# ----------------------------------------------------------------------------- P0-02：Store Builder BLOCKED（真实环境）
def test_P0_02_blocked_no_labels(fresh_db):
    r = mt.build_multitarget_dataset_from_store("600519", horizon_id="T+1", training_cutoff="2026-12-31")
    assert r["trainable"] is False and r["status"] == "blocked"
    assert "no_multitarget_labels" in r["reason"]


def test_P0_02_blocked_missing_feature_snapshot(fresh_db, cal):
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12),
              (9, 9.5, 8.5, 9), (13, 13.5, 12.5, 13), (14, 14.5, 13.5, 14)]
    df = _df(prices, ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"])
    labs = le.compute_multitarget_labels("600519", df, ["2026-12-07"], horizon_ids=["T+1"], today="2026-12-31")
    ps.save_multitarget_labels(labs)  # 有标签，但无 feature/data snapshot / vendor vintage
    r = mt.build_multitarget_dataset_from_store("600519", horizon_id="T+1", training_cutoff="2026-12-31")
    assert r["trainable"] is False and r["status"] == "blocked"
    assert r.get("sample_failures"), "必须返回样本级失败原因"
    assert any("feature_snapshot_missing" in f["reason"] for f in r["sample_failures"])


# ----------------------------------------------------------------------------- 合成证据：Strict Gate PASS + 生产 Registry + 15 模型
def _make_valid_strict_dataset(n=8, symbol="SYN", horizon="T+1", training_cutoff="2026-06-30", seed=3):
    """构造**明确标注为测试用途**的完整证据 Strict 数据集（直接构造，不经真实 store）。

    目的：验证 Gate PASS → make_validated_dataset → 生产 Registry save/reload → 15 模型训练 的工程闭环。
    这些是合成测试证据，不代表真实生产数据通过。
    """
    cols = mt._feature_columns()
    assert cols, "feature_columns 不能为空"
    rng = np.random.default_rng(seed)
    sp_at = "2026-06-01T15:00:00+08:00"
    samples, X, y = [], [], {t: [] for t in TARGETS}
    for k in range(n):
        feats = {c: float(rng.normal(0, 1)) for c in cols}
        labels = {t: float(rng.normal(0, 0.02)) for t in TARGETS}
        samples.append({
            "sample_id": "syn_%03d" % k, "symbol": symbol, "anchor_date": "2026-06-01", "horizon": horizon,
            "sample_prediction_at": sp_at, "training_cutoff": training_cutoff, "prediction_cutoff": training_cutoff,
            "feature_values": feats, "label_values": labels,
            "target_date": "2026-06-02", "label_available_at": "2026-06-02T15:00:00+08:00",
            "calendar_version_id": "cal-synth",
            "feature_snapshot_id": "fs_%03d" % k, "source_data_snapshot_id": "ds_%03d" % k,
            "label_id": "lbl_%03d" % k,
            "feature_snapshot_available_at": sp_at,
            "per_feature_available_at_evidence": {c: sp_at for c in cols},
            "source_data_available_at": sp_at, "source_data_fetched_at": sp_at,
            "calendar_fetched_at": "2020-01-01T00:00:00+08:00",
            "source_data_content_hash": "a" * 64, "feature_snapshot_content_hash": "b" * 64,
            "calendar_content_hash": "c" * 64,
            "vendor_vintage_evidence": {},
            "feature_schema_version": mt._feature_schema_version(),
            "label_calculation_version": mt.LABEL_SCHEMA_VERSION,
            "pit_validation_status": "passed", "source_data_pit_status": "passed",
            "validation_errors": [],
        })
        X.append([feats[c] for c in cols])
        for t in TARGETS:
            y[t].append(labels[t])
    sample_ids = [s["sample_id"] for s in samples]
    provenance = {
        "symbol": symbol, "horizon": horizon, "horizon_days": 1, "source": "strict_store",
        "feature_schema_version": mt._feature_schema_version(),
        "label_schema_version": mt.LABEL_SCHEMA_VERSION, "prediction_cutoff": training_cutoff,
        "label_ids": sorted(s["label_id"] for s in samples),
        "feature_snapshot_ids": sorted(s["feature_snapshot_id"] for s in samples),
        "data_snapshot_ids": sorted({s["source_data_snapshot_id"] for s in samples}),
        "calendar_version_ids": ["cal-synth"], "adjustment_versions": ["qfq_v1"],
    }
    fp = mt.matrix_fingerprint(X, y, cols, sample_ids, training_cutoff, provenance)
    return {
        "dataset_version": mt.DATASET_VERSION, "symbol": symbol, "source": "strict_store",
        "horizon": horizon, "horizon_days": 1, "X": X, "y": y, "columns": cols,
        "sample_ids": sample_ids, "training_cutoff": training_cutoff, "prediction_cutoff": training_cutoff,
        "feature_schema_version": mt._feature_schema_version(), "label_schema_version": mt.LABEL_SCHEMA_VERSION,
        "n_train": n, "matrix_fingerprint": fp, "provenance": provenance, "samples": samples,
        "pit_mode": "strict_point_in_time", "dataset_complete": True, "excluded_count": 0,
    }


def test_synthetic_strict_dataset_passes_gate():
    ds = _make_valid_strict_dataset()
    g = gate_mod.strict_gate(ds, mode=gate_mod.STRICT_PIT)
    assert g["gate_passed"] is True, g.get("failure_reasons")
    validated = mt.make_validated_dataset(ds, g)
    assert validated["_validated"] is True
    assert mt.assert_dataset(validated) is True


def test_synthetic_production_train_reload_predict_15_models(fresh_db):
    ds = _make_valid_strict_dataset(n=10)
    g = gate_mod.strict_gate(ds, mode=gate_mod.STRICT_PIT)
    validated = mt.make_validated_dataset(ds, g)
    models, manifest = mt.train_and_persist_artifact(
        validated, "SYN15", "lightgbm", n_estimators=8, purpose="production")
    # 3 目标 × 5 分位 = 15
    assert sum(len(v) for v in models.values()) == 15
    # Task D：manifest 正确记录 strict_gate_status=passed 与独立 gate_version
    assert manifest["strict_gate_status"] == "passed"
    assert manifest["gate_version"]
    assert manifest["purpose"] == "production"
    assert manifest["sample_count"] == ds["n_train"]
    # Reload 生产产物
    reg = mt.ModelArtifactRegistry(purpose="production")
    reloaded = reg.load("SYN15", "lightgbm", expected_fingerprint=ds["matrix_fingerprint"])
    assert reloaded is not None
    m2, man2 = reloaded
    # Predict 结构校验
    X_row = [ds["samples"][0]["feature_values"][c] for c in ds["columns"]]
    tgt, _meta = mt.predict(m2, X_row, 100.0)
    for t in TARGETS:
        assert tgt[t]["p10"] <= tgt[t]["p50"] <= tgt[t]["p90"]


def test_P0_01_train_models_actually_trains_and_reloads(fresh_db, monkeypatch):
    """P0-01：Gate PASS 且可训练时，train_models 真正训练→保存→reload→predict（不再返回 pending）。"""
    ds = _make_valid_strict_dataset(n=10)
    g = gate_mod.strict_gate(ds, mode=gate_mod.STRICT_PIT)
    validated = mt.make_validated_dataset(ds, g)

    def fake_build(symbol, *, horizon_id, training_cutoff, **kw):
        return {"trainable": True, "status": "validated", "dataset": validated, "strict_gate": g}

    monkeypatch.setattr(mt, "build_multitarget_dataset_from_store", fake_build)
    from app.prediction import service
    res = service.train_models(["SYN15"], training_cutoff="2026-06-30")
    out = res["trained"]["SYN15"]
    assert out["ok"] is True, out
    assert out["status"] == "trained"
    assert out["n_models"] == 15
    assert out["reload_ok"] is True and out["predict_ok"] is True
    assert out["strict_gate_status"] == "passed" and out["gate_version"]


def test_P0_01_train_models_blocked_when_not_trainable(fresh_db, monkeypatch):
    def fake_build(symbol, *, horizon_id, training_cutoff, **kw):
        return {"trainable": False, "status": "blocked",
                "reason": "no_multitarget_labels_in_store(symbol=x,horizon=T+1)", "sample_failures": []}

    monkeypatch.setattr(mt, "build_multitarget_dataset_from_store", fake_build)
    from app.prediction import service
    res = service.train_models(["NOLBL"], training_cutoff="2026-06-30")
    out = res["trained"]["NOLBL"]
    assert out["ok"] is False and out["status"] == "blocked"
    assert "no_multitarget_labels" in out["reason"]


# ----------------------------------------------------------------------------- Task D：生产 Registry 收紧
def test_D_registry_rejects_plain_dict(fresh_db):
    fake = {t: {} for t in TARGETS}
    with pytest.raises(mt.ArtifactError):
        mt.ModelArtifactRegistry(purpose="production").save("PLAIN", "lightgbm",
                                                            {"source": "strict_store"}, fake)


def test_D_registry_rejects_fixture_source(fresh_db):
    rng = np.random.default_rng(1)
    n = 240
    ret = rng.normal(0.0004, 0.018, n)
    close = 50.0 * np.exp(np.cumsum(ret))
    df = pd.DataFrame({"date": pd.bdate_range(end="2026-12-15", periods=n),
                       "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e6, "amount": 1e8, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": "2026-12-15"}
    ds = mt.build_dataset_from_frame(df, symbol="FIX", training_cutoff=str(df["date"].iloc[-1].date()),
                                     fixture_mode=True, min_samples=50)
    with pytest.raises(mt.ArtifactError):
        mt.ModelArtifactRegistry(purpose="production").save("FIX", "lightgbm", ds, {t: {} for t in TARGETS})


def test_D_registry_rejects_tampered_matrix(fresh_db):
    ds = _make_valid_strict_dataset(n=8)
    g = gate_mod.strict_gate(ds, mode=gate_mod.STRICT_PIT)
    validated = mt.make_validated_dataset(ds, g)
    bad = copy.deepcopy(validated)
    bad["X"][0][0] = bad["X"][0][0] + 1.0  # 篡改特征值
    with pytest.raises(mt.ArtifactError):
        mt.ModelArtifactRegistry(purpose="production").save("TAMPER", "lightgbm",
                                                            bad, {t: {} for t in TARGETS})


# ----------------------------------------------------------------------------- Task E：指纹覆盖 provenance
def test_E_fingerprint_changes_with_provenance():
    ds = _make_valid_strict_dataset(n=4)
    X, y, cols, ids, cut = ds["X"], ds["y"], ds["columns"], ds["sample_ids"], ds["training_cutoff"]
    p1 = copy.deepcopy(ds["provenance"])
    p2 = copy.deepcopy(ds["provenance"])
    p2["label_ids"] = p2["label_ids"] + ["extra_label"]
    fp1 = mt.matrix_fingerprint(X, y, cols, ids, cut, p1)
    fp2 = mt.matrix_fingerprint(X, y, cols, ids, cut, p2)
    assert fp1 != fp2, "来源 ID 变化必须改变指纹（禁止仅靠 X/Y 判定一致）"


# ----------------------------------------------------------------------------- Task I：Compare 区分
def test_I_compare_marks_fixture_backtest():
    from app.prediction.backtest import compare
    assert compare.BACKTEST_MODE == "fixture_backtest"
    src = inspect.getsource(compare.run_compare)
    assert "backtest_mode" in src
    assert "build_dataset_from_frame" in src and 'purpose="backtest"' in src
