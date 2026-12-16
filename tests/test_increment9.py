"""增量9 回归测试：真实多目标标签(A) + Store Schema & IO(B) + Store Builder(C) +
Production Registry 收紧(D) + Fingerprint Provenance(E) + Fixture Horizon(F)。

诚实边界：本文件用「明确标注的测试数据/夹具」验证**工程链路**；真实 vendor vintage / 不可变多目标
历史快照在当前环境不存在，生产 /models/train 与 build_multitarget_dataset_from_store 对真实数据保持 BLOCKED。
"""
import os
import sys
import copy
import tempfile

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig, trading_calendar as tcal
from app.prediction import label_engine as le, phase1_store as ps
from app.prediction.models import multitarget as mt

TARGETS = ("high", "low", "close")


def _df_explicit(prices):
    """explicit (open,high,low,close) rows; dates=consecutive biz days ending 2026-12-15."""
    n = len(prices)
    dates = pd.bdate_range(end="2026-12-15", periods=n)
    df = pd.DataFrame({"date": dates, "open": [p[0] for p in prices], "high": [p[1] for p in prices],
                       "low": [p[2] for p in prices], "close": [p[3] for p in prices],
                       "volume": [1_000_000] * n, "amount": [1e7] * n, "pct_chg": [0.0] * n})
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "adjust_factor_version": "af1"}
    return df


def _series(n=240, seed=7):
    """random-walk OHLC long enough for feature warmup (~60 rows)."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.016, n)
    close = 40.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end="2026-12-15", periods=n)
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close,
                       "volume": vol, "amount": vol * close,
                       "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100})
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "adjust_factor_version": "af1"}
    return df


def _cal(df):
    tcal.set_calendar_for_test([str(pd.Timestamp(d).strftime("%Y-%m-%d")) for d in df["date"]])


def _last(df):
    return str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))


@pytest.fixture()
def fresh_db(monkeypatch):
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", os.path.join(tmp, "t.db"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    yield
    ps._inited[0] = False


# ================= Task F：Fixture Builder 交易日历 T+N =================
def test_F_t1_t3_target_dates_differ_and_correct():
    df = _series(240, seed=7)
    _cal(df)
    cut = _last(df)
    d1 = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=cut, fixture_mode=True,
                                     min_samples=50, horizon="T+1")
    d3 = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=cut, fixture_mode=True,
                                     min_samples=50, horizon="T+3")
    common = d1["sample_ids"][len(d1["sample_ids"]) // 2]
    i1 = d1["sample_ids"].index(common)
    assert common in d3["sample_ids"]
    i3 = d3["sample_ids"].index(common)
    assert d1["target_dates"][i1] != d3["target_dates"][i3]          # T+1 与 T+3 目标日不同
    assert d1["target_dates"][i1] == tcal.next_trading_day(common, 1)  # 真用日历
    tcal._reset_for_test()


def test_F_unsupported_horizon_rejected():
    df = _series(240, seed=8)
    _cal(df)
    with pytest.raises(mt.DatasetError):
        mt.build_dataset_from_frame(df, symbol="x", training_cutoff=_last(df),
                                    fixture_mode=True, min_samples=1, horizon="T+2")
    tcal._reset_for_test()


def test_F_no_future_label_leakage():
    df = _series(240, seed=9)
    _cal(df)
    cut = str(pd.Timestamp(df["date"].iloc[-3]).strftime("%Y-%m-%d"))
    d = mt.build_dataset_from_frame(df, symbol="x", training_cutoff=cut, fixture_mode=True,
                                    min_samples=1, horizon="T+1")
    assert all(str(td) <= cut for td in d["target_dates"])
    tcal._reset_for_test()


# ================= Task A：多目标 OHLC + 路径标签（无需特征） =================
def test_A_target_ohlc_and_path_correct():
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12),
              (9, 9.5, 8.5, 9), (13, 13.5, 12.5, 13), (14, 14.5, 13.5, 14)]
    df = _df_explicit(prices)
    _cal(df)
    anchor = str(df["date"].iloc[0].strftime("%Y-%m-%d"))
    labs = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df, [anchor], horizon_ids=["T+1", "T+3", "T+5"], today="2026-12-31")}
    assert labs["T+1"]["target_close"] == 11 and labs["T+1"]["target_high"] == 11.5
    assert abs(labs["T+1"]["target_return"] - 0.1) < 1e-9
    assert labs["T+3"]["target_close"] == 9
    assert labs["T+3"]["path_max_high"] == 12.5      # 持有期(anchor,target] 最高
    assert labs["T+3"]["path_min_low"] == 8.5
    assert labs["T+5"]["target_close"] == 14 and abs(labs["T+5"]["target_return"] - 0.4) < 1e-9
    for l in labs.values():
        for k in ("label_status", "label_available_at", "price_data_version", "calendar_version_id",
                  "calculation_version", "label_schema_version"):
            assert k in l
    tcal._reset_for_test()


def test_A_suspension_target_missing_unavailable():
    prices = [(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12)]
    df = _df_explicit(prices)   # dates 12-11,12-14,12-15
    # 日历延伸到 df 之后：T+3/T+5 目标日在日历内但个股无该日K线（停牌/缺行情）
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-04", "2026-12-22")])
    anchor = str(df["date"].iloc[0].strftime("%Y-%m-%d"))
    labs = {l["horizon"]: l for l in le.compute_multitarget_labels(
        "600519", df, [anchor], horizon_ids=["T+1", "T+3", "T+5"], today="2026-12-31")}
    assert labs["T+1"]["label_status"] == "mature"
    assert labs["T+5"]["label_status"] == "unavailable"
    tcal._reset_for_test()


# ================= Task B：Store Schema 迁移 + IO =================
def test_B_save_list_roundtrip_and_migration_idempotent(fresh_db):
    df = _df_explicit([(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12),
                       (9, 9.5, 8.5, 9), (13, 13.5, 12.5, 13), (14, 14.5, 13.5, 14)])
    _cal(df)
    anchor = str(df["date"].iloc[0].strftime("%Y-%m-%d"))
    labs = le.compute_multitarget_labels("600519", df, [anchor], horizon_ids=["T+1", "T+3", "T+5"], today="2026-12-31")
    c = ps.save_multitarget_labels(labs)
    assert c["inserted_count"] == 3
    assert len(ps.list_multitarget_labels("600519")) == 3
    m = ps.migrate()
    assert "multitarget_labels" in m["present"]
    # 旧 close-only 标签仍在（独立表，未覆盖）
    ps.save_label({"symbol": "600519", "anchor_date": anchor, "horizon": "T+1",
                   "price_data_version": "v1", "calculation_version": "label_v1",
                   "label_status": "mature", "target_price": 11.0, "adjusted_return": 0.1})
    assert len(ps.get_labels("600519")) >= 1
    assert len(ps.list_multitarget_labels("600519")) == 3
    tcal._reset_for_test()


# ================= Task C：Store Builder（真实 BLOCK，不造） =================
def test_C_blocked_when_no_multitarget_labels(fresh_db):
    r = mt.build_multitarget_dataset_from_store("600519", horizon_id="T+1", training_cutoff="2026-12-31")
    assert r["trainable"] is False and r["status"] == "blocked"
    assert "no_multitarget_labels" in r["reason"]


def test_C_blocked_with_sample_level_reasons_when_evidence_missing(fresh_db):
    df = _df_explicit([(10, 10.5, 9.5, 10), (11, 11.5, 10.5, 11), (12, 12.5, 11.5, 12),
                       (9, 9.5, 8.5, 9), (13, 13.5, 12.5, 13), (14, 14.5, 13.5, 14)])
    _cal(df)
    anchor = str(df["date"].iloc[0].strftime("%Y-%m-%d"))
    labs = le.compute_multitarget_labels("600519", df, [anchor], horizon_ids=["T+1"], today="2026-12-31")
    ps.save_multitarget_labels(labs)   # 有标签，但无 feature/data snapshot / vendor vintage
    r = mt.build_multitarget_dataset_from_store("600519", horizon_id="T+1", training_cutoff="2026-12-31")
    assert r["trainable"] is False and r["status"] == "blocked"
    assert r.get("sample_failures"), "必须返回样本级失败原因"
    assert any("feature_snapshot_missing" in f["reason"] for f in r["sample_failures"])
    tcal._reset_for_test()


# ================= Task D：Production Registry 收紧 =================
def test_D_production_rejects_fixture_manual_rawframe(fresh_db):
    df = _series(240, seed=11)
    _cal(df)
    ds = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=_last(df), fixture_mode=True, min_samples=50)
    fake = {t: {} for t in TARGETS}
    for src in ("frame_fixture", "manual", "raw_frame"):
        bad = dict(ds); bad["source"] = src
        with pytest.raises(mt.ArtifactError):
            mt.ModelArtifactRegistry(purpose="production").save("600519", "lightgbm", bad, fake)
    tcal._reset_for_test()


def test_D_production_rejects_no_receipt_dict(fresh_db):
    with pytest.raises(mt.ArtifactError):
        mt.ModelArtifactRegistry(purpose="production").save(
            "x", "lightgbm", {"source": "something", "matrix_fingerprint": "fp"}, {t: {} for t in TARGETS})


def test_D_fixture_artifact_isolated_from_production(fresh_db):
    df = _series(240, seed=12)
    _cal(df)
    ds = mt.build_dataset_from_frame(df, symbol="ISOTEST", training_cutoff=_last(df), fixture_mode=True, min_samples=50)
    mt.ModelArtifactRegistry(purpose="fixture").save("ISOTEST", "lightgbm", ds, {t: {} for t in TARGETS})
    assert mt.ModelArtifactRegistry(purpose="production").load("ISOTEST", "lightgbm") is None
    tcal._reset_for_test()


# ================= Task E：Fingerprint Provenance =================
def test_E_fingerprint_stable_and_provenance_sensitive():
    df = _series(240, seed=13)
    _cal(df)
    cut = _last(df)
    d1 = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=cut, fixture_mode=True, min_samples=50)
    d2 = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=cut, fixture_mode=True, min_samples=50)
    assert d1["matrix_fingerprint"] == d2["matrix_fingerprint"]        # 稳定
    bad = copy.deepcopy(d1)
    bad["provenance"]["adjust"] = "hfq"
    assert mt.matrix_fingerprint(bad["X"], bad["y"], bad["columns"], bad["sample_ids"],
                                 bad["training_cutoff"], bad["provenance"]) != d1["matrix_fingerprint"]
    with pytest.raises(mt.DatasetError):
        mt.assert_dataset(bad)
    d3 = mt.build_dataset_from_frame(df, symbol="600519", training_cutoff=cut, fixture_mode=True,
                                     min_samples=50, horizon="T+3")
    assert d1["matrix_fingerprint"] != d3["matrix_fingerprint"]        # 不同 horizon → 不同指纹
    tcal._reset_for_test()


# ================= 生产 API 诚实：无真实数据 → BLOCKED =================
def test_G_train_models_blocked_without_real_snapshot_labels(fresh_db):
    from app.prediction import service
    out = service.train_models(["600519"], training_cutoff="2026-12-01", horizon_id="T+1")
    assert out["trained"]["600519"]["ok"] is False
    assert out["trained"]["600519"].get("status") == "blocked"
