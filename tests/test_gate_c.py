"""Gate C（P1-04 / P1-05）· 不可变行情快照与交易日历版本测试。

覆盖：内容 hash 敏感性（OHLCV/成交量/复权规则版本/全精度修订）、同内容同 hash、
      快照不可变（同内容同 id、修订→新 id、旧快照保留）、历史行情重建（重建 df → 重算 hash 一致 →
      重算特征一致）、fetched_at 未知为 None（不用 data_asof 代替）、
      日历版本内容 hash 身份 + 不可覆盖 + 重建、PIT 日历覆盖缺失/版本缺失拒绝。
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import data_versioning as dv
from app.prediction import feature_snapshot as fsnap
from app.prediction import pit_validation as pv


def _df(n=60, end="2026-12-10", seed_extra=None):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp(end), periods=n)]
    close = np.linspace(10, 20, n)
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": days[-1],
                "adjust_factor_version": "af_v1"}
    if seed_extra:
        df.attrs.update(seed_extra)
    return df


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "gate_c.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    yield phase1_store
    phase1_store._inited[0] = False


# ---------------- P1-04：内容 hash 敏感性 ----------------
def test_content_hash_stable_same_content():
    df = _df()
    assert dv.content_hash(df) == dv.content_hash(df.copy())


def test_content_hash_changes_on_price_change():
    df = _df(); h0 = dv.content_hash(df)
    df2 = df.copy(); df2.attrs = dict(df.attrs)
    df2.loc[5, "close"] = float(df2.loc[5, "close"]) + 1.0
    assert dv.content_hash(df2) != h0


def test_content_hash_changes_on_tiny_full_precision_revision():
    """证明不通过 round(6) 掩盖修订：1e-9 量级变动也必须改变 hash。"""
    df = _df(); h0 = dv.content_hash(df)
    df2 = df.copy(); df2.attrs = dict(df.attrs)
    df2.loc[5, "close"] = float(df2.loc[5, "close"]) + 1e-9
    assert dv.content_hash(df2) != h0


def test_content_hash_changes_on_volume_change():
    df = _df(); h0 = dv.content_hash(df)
    df2 = df.copy(); df2.attrs = dict(df.attrs)
    df2.loc[5, "volume"] = float(df2.loc[5, "volume"]) + 1.0
    assert dv.content_hash(df2) != h0


def test_content_hash_changes_on_adjust_factor_version():
    df = _df(); h0 = dv.content_hash(df)
    df2 = df.copy(); df2.attrs = dict(df.attrs); df2.attrs["adjust_factor_version"] = "af_v2"
    assert dv.content_hash(df2) != h0


# ---------------- P1-04：fetched_at 未知为 None ----------------
def test_fetched_at_null_when_unknown():
    df = _df()  # attrs 无 fetched_at
    fields = dv.data_snapshot_fields(df)
    assert fields["fetched_at"] is None               # 不用 data_asof 冒充
    assert fields["data_asof"] == df.attrs["data_asof"]


# ---------------- P1-04：不可变快照 + 历史重建 ----------------
def test_snapshot_immutable_and_retrievable(db):
    phase1_store = db
    df = _df(); fields = dv.data_snapshot_fields(df)
    sid1 = phase1_store.save_data_snapshot_metadata(
        "600519", fields["source"], fields["adjust"], fields["data_asof"], fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
        content_json=fields["content_json"], source_version=fields["source_version"],
        adjust_method=fields["adjust_method"], adjust_factor_version=fields["adjust_factor_version"])
    # 同内容再次写入 → 同 snapshot_id
    sid1b = phase1_store.save_data_snapshot_metadata(
        "600519", fields["source"], fields["adjust"], fields["data_asof"], fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        schema_version=fields["schema_version"], content_json=fields["content_json"],
        source_version=fields["source_version"], adjust_method=fields["adjust_method"],
        adjust_factor_version=fields["adjust_factor_version"])
    assert sid1 == sid1b
    # 修订后写入 → 新 snapshot_id，旧快照仍保留
    df2 = df.copy(); df2.attrs = dict(df.attrs); df2.loc[5, "close"] = float(df2.loc[5, "close"]) + 1.0
    f2 = dv.data_snapshot_fields(df2)
    sid2 = phase1_store.save_data_snapshot_metadata(
        "600519", f2["source"], f2["adjust"], f2["data_asof"], f2["content_hash"],
        content_hash=f2["content_hash"], row_count=f2["row_count"], schema_version=f2["schema_version"],
        content_json=f2["content_json"], source_version=f2["source_version"],
        adjust_method=f2["adjust_method"], adjust_factor_version=f2["adjust_factor_version"])
    assert sid1 != sid2
    snaps = {s["snapshot_id"] for s in phase1_store.list_all_data_snapshots(symbol="600519")}
    assert sid1 in snaps and sid2 in snaps             # 旧快照未被覆盖


def test_historical_reconstruction_from_snapshot(db):
    """用 snapshot_id 重建原始行情 → 重算 hash 一致 → 重算特征与原始快照特征一致。"""
    phase1_store = db
    df = _df()
    anchor = df["date"].iloc[-10]
    fields = dv.data_snapshot_fields(df)
    sid = phase1_store.save_data_snapshot_metadata(
        "600519", fields["source"], fields["adjust"], fields["data_asof"], fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        schema_version=fields["schema_version"], content_json=fields["content_json"],
        source_version=fields["source_version"], adjust_method=fields["adjust_method"],
        adjust_factor_version=fields["adjust_factor_version"])
    # 1) 重建原始行情
    df_rec = phase1_store.reconstruct_snapshot_df(sid)
    assert df_rec is not None and len(df_rec) == len(df)
    # 2) 重算 hash 一致
    assert dv.content_hash(df_rec) == fields["content_hash"]
    # 3) 重算特征与原始一致
    snap_orig = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    snap_rec = fsnap.build_snapshot("600519", df_rec, anchor_date=anchor)
    assert snap_orig["feature_values"] == snap_rec["feature_values"]
    assert snap_orig["source_data_version"] == snap_rec["source_data_version"]


# ---------------- P1-05：日历版本身份 + 不可覆盖 + 重建 ----------------
def test_calendar_version_immutable_distinct_content(db):
    from app.prediction import trading_calendar as tcal
    phase1_store = db
    days_a = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2026-12-31")]
    tcal.set_calendar_for_test(days_a)
    info_a = tcal.calendar_info(); cvid_a = phase1_store.save_calendar_version(info_a)
    days_b = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2025-12-31")]  # 内容不同
    tcal.set_calendar_for_test(days_b)
    info_b = tcal.calendar_info(); cvid_b = phase1_store.save_calendar_version(info_b)
    tcal._reset_for_test()
    # 同 version(=test) 不同内容 → 不同 calendar_version_id，且都保留（历史不被覆盖）
    assert cvid_a != cvid_b
    recs = {r["calendar_version_id"] for r in phase1_store.list_calendar_version_records()}
    assert cvid_a in recs and cvid_b in recs
    # 重建交易日序列
    rec_days = phase1_store.reconstruct_calendar_days(cvid_a)
    assert rec_days == sorted(days_a)


def test_calendar_version_reconstruction(db):
    from app.prediction import trading_calendar as tcal
    phase1_store = db
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", "2026-12-31")]
    tcal.set_calendar_for_test(days)
    info = tcal.calendar_info(); cvid = phase1_store.save_calendar_version(info)
    tcal._reset_for_test()
    assert phase1_store.reconstruct_calendar_days(cvid) == sorted(days)
    assert info["content_hash"] and info["calendar_version_id"] == cvid


# ---------------- P1-05：PIT 日历覆盖校验 ----------------
def _label(horizon="T+1", target="2024-03-14", cal="v_x"):
    return {"symbol": "600519", "anchor_date": "2024-03-13", "horizon": horizon,
            "label_status": "mature", "target_date": target, "trading_calendar_version": cal,
            "price_data_version": "2026-12-01|test|qfq|content=abc"}


def test_pit_rejects_calendar_coverage_missing():
    labels = [_label(cal="v_x")]
    cal_versions = {"v_x": {"authoritative": 1, "coverage_start": None, "coverage_end": None}}
    r = pv.validate_calendar_authority(labels, calendar_versions=cal_versions)
    assert r["ok"] is False and any("calendar_coverage_missing" in x for x in r["reasons"])


def test_pit_rejects_calendar_version_missing():
    labels = [_label(cal="v_missing")]
    r = pv.validate_calendar_authority(labels, calendar_versions={})
    assert r["ok"] is False and any("calendar_version_missing" in x for x in r["reasons"])


def test_pit_rejects_fallback_weekday():
    labels = [_label(cal="fallback_weekday")]
    r = pv.validate_calendar_authority(labels, calendar_versions={"fallback_weekday": {"authoritative": 0}})
    assert r["ok"] is False and any("calendar_version_untrusted" in x for x in r["reasons"])


def test_pit_rejects_out_of_coverage():
    labels = [_label(target="2030-01-01", cal="v_x")]
    cal_versions = {"v_x": {"authoritative": 1, "coverage_start": "2019-01-01", "coverage_end": "2026-12-31"}}
    r = pv.validate_calendar_authority(labels, calendar_versions=cal_versions)
    assert r["ok"] is False and any("calendar_coverage_insufficient" in x for x in r["reasons"])
