"""Phase 1 · Feature Snapshot 测试（Task B + D1/D7/D9）。

覆盖：快照字段/可用时间、逐特征可用时间、缺失去重、幂等、版本区分与历史不可变(D9)、
特征版本一致性(D7)、PIT 未来特征拦截(D1)。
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


def _days(n=320, end="2026-12-10"):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp(end), periods=n)]


def _df():
    days = _days()
    close = np.linspace(10, 20, len(days))
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": days[-1]}
    return df


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    yield
    phase1_store._inited[0] = False


def test_snapshot_fields_and_available_at():
    from app.prediction import feature_snapshot as fsnap
    df = _df()
    anchor = _days()[-10]
    snap = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    assert snap["symbol"] == "600519" and snap["anchor_date"] == anchor
    assert snap["available_at"] == anchor  # 当日收盘后可用
    assert snap["feature_version"] and snap["feature_schema_version"]
    assert snap["source_data_version"]
    assert isinstance(snap["feature_values"], dict) and len(snap["feature_values"]) > 10
    q = snap["feature_quality"]
    assert "per_feature_available_at" in q
    assert all(v == anchor for v in q["per_feature_available_at"].values())
    assert q["n_features"] == len(snap["feature_values"])
    assert snap["missing_feature_count"] == q["missing_feature_count"]


def test_snapshot_idempotent(db):
    from app.prediction import feature_snapshot as fsnap, phase1_store
    df = _df(); anchor = _days()[-10]
    s1 = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    id1 = phase1_store.save_feature_snapshot(s1)
    s2 = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    id2 = phase1_store.save_feature_snapshot(s2)
    assert id1 == id2
    assert phase1_store.list_feature_snapshots(symbol="600519")["total"] == 1


def test_snapshot_version_immutability_D9(db):
    """D9：新版本特征快照不得覆盖旧版本。"""
    from app.prediction import feature_snapshot as fsnap, phase1_store
    df = _df(); anchor = _days()[-10]
    s_v1 = fsnap.build_snapshot("600519", df, anchor_date=anchor, feature_version="v_test_1")
    id1 = phase1_store.save_feature_snapshot(s_v1)
    s_v2 = fsnap.build_snapshot("600519", df, anchor_date=anchor, feature_version="v_test_2")
    id2 = phase1_store.save_feature_snapshot(s_v2)
    assert id1 != id2
    # 旧版本仍可查询（未被覆盖）
    assert phase1_store.get_feature_snapshot(id1)["feature_version"] == "v_test_1"
    assert phase1_store.get_feature_snapshot(id2)["feature_version"] == "v_test_2"
    assert phase1_store.list_feature_snapshots(symbol="600519")["total"] == 2


def test_pit_feature_interception_D1():
    """D1：任一特征 available_at > prediction_cutoff → 拒绝。"""
    from app.prediction import feature_snapshot as fsnap, pit_validation as pv
    df = _df(); anchor = _days()[-10]
    snap = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    # 正常：cutoff >= anchor → 合格
    assert pv.validate_feature_snapshot_pit(snap, anchor)["ok"] is True
    # 构造未来特征：把某特征可用时间改到 cutoff 之后
    snap2 = dict(snap)
    snap2["feature_quality"] = dict(snap["feature_quality"])
    snap2["feature_quality"]["per_feature_available_at"] = dict(
        snap["feature_quality"]["per_feature_available_at"])
    first = next(iter(snap2["feature_quality"]["per_feature_available_at"]))
    snap2["feature_quality"]["per_feature_available_at"][first] = "2027-06-30"
    r = pv.validate_feature_snapshot_pit(snap2, "2026-12-10")
    assert r["ok"] is False and any(first in x for x in r["reasons"])


def test_feature_version_consistency_D7():
    from app.prediction import feature_snapshot as fsnap, pit_validation as pv
    df = _df(); anchor = _days()[-10]
    snap = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    assert pv.validate_feature_version_consistency(snap, snap["feature_version"])["ok"] is True
    assert pv.validate_feature_version_consistency(snap, "some_other_version")["ok"] is False
