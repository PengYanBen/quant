"""增量12 回归测试：采集可靠性 / PIT 证据完整性 / 生产调度。

诚实原则：全部使用**明确标记的合成测试数据**（注入 provider、隔离临时 DB），不污染生产库，
不冒充真实采集。真实行情采集因环境无法授权/无实时行情而 BLOCKED（见报告）。
"""
import os
import sys
import datetime as _dt

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import phase1_store as ps
from app.prediction import feature_snapshot
from app.prediction import label_engine as le
from app.prediction import trading_calendar as tcal
from app.prediction import config as pconfig
from app.prediction.collector import collection_repository as crepo
from app.prediction.collector import collector_service, maturity_service, snapshot_service, scheduler, status_service


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    crepo._inited[0] = False
    crepo.init_collection_tables()
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", "2027-12-31")],
                               fetched_at="2020-01-01T00:00:00")
    yield tmp_path
    ps._inited[0] = False
    crepo._inited[0] = False
    tcal._reset_for_test()


def _mk(n=80, end="2026-12-15", seed=1, data_asof=None):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.01, n)
    close = 50 * np.exp(np.cumsum(ret))
    df = pd.DataFrame({"date": pd.bdate_range(end=end, periods=n), "open": close,
                       "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e6, "amount": 1e8, "pct_chg": 0.0})
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "data_asof": data_asof or end, "adjust_factor_version": "qfq1"}
    return df


def _prov(end="2026-12-15", data_asof=None, first_observed="2026-12-15T16:00:00"):
    _asof = data_asof or end
    def fetch(sym, days=None):
        class Q:
            ok = True; source = "eastmoney"; adjust = "qfq"; reason = None
        Q.data_asof = _asof
        return _mk(end=end, data_asof=data_asof), Q(), {
            "symbol": sym, "provider": "eastmoney", "first_observed_at": first_observed,
            "data_as_of": _asof, "vendor_published_at": None, "ok": True, "reason": None}
    return fetch


# ---------------------- P0-01：PIT 分类边界 ----------------------
def test_pit_same_day_forward():
    assert snapshot_service.classify_pit("2026-12-15", "2026-12-15T16:00:00") == "forward_observed"  # 增量12.1 P0-02：forward_observed != strict_pit_pass


def test_pit_one_day_gap_historical():
    assert snapshot_service.classify_pit("2026-12-14", "2026-12-15T16:00:00") == "historical_non_pit"


def test_pit_missing_data_as_of_unknown():
    assert snapshot_service.classify_pit(None, "2026-12-15T16:00:00") == "unknown"


def test_pit_missing_first_observed_unknown():
    assert snapshot_service.classify_pit("2026-12-15", None) == "unknown"


def test_pit_after_prediction_cutoff():
    assert snapshot_service.classify_pit("2026-12-15", "2026-12-15T16:00:00",
                                         prediction_cutoff="2026-12-15T15:00:00") == "historical_non_pit"


def test_reclassify_does_not_change_evidence(fresh_db):
    crepo.upsert_state("600000", "2026-12-14", status="complete", data_as_of="2026-12-14",
                       first_observed_at="2026-12-15T16:00:00", pit_class="real_pit_forward",
                       data_snapshot_id="ds1")
    r = snapshot_service.reclassify_states()
    st = crepo.get_state("600000", "2026-12-14")
    assert st["pit_class"] == "historical_non_pit"          # 重分类正确
    assert st["first_observed_at"] == "2026-12-15T16:00:00"  # 原始证据未被改写
    assert st["data_as_of"] == "2026-12-14"


# ---------------------- P0-02：Feature 失败不冒充成功 + 恢复 ----------------------
def test_feature_failure_is_partial_not_complete(fresh_db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("feature build fails")
    monkeypatch.setattr(feature_snapshot, "build_snapshot", boom)
    r = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert r["partial_count"] == 1 and r["ok_count"] == 0
    st = crepo.get_state("600000", "2026-12-15")
    assert st["status"] == "partial"
    assert st["data_snapshot_id"] and not st["feature_snapshot_id"]
    assert st["feature_error"] and "feature build fails" in st["feature_error"]


def test_feature_recovery_from_data_collected(fresh_db, monkeypatch):
    _orig = feature_snapshot.build_snapshot
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(feature_snapshot, "build_snapshot", boom)
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert crepo.get_state("600000", "2026-12-15")["status"] == "partial"
    # 恢复：仅还原真实 build_snapshot（不 undo 其它 patch），重跑 → 从既有 Data Snapshot 重建 Feature
    monkeypatch.setattr(feature_snapshot, "build_snapshot", _orig)
    ds_before = crepo.get_state("600000", "2026-12-15")["data_snapshot_id"]
    r = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    st = crepo.get_state("600000", "2026-12-15")
    assert st["status"] == "complete" and st["feature_snapshot_id"]
    assert st["data_snapshot_id"] == ds_before     # Data Snapshot 未重建


def test_collection_idempotent_and_conflict(fresh_db):
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    r2 = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert r2["skipped_count"] == 1
    with pytest.raises(ValueError):
        crepo.upsert_state("600000", "2026-12-15", content_hash="DIFFERENT")


# ---------------------- P1-01/P1-02：成熟持久化一致性 + 逐周期 ----------------------
def test_maturity_rejected_marks_error(fresh_db, monkeypatch):
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    monkeypatch.setattr(ps, "save_multitarget_labels",
                        lambda labels: {"input_count": len(labels), "inserted_count": 0,
                                        "reused_count": 0, "rejected_count": len(labels)})
    m = maturity_service.process_maturity(["600000"], today="2026-12-31")
    assert m["matured"] == 0
    mbh = crepo.maturity_by_horizon("600000")
    assert any("error" in v for v in mbh.values())


def test_maturity_requery_missing_marks_error(fresh_db, monkeypatch):
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: None)
    m = maturity_service.process_maturity(["600000"], today="2026-12-31")
    assert m["matured"] == 0


def test_horizon_maturity_split(fresh_db):
    # df 截止 2026-12-09，anchor=2026-12-07：T+1 目标(12-08)在 df 内→mature；T+3/T+5 目标超出→unavailable
    collector_service.run_daily_collection(
        ["600000"], trade_date="2026-12-07",
        _provider=_prov(end="2026-12-09", data_asof="2026-12-09", first_observed="2026-12-07T16:00:00"))
    maturity_service.process_maturity(["600000"], today="2026-12-31")
    mbh = crepo.maturity_by_horizon("600000")
    assert mbh.get("T+1", {}).get("mature", 0) >= 1
    assert mbh.get("T+3", {}).get("unavailable", 0) >= 1
    assert mbh["T+1"] != mbh["T+3"]     # 各周期独立，互不覆盖


# ---------------------- P1-03：状态查询失败不伪装为 0 ----------------------
def test_status_query_error_returns_unavailable(fresh_db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db down")
    monkeypatch.setattr(ps, "list_multitarget_labels", boom)
    qs = status_service.quality_status()
    assert qs["mature_label_count"] == "unavailable"
    assert any("multitarget_labels" in e for e in qs["query_errors"])


# ---------------------- P0-03：调度器 should_run / 锁 ----------------------
def test_scheduler_nontrading_day(fresh_db):
    info = scheduler.should_run(_dt.datetime(2026, 12, 19, 16, 0))   # Saturday
    assert info["should_run"] is False and info["reason"] == "not_trading_day"


def test_scheduler_before_close(fresh_db):
    info = scheduler.should_run(_dt.datetime(2026, 12, 16, 10, 0))
    assert info["should_run"] is False and info["reason"] == "before_close_or_delay"


def test_scheduler_after_close_runs(fresh_db):
    info = scheduler.should_run(_dt.datetime(2026, 12, 16, 16, 0))
    assert info["is_trading_day"] and info["after_close"] and info["should_run"] is True


def test_scheduler_already_done(fresh_db):
    crepo.record_run("r1", "2026-12-16", 0, 1, 1, 1, 0, "complete")
    info = scheduler.should_run(_dt.datetime(2026, 12, 16, 16, 0))
    assert info["already_done"] is True and info["should_run"] is False


def test_scheduler_lock_prevents_concurrent(fresh_db):
    assert scheduler._acquire_lock(60) is True
    try:
        r = scheduler.run_once(["600000"], trade_date="2026-12-15")
        assert r["status"] == "locked"
    finally:
        scheduler._release_lock()


# ---------------------- P1-05：策略收益基准 ----------------------
def test_p1_05_no_entry_nulls():
    f = le.derive_strategy_fields(None, 11.0, 12.0, 9.0, 3)
    assert f["entry_price"] is None
    for k in ("executable_return", "transaction_cost", "path_max_return_from_entry",
              "path_min_return_from_entry", "stop_loss_triggered", "take_profit_triggered"):
        assert f[k] is None


def test_p1_05_entry_relative_basis():
    # entry=10, path_high=12(→+20%), path_low=9(→-10%)：止盈/止损基于 entry 相对极值
    f = le.derive_strategy_fields(10.0, 11.0, 12.0, 9.0, 3)
    assert f["path_max_return_from_entry"] == round(0.20, 6)
    assert f["path_min_return_from_entry"] == round(-0.10, 6)
    assert f["take_profit_triggered"] is True and f["stop_loss_triggered"] is True
    # 与 anchor 收盘无关：即便 anchor 收盘不同，entry 相对极值只由 entry 决定
    f2 = le.derive_strategy_fields(10.0, 11.0, 10.3, 9.8, 3)
    assert f2["take_profit_triggered"] is False and f2["stop_loss_triggered"] is False
