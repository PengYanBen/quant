"""增量11 回归测试：生产 PIT 完整性 + 前向采集。

诚实原则：真实生产训练依赖真实 vendor vintage；东财无历史 Vintage → 相关深链路如实 BLOCKED。
本文件用**明确标注的合成证据**验证工程逻辑；采集测试用注入 provider（非真实网络）。
"""
import os
import sys
import json
import hashlib
import tempfile

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import phase1_store as ps
from app.prediction import label_engine as le
from app.prediction import pit_validation as pv
from app.prediction import trading_calendar as tcal
from app.prediction import config as pconfig
from app.prediction.collector import collection_repository as crepo
from app.prediction.collector import collector_service, maturity_service, snapshot_service, status_service


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    crepo._inited[0] = False
    crepo.init_collection_tables()
    yield tmp_path
    ps._inited[0] = False
    crepo._inited[0] = False


def _df(prices, dates, attrs=None):
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "open": [p[0] for p in prices], "high": [p[1] for p in prices],
        "low": [p[2] for p in prices], "close": [p[3] for p in prices],
        "volume": [1e6] * len(prices), "amount": [1e8] * len(prices), "pct_chg": [0.0] * len(prices),
    })
    df.attrs = attrs or {"source": "test", "adjust": "qfq"}
    return df


def _save_cal(days, ver="vtest"):
    days = sorted(days)
    ch = hashlib.sha256(json.dumps(days, separators=(",", ":")).encode()).hexdigest()
    info = {"version": ver, "source": "test", "coverage_start": days[0], "coverage_end": days[-1],
            "authoritative": True, "content_hash": ch, "calendar_version_id": "cal-" + ch[:16],
            "days": days, "fetched_at": "2020-01-01T00:00:00"}
    return ps.save_calendar_version(info)


# ===================== P0-01：Feature Snapshot 精确关联 =====================
def test_p0_01_strict_association_pass_and_blocked(fresh_db):
    snap = {"snapshot_id": "fsid1", "symbol": "600000", "anchor_date": "2026-12-07",
            "feature_version": "v1", "feature_schema_version": "v1", "source_data_version": "sdv1",
            "source_data_snapshot_id": "dsid1", "source_timestamp": "2026-12-07",
            "available_at": "2026-12-07T15:00:00+08:00", "feature_values": {"a": 1.0},
            "feature_quality": {}, "missing_feature_count": 0}
    ps.save_feature_snapshot(snap)
    ok = ps.find_feature_snapshot_strict("600000", "2026-12-07", "dsid1", "sdv1", "v1")
    assert ok["ok"] and ok["snapshot"]["source_data_snapshot_id"] == "dsid1"
    # 错误 source_data_snapshot_id → 精确查询必须 miss（无宽泛回退）
    bad = ps.find_feature_snapshot_strict("600000", "2026-12-07", "WRONG_DSID", "sdv1", "v1")
    assert (not bad["ok"]) and bad["reason"] == "feature_snapshot_missing"
    # 缺字段
    miss = ps.find_feature_snapshot_strict("600000", "2026-12-07", "", "sdv1", "v1")
    assert (not miss["ok"]) and "missing" in miss["reason"]


def test_p0_01_ambiguous_blocked(fresh_db):
    # 同一 (symbol, anchor, sdv, schema) 两个 feature_version → 严格查询命中 2 条 → ambiguous
    for fv in ("v1", "v2"):
        ps.save_feature_snapshot({"snapshot_id": "fs_" + fv, "symbol": "600000", "anchor_date": "2026-12-07",
            "feature_version": fv, "feature_schema_version": "v1", "source_data_version": "sdv1",
            "source_data_snapshot_id": "dsid1", "source_timestamp": "2026-12-07",
            "available_at": "2026-12-07T15:00:00+08:00", "feature_values": {"a": 1.0},
            "feature_quality": {}, "missing_feature_count": 0})
    r = ps.find_feature_snapshot_strict("600000", "2026-12-07", "dsid1", "sdv1", "v1")
    assert (not r["ok"]) and r["reason"] == "feature_snapshot_ambiguous"


# ===================== P0-02：历史日历版本真正参与计算 =====================
def test_p0_02_calendar_version_drives_target(fresh_db):
    days_A = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-01", "2026-12-31")]
    days_B = [d for d in days_A if d != "2026-12-10"]      # 假想 12-10 休市
    cidA = _save_cal(days_A, "vA")
    cidB = _save_cal(days_B, "vB")
    assert cidA != cidB
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-01", "2026-12-31")]
    prices = [(10, 10.5, 9.5, 10)] * len(dates)
    df = _df(prices, dates)
    a = {l["horizon"]: l for l in le.compute_multitarget_labels("600000", df, ["2026-12-07"], horizon_ids=["T+3"], calendar_version=cidA, today="2026-12-31")}
    b = {l["horizon"]: l for l in le.compute_multitarget_labels("600000", df, ["2026-12-07"], horizon_ids=["T+3"], calendar_version=cidB, today="2026-12-31")}
    assert a["T+3"]["target_date"] != b["T+3"]["target_date"], "不同历史日历版本必须给出不同 T+N 目标日"


def test_p0_02_calendar_tamper_and_missing_rejected(fresh_db):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-01", "2026-12-31")]
    cid = _save_cal(days, "vT")
    df = _df([(10, 10.5, 9.5, 10)] * len(days), days)
    # 篡改 content_hash → 必须拒绝
    with ps._lock, ps._conn() as c:
        c.execute("UPDATE calendar_version_records SET content_hash=? WHERE calendar_version_id=?", ("deadbeef", cid))
    with pytest.raises(ValueError) as ei:
        le.compute_multitarget_labels("600000", df, ["2026-12-07"], horizon_ids=["T+1"], calendar_version=cid, today="2026-12-31")
    assert "calendar_content_hash_mismatch" in str(ei.value)
    # 不存在的版本 → 拒绝
    with pytest.raises(ValueError) as ei2:
        le.compute_multitarget_labels("600000", df, ["2026-12-07"], horizon_ids=["T+1"], calendar_version="cal-nope", today="2026-12-31")
    assert "calendar_version_not_recoverable" in str(ei2.value)


# ===================== P0-03：Vendor 快照绑定 =====================
def test_p0_03_vendor_binding():
    ev = {"evidence_id": "e1", "provider": "eastmoney", "dataset": "ohlcv", "symbol": "600000",
          "data_vintage_id": "v1", "vendor_published_at": "2026-12-06T10:00:00",
          "content_hash": "abc", "verification_status": "verified", "adjust_factor_version": "qfq1"}
    label = {"provider": "eastmoney", "dataset": "ohlcv", "symbol": "600000", "data_vintage_id": "v1",
             "vendor_evidence_id": "e1", "adjustment_version": "qfq1"}
    ds = {"content_hash": "abc", "adjust_factor_version": "qfq1"}
    assert pv.validate_vendor_snapshot_binding(ev, label=label, data_snapshot=ds, prediction_at="2026-12-07T15:00:00+08:00")["ok"]
    badid = dict(label); badid["vendor_evidence_id"] = "eX"
    assert not pv.validate_vendor_snapshot_binding(ev, label=badid)["ok"]
    dsh = {"content_hash": "DIFFERENT", "adjust_factor_version": "qfq1"}
    assert not pv.validate_vendor_snapshot_binding(ev, label=label, data_snapshot=dsh)["ok"]
    # published 晚于预测时点
    assert not pv.validate_vendor_snapshot_binding(ev, label=label, data_snapshot=ds, prediction_at="2026-12-01T00:00:00+08:00")["ok"]


# ===================== P1-03：可执行/参考收益 + 策略字段持久化 =====================
def test_p1_03_return_and_strategy_fields_persist(fresh_db):
    rec = {"label_id": "lbl1", "symbol": "600000", "anchor_date": "2026-12-07", "horizon": "T+1",
           "label_status": "mature", "price_data_version": "v1", "calculation_version": "c1",
           "label_schema_version": "multitarget_label_v2",
           "reference_return_from_anchor_close": 0.1, "executable_return_from_next_open": 0.08,
           "entry_price": 10.0, "exit_price": 11.0, "holding_days": 1, "transaction_cost": 0.03,
           "executable_return": 0.07, "stop_loss_triggered": False, "take_profit_triggered": True}
    ps.save_multitarget_labels([rec])
    row = [x for x in ps.list_multitarget_labels("600000") if x["label_id"] == "lbl1"][0]
    assert row["reference_return_from_anchor_close"] == 0.1
    assert row["executable_return_from_next_open"] == 0.08
    assert row["entry_price"] == 10.0 and row["exit_price"] == 11.0 and row["holding_days"] == 1
    assert row["take_profit_triggered"] == 1 and row["stop_loss_triggered"] == 0


# ===================== Task D：策略字段派生 + 验证接口 =====================
def test_taskD_derive_and_validate():
    # 增量12 P1-05：路径极值/止盈止损以真实入场价(next_open)为基准
    f = le.derive_strategy_fields(10.0, 11.0, 12.0, 9.0, 3)  # entry=10, exit=11, path_high=12, path_low=9
    assert f["entry_price"] == 10.0 and f["exit_price"] == 11.0 and f["holding_days"] == 3
    assert f["path_max_return_from_entry"] == round(12.0 / 10 - 1, 6)
    assert f["path_min_return_from_entry"] == round(9.0 / 10 - 1, 6)
    assert f["take_profit_triggered"] is True and f["stop_loss_triggered"] is True
    assert f["transaction_cost"] is not None and f["executable_return"] is not None
    assert le.validate_strategy_fields(f)["ok"]
    # entry 缺失 → 依赖 entry 的字段全为 None（不用 anchor close 冒充）
    f2 = le.derive_strategy_fields(None, 11.0, 12.0, 9.0, 3)
    assert f2["entry_price"] is None and f2["executable_return"] is None
    assert f2["stop_loss_triggered"] is None and f2["take_profit_triggered"] is None
    assert not le.validate_strategy_fields({"entry_price": -1})["ok"]


# ===================== Task A：前向采集幂等 / 不覆盖 / 重启恢复 =====================
def _prov(seed=1):
    def _mk():
        rng = np.random.default_rng(seed); ret = rng.normal(0.0004, 0.01, 60)
        close = 50 * np.exp(np.cumsum(ret))
        df = pd.DataFrame({"date": pd.bdate_range(end="2026-12-15", periods=60), "open": close,
                           "high": close * 1.01, "low": close * 0.99, "close": close,
                           "volume": 1e6, "amount": 1e8, "pct_chg": 0.0})
        df.attrs = {"source": "eastmoney", "adjust": "qfq", "data_asof": "2026-12-15", "adjust_factor_version": "qfq1"}
        return df
    def fetch(sym, days=None):
        class Q:
            ok = True; source = "eastmoney"; adjust = "qfq"; data_asof = "2026-12-15"; reason = None
        return _mk(), Q(), {"symbol": sym, "provider": "eastmoney", "first_observed_at": "2026-12-15T16:00:00",
                            "data_as_of": "2026-12-15", "vendor_published_at": None, "ok": True, "reason": None}
    return fetch


def test_taskA_collection_idempotent_and_no_overwrite(fresh_db):
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", "2027-12-31")], fetched_at="2020-01-01T00:00:00")
    r1 = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert r1["ok_count"] == 1
    st = crepo.get_state("600000", "2026-12-15")
    assert st["status"] == "complete" and st["data_snapshot_id"] and st["feature_snapshot_id"]
    assert st["pit_class"] == "forward_observed"  # 增量12.1 P0-02：无 prediction_cutoff 的按日前向观察为 forward_observed（非 strict pass）
    # 幂等：再次运行跳过
    r2 = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert r2["skipped_count"] == 1
    # 内容变化 → 冲突（不覆盖旧快照）
    with pytest.raises(ValueError):
        crepo.upsert_state("600000", "2026-12-15", content_hash="DIFFERENT_HASH")
    tcal._reset_for_test()


def test_taskA_restart_recovery_and_maturity_status(fresh_db):
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", "2027-12-31")], fetched_at="2020-01-01T00:00:00")
    collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    # 模拟重启：重新从 DB 读状态（不清库）→ 再跑仍跳过（状态持久化恢复）
    crepo._inited[0] = False
    r = collector_service.run_daily_collection(["600000"], trade_date="2026-12-15", _provider=_prov())
    assert r["skipped_count"] == 1
    # 成熟处理可运行且不崩
    m = maturity_service.process_maturity(["600000"], today="2026-12-31")
    assert set(m.keys()) >= {"matured", "pending", "failed"}
    # 状态面板来自真实 DB
    qs = status_service.quality_status()
    for k in ("total_snapshots", "real_pit_snapshots", "historical_non_pit_snapshots", "vendor_vintage_count",
              "feature_snapshot_count", "mature_label_count", "blocked_label_count", "by_horizon", "by_symbol"):
        assert k in qs
    assert qs["total_snapshots"] >= 1 and qs["feature_snapshot_count"] >= 1
    tcal._reset_for_test()


def test_historical_non_pit_classification():
    assert snapshot_service.classify_pit("2026-01-01", "2026-12-15T16:00:00") == "historical_non_pit"
    assert snapshot_service.classify_pit("2026-12-15", "2026-12-15T16:00:00") == "forward_observed"  # 增量12.1 P0-02
