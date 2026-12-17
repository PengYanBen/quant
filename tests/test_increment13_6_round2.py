"""增量13.6 · PR#2 第二轮 Review 修复 · 验收测试。

覆盖：
- P0-01 多周期真实参与：只传 T+1 仅 T+1；T+1/T+3、T+1/T+3/T+5 全部进入计算；缺事件/周期错配/异快照/异特征快照拒绝；
  各周期分布分别保留（改 T+3 不影响 T+1）。
- P1-01 历史证据资格 vs 实时执行资格分离（互不污染）。
- P0-02 复权识别：None/""/unknown → UNKNOWN；qfq/hfq → ADJUSTED_ONLY；raw/none/bfq → RAW；冲突/旧快照缺字段 → UNKNOWN。
- P0-03 快照一致性：data_asof≠date_max / row_count / content_hash / 重复日期 → 拒绝。
- P0-04 交易日历可信：权威正常；fallback 不 ready；空日历/覆盖不足/异常 → 拒绝。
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

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction import trading_calendar as tcal
from app.prediction.decision import decision_repository as dr
from app.prediction.decision import decision_api as da
from app.prediction.decision import decision_input_resolver as res


def _full_cal():
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2015-01-01", "2027-12-31")]


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    ps.init_phase1_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    dr._inited.discard(db); dr.init_decision_tables()
    tcal.set_calendar_for_test(_full_cal(), source="test", fetched_at="2026-12-17T00:00:00")
    yield db
    ps._inited[0] = False
    pe._inited.discard(db); dr._inited.discard(db)
    tcal._reset_for_test()


def _synth(n=45, seed=5):
    rng = np.random.default_rng(seed)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1_000_000, 4_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-16"), periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                         "close": close, "volume": vol, "amount": vol * close})


def _dist(base):
    return {"close": {"p10": base * 0.97, "p25": base * 0.99, "p50": base * 1.01, "p75": base * 1.02, "p90": base * 1.03},
            "high": {"p10": base * 1.00, "p25": base * 1.01, "p50": base * 1.02, "p75": base * 1.03, "p90": base * 1.05},
            "low": {"p10": base * 0.95, "p25": base * 0.97, "p50": base * 0.98, "p75": base * 0.99, "p90": base * 1.00}}


def _seed_snapshot(sym="600000", adjust="none", data_asof="2026-12-16", seed=5, adjust_method=None):
    from app.prediction import data_versioning as dv
    df = _synth(seed=seed)
    df.attrs = {"source": "eastmoney", "adjust": (adjust if adjust is not None else "unknown"),
                "adjust_factor_version": "v1"}
    f = dv.data_snapshot_fields(df)
    dsid = ps.save_data_snapshot_metadata(
        sym, f["source"], adjust, data_asof, f["content_hash"], content_hash=f["content_hash"],
        row_count=f["row_count"], date_min=f["date_min"], date_max=f["date_max"],
        schema_version=f["schema_version"], fetched_at="2026-12-16T15:00:00",
        content_json=f.get("content_json"), source_version=f.get("source_version"),
        adjust_method=adjust_method, adjust_factor_version="v1")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": data_asof, "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    return dsid, fid, float(df["close"].iloc[-1])


def _mk_event(dsid, fid, horizon="T+1", data_as_of="2026-12-16", cutoff="2026-12-16T16:00:00", base=10.0,
              feature_version="f1"):
    return pe.create_prediction_event(
        symbol="600000", horizon=horizon,
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id=dsid, feature_snapshot_id=fid,
        model_name="statistical_mc", model_version="v1", feature_version=feature_version,
        source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
        data_as_of=data_as_of, first_observed_at="2026-12-16T15:00:00",
        data_fetched_at="2026-12-16T15:00:00", prediction_cutoff=cutoff, pred_distribution=_dist(base))


def _seed_event(sym="600000", adjust="none", horizon="T+1", base=None):
    dsid, fid, close = _seed_snapshot(sym=sym, adjust=adjust)
    ev = _mk_event(dsid, fid, horizon=horizon, base=(base if base is not None else close))
    return dsid, fid, ev, close


def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(); app.include_router(da.router)
    return TestClient(app)


def _post_full(body):
    return _client().post("/api/prediction/decision/full", json=body).json()["decision"]


# ============================ P0-01 多周期真实参与 ============================
def test_single_T1_only(fresh_db):
    dsid, fid, ev, close = _seed_event(horizon="T+1")
    dec = _post_full({"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]})
    assert dec["multi_horizon"]["requested"] == ["T+1"]
    assert dec["multi_horizon"]["computed"] == ["T+1"]
    assert set(dec["per_horizon"].keys()) == {"T+1"}


def test_two_horizons_both_computed(fresh_db):
    dsid, fid, close = _seed_snapshot()
    e1 = _mk_event(dsid, fid, horizon="T+1", base=close)
    e3 = _mk_event(dsid, fid, horizon="T+3", base=close)
    dec = _post_full({"symbol": "600000",
                      "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}})
    assert set(dec["multi_horizon"]["computed"]) == {"T+1", "T+3"}
    assert set(dec["per_horizon"].keys()) == {"T+1", "T+3"}


def test_three_horizons_all_computed(fresh_db):
    dsid, fid, close = _seed_snapshot()
    es = {h: _mk_event(dsid, fid, horizon=h, base=close) for h in ("T+1", "T+3", "T+5")}
    body = {"symbol": "600000", "prediction_event_ids": {h: e["prediction_event_id"] for h, e in es.items()}}
    dec = _post_full(body)
    assert set(dec["multi_horizon"]["computed"]) == {"T+1", "T+3", "T+5"}
    assert set(dec["per_horizon"].keys()) == {"T+1", "T+3", "T+5"}


def test_missing_horizon_event_rejected(fresh_db):
    dsid, fid, close = _seed_snapshot()
    e1 = _mk_event(dsid, fid, horizon="T+1", base=close)
    dec = _post_full({"symbol": "600000",
                      "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": "pe-nonexistent"}})
    assert dec.get("status") == "BLOCKED"
    assert any("prediction_event_missing" in str(r) for r in (dec.get("blocked_reasons") or []))


def test_horizon_key_event_mismatch_rejected(fresh_db):
    dsid, fid, close = _seed_snapshot()
    e3 = _mk_event(dsid, fid, horizon="T+3", base=close)   # 实际 T+3 事件却挂在 T+1 key
    dec = _post_full({"symbol": "600000", "prediction_event_ids": {"T+1": e3["prediction_event_id"]}})
    assert dec.get("status") == "BLOCKED"
    assert any("horizon_event_mismatch" in str(r) for r in (dec.get("blocked_reasons") or []))


def test_different_snapshot_rejected(fresh_db):
    dsid1, fid1, c1 = _seed_snapshot(seed=5)
    dsid2, fid2, c2 = _seed_snapshot(seed=8)
    assert dsid1 != dsid2
    e1 = _mk_event(dsid1, fid1, horizon="T+1", base=c1)
    e3 = _mk_event(dsid2, fid2, horizon="T+3", base=c2)
    dec = _post_full({"symbol": "600000",
                      "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}})
    assert dec.get("status") == "BLOCKED"
    assert any("multi_horizon_snapshot_mismatch" in str(r) for r in (dec.get("blocked_reasons") or []))


def test_feature_snapshot_mismatch_rejected(fresh_db):
    dsid, fid1, close = _seed_snapshot(seed=5)
    # 同一 data snapshot 再加一个不同 feature snapshot
    fid2 = ps.save_feature_snapshot({"symbol": "600000", "anchor_date": "2026-12-16", "feature_version": "f2",
                                     "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                     "feature_schema_version": "fsv1",
                                     "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    assert fid1 != fid2
    e1 = _mk_event(dsid, fid1, horizon="T+1", base=close)
    e3 = _mk_event(dsid, fid2, horizon="T+3", base=close)
    dec = _post_full({"symbol": "600000",
                      "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}})
    assert dec.get("status") == "BLOCKED"
    assert any("feature_snapshot_mismatch" in str(r) for r in (dec.get("blocked_reasons") or []))


def test_per_horizon_distribution_retained(fresh_db):
    dsid, fid, close = _seed_snapshot()
    e1 = _mk_event(dsid, fid, horizon="T+1", base=10.0)
    e3 = _mk_event(dsid, fid, horizon="T+3", base=20.0)   # 明显不同分布
    dec = _post_full({"symbol": "600000",
                      "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}})
    q1 = dec["per_horizon"]["T+1"]["quantiles"]["p50"]
    q3 = dec["per_horizon"]["T+3"]["quantiles"]["p50"]
    assert abs(q1 - 10.0 * 1.01) < 1e-6     # 来自 T+1 事件分布
    assert abs(q3 - 20.0 * 1.01) < 1e-6     # 来自 T+3 事件分布（未被 T+1 覆盖）


# ============================ P1-01 历史资格 vs 实时执行 ============================
def test_readiness_split_strict_hist_independent_of_live():
    # STRICT_PIT：历史资格恒 HISTORICAL_STRICT，即便实时输入未 ready（如缺券商成本）
    r = da._readiness_split({"status": "OK"},
                            {"evidence_mode": "STRICT_PIT", "decision_input_ready": False,
                             "trading_price_status": "RAW_TRADE_PRICE", "status_uncertain": True,
                             "trading_rule_status": "UNCERTAIN", "cost_config_status": "UNCERTAIN", "freshness_ok": True})
    assert r["historical_evidence_readiness"] == "HISTORICAL_STRICT"
    assert r["live_execution_readiness"] != "LIVE_READY"


def test_readiness_split_live_observed():
    r = da._readiness_split({"status": "OK"},
                            {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": False})
    assert r["historical_evidence_readiness"] == "HISTORICAL_UNVERIFIED"
    assert r["live_execution_readiness"] == "LIVE_ESTIMATE"


def test_readiness_split_none_not_ready():
    r = da._readiness_split({"status": "OK"}, {"evidence_mode": "NONE"})
    assert r["historical_evidence_readiness"] == "INSUFFICIENT_EVIDENCE"
    assert r["live_execution_readiness"] != "LIVE_READY"


def test_readiness_split_blocked():
    # NONE 证据 + 决策阻断 → 历史资格 BLOCKED、实时执行 BLOCKED
    r = da._readiness_split({"status": "BLOCKED"}, {"evidence_mode": "NONE"})
    assert r["historical_evidence_readiness"] == "BLOCKED"
    assert r["live_execution_readiness"] == "BLOCKED"
    # LIVE_OBSERVED 证据：历史资格为 HISTORICAL_UNVERIFIED（独立于实时阻断），实时仍 BLOCKED
    r2 = da._readiness_split({"status": "BLOCKED"}, {"evidence_mode": "LIVE_OBSERVED"})
    assert r2["historical_evidence_readiness"] == "HISTORICAL_UNVERIFIED"
    assert r2["live_execution_readiness"] == "BLOCKED"


def test_api_exposes_both_readiness_fields(fresh_db):
    dsid, fid, ev, close = _seed_event()
    dec = _post_full({"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]})
    assert "historical_evidence_readiness" in dec
    assert "live_execution_readiness" in dec
    assert dec["live_execution_readiness"] in ("LIVE_READY", "LIVE_ESTIMATE", "INSUFFICIENT_EVIDENCE", "BLOCKED")


# ============================ P0-02 复权识别 ============================
@pytest.mark.parametrize("adjust,expected,raw_ok", [
    ("raw", "RAW_TRADE_PRICE", True),
    ("none", "RAW_TRADE_PRICE", True),
    ("bfq", "RAW_TRADE_PRICE", True),
    ("qfq", "ADJUSTED_ONLY_NOT_TRADABLE", False),
    ("hfq", "ADJUSTED_ONLY_NOT_TRADABLE", False),
    ("unknown", "ADJUSTMENT_UNKNOWN", False),
    ("", "ADJUSTMENT_UNKNOWN", False),
    (None, "ADJUSTMENT_UNKNOWN", False),
])
def test_adjust_classification(fresh_db, adjust, expected, raw_ok):
    dsid, fid, close = _seed_snapshot(adjust=adjust)
    ev = _mk_event(dsid, fid, base=close)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True, rv.get("blocked_reasons")
    assert rv["trading_price_status"] == expected
    if raw_ok:
        assert rv["raw_trade_price"] is not None
    else:
        assert rv["raw_trade_price"] is None
        assert rv["decision_input_ready"] is False


def test_adjust_method_conflict(fresh_db):
    dsid, fid, close = _seed_snapshot(adjust="raw", adjust_method="qfq")
    ev = _mk_event(dsid, fid, base=close)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True
    assert rv["trading_price_status"] == "ADJUSTMENT_UNKNOWN"
    assert rv["raw_trade_price"] is None


# ============================ P0-03 快照一致性 ============================
def _seed_custom(sym="600000", df=None, adjust="none", data_asof=None, date_min=None, date_max=None,
                 row_count=None, content_hash=None):
    from app.prediction import data_versioning as dv
    df = df if df is not None else _synth()
    df.attrs = {"source": "eastmoney", "adjust": adjust, "adjust_factor_version": "v1"}
    f = dv.data_snapshot_fields(df)
    asof = data_asof if data_asof is not None else f["date_max"]
    dsid = ps.save_data_snapshot_metadata(
        sym, f["source"], adjust, asof, f["content_hash"],
        content_hash=(content_hash if content_hash is not None else f["content_hash"]),
        row_count=(row_count if row_count is not None else f["row_count"]),
        date_min=(date_min if date_min is not None else f["date_min"]),
        date_max=(date_max if date_max is not None else f["date_max"]),
        schema_version=f["schema_version"], fetched_at="2026-12-16T15:00:00",
        content_json=f.get("content_json"), source_version=f.get("source_version"),
        adjust_method=adjust, adjust_factor_version="v1")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    return dsid, fid


def test_snapshot_data_asof_vs_date_max_mismatch(fresh_db):
    dsid, fid = _seed_custom(data_asof="2026-12-15")   # data_asof != date_max(2026-12-16)
    ev = _mk_event(dsid, fid, data_as_of="2026-12-15", base=10.0)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("snapshot_inconsistent" in r for r in rv["blocked_reasons"])


def test_snapshot_row_count_mismatch(fresh_db):
    dsid, fid = _seed_custom(row_count=3)
    ev = _mk_event(dsid, fid, base=10.0)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("row_count_mismatch" in r for r in rv["blocked_reasons"])


def test_snapshot_content_hash_mismatch(fresh_db):
    dsid, fid = _seed_custom(content_hash="deadbeef" * 8)
    ev = _mk_event(dsid, fid, base=10.0)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("content_hash_mismatch" in r for r in rv["blocked_reasons"])


def test_snapshot_duplicate_date(fresh_db):
    df = _synth()
    df = pd.concat([df, df.iloc[[-1]]], ignore_index=True)   # 制造重复日期
    dsid, fid = _seed_custom(df=df)
    ev = _mk_event(dsid, fid, base=10.0)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("duplicate_date" in r for r in rv["blocked_reasons"])


# ============================ P0-04 交易日历可信 ============================
def test_authoritative_calendar_ok(fresh_db):
    # fixture 已注入 source=test（权威）
    dsid, fid, ev, close = _seed_event()
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True
    assert rv["calendar_authoritative"] is True
    assert rv["freshness_ok"] is True


def test_fallback_calendar_not_ready(fresh_db):
    tcal.set_calendar_for_test(_full_cal(), source="fallback_weekday", fetched_at=None)
    dsid, fid, ev, close = _seed_event()
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True                 # 仍可解析价格（估算），但不作为权威通过
    assert rv["calendar_authoritative"] is False
    assert rv["freshness_ok"] is False
    assert rv["decision_input_ready"] is False


def test_empty_calendar_blocked(fresh_db):
    tcal.set_calendar_for_test([], source="test", fetched_at="2026-12-17T00:00:00")
    dsid, fid, ev, close = _seed_event()
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("calendar_empty" in r for r in rv["blocked_reasons"])


def test_calendar_coverage_insufficient(fresh_db):
    # 仅覆盖到 2026-11，cutoff 2026-12-16 超出 → 阻断
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2015-01-01", "2026-11-30")]
    tcal.set_calendar_for_test(days, source="test", fetched_at="2026-12-17T00:00:00")
    dsid, fid, ev, close = _seed_event()
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("coverage" in r for r in rv["blocked_reasons"])


def test_calendar_exception_blocked(fresh_db, monkeypatch):
    dsid, fid, ev, close = _seed_event()
    def _boom(a, b):
        raise RuntimeError("cal boom")
    monkeypatch.setattr(tcal, "trading_days_between", _boom)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("time_computation_error" in r for r in rv["blocked_reasons"])
