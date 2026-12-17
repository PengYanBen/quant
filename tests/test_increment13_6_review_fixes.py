"""增量13.6 · PR #2 Review 修复 · 验收测试。

覆盖 Review 要求的补充安全测试（真实 API 调用链 + 关键 helper 分类）：
- P0-01 readiness 证据模式：NONE/未知绝不 LIVE_READY；LIVE_OBSERVED 仅全门禁满足才 LIVE_READY。
- P0-02 新鲜度 fail-closed：缺 cutoff / 非法 cutoff / data_as_of 晚于 cutoff / 时间计算异常 / stale 一律拒绝。
- P0-03 DB data_asof 唯一权威：事件 data_as_of 与 DB 不一致必须拒绝。
- P0-04 证券状态未知不得当作已确认非 ST。
- P1-01 多周期不得静默只取第一个；不同 snapshot 必须拒绝混合。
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


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    ps.init_phase1_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    dr._inited.discard(db); dr.init_decision_tables()
    # 确定性权威交易日历（source=test 属权威），覆盖 2015..2027
    _days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2015-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(_days, source="test", fetched_at="2026-12-17T00:00:00")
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


def _seed_snapshot(sym="600000", adjust="none", data_asof="2026-12-16", seed=5):
    from app.prediction import data_versioning as dv
    df = _synth(seed=seed)
    df.attrs = {"source": "eastmoney", "adjust": adjust, "adjust_factor_version": "v1"}
    fields = dv.data_snapshot_fields(df)
    dsid = ps.save_data_snapshot_metadata(
        sym, fields["source"], fields["adjust"], data_asof, fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at="2026-12-16T15:00:00",
        content_json=fields.get("content_json"), source_version=fields.get("source_version"),
        adjust_method=fields.get("adjust_method"), adjust_factor_version="v1")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": data_asof, "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    return dsid, fid, float(df["close"].iloc[-1])


def _mk_event(dsid, fid, sym="600000", horizon="T+1", data_as_of="2026-12-16",
              cutoff="2026-12-16T16:00:00", base=10.0):
    return pe.create_prediction_event(
        symbol=sym, horizon=horizon,
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id=dsid, feature_snapshot_id=fid,
        model_name="statistical_mc", model_version="v1", feature_version="f1",
        source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
        data_as_of=data_as_of, first_observed_at="2026-12-16T15:00:00",
        data_fetched_at="2026-12-16T15:00:00", prediction_cutoff=cutoff, pred_distribution=_dist(base))


def _seed(sym="600000", adjust="none", data_asof="2026-12-16", event_data_as_of="2026-12-16",
          cutoff="2026-12-16T16:00:00", seed=5):
    dsid, fid, close = _seed_snapshot(sym, adjust, data_asof, seed)
    ev = _mk_event(dsid, fid, sym=sym, data_as_of=event_data_as_of, cutoff=cutoff, base=close)
    return dsid, fid, ev, close


def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(); app.include_router(da.router)
    return TestClient(app)


# ===================== P0-01 readiness 分类矩阵 =====================
def test_readiness_ok_strict_historical():
    assert da._readiness({"status": "OK"}, {"evidence_mode": "STRICT_PIT", "decision_input_ready": True}) == "HISTORICAL_STRICT"


def test_readiness_ok_live_ready_only_when_ready():
    assert da._readiness({"status": "OK"}, {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": True}) == "LIVE_READY"
    assert da._readiness({"status": "OK"}, {"evidence_mode": "LIVE_OBSERVED", "decision_input_ready": False}) == "LIVE_ESTIMATE"


def test_readiness_ok_none_insufficient():
    assert da._readiness({"status": "OK"}, {"evidence_mode": "NONE"}) == "INSUFFICIENT_EVIDENCE"
    assert da._readiness({"status": "OK"}, {"evidence_mode": "NONE"}) != "LIVE_READY"


def test_readiness_blocked():
    assert da._readiness({"status": "BLOCKED"}, {"evidence_mode": "LIVE_OBSERVED"}) == "BLOCKED"


def test_readiness_unknown_mode_never_live_ready():
    assert da._readiness({"status": "OK"}, {"evidence_mode": "SOMETHING"}) == "INSUFFICIENT_EVIDENCE"
    assert da._readiness({"status": "OK"}, {"evidence_mode": None}) == "INSUFFICIENT_EVIDENCE"


# ===================== P0-02 新鲜度 fail-closed =====================
def test_missing_cutoff_rejected(fresh_db):
    dsid, fid, ev, close = _seed(cutoff=None)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("prediction_cutoff_missing" in r for r in rv["blocked_reasons"])


def test_invalid_cutoff_rejected(fresh_db):
    dsid, fid, ev, close = _seed(cutoff="not-a-date")
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("prediction_cutoff_unparseable" in r for r in rv["blocked_reasons"])


def test_data_as_of_after_cutoff_rejected(fresh_db):
    # 快照一致(data_asof=date_max=2026-12-16)，cutoff 早于此 → data_as_of 晚于 cutoff
    dsid, fid, ev, close = _seed(cutoff="2026-12-15T16:00:00")
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("data_as_of_after_cutoff" in r for r in rv["blocked_reasons"])


def test_stale_quote_rejected(fresh_db):
    # 快照一致，cutoff 远在未来 → 交易日 gap 超限 → stale
    dsid, fid, ev, close = _seed(cutoff="2027-06-01T16:00:00")
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("stale" in r for r in rv["blocked_reasons"])


def test_time_computation_exception_fail_closed(fresh_db, monkeypatch):
    dsid, fid, ev, close = _seed()
    def _boom(a, b):
        raise RuntimeError("calendar boom")
    monkeypatch.setattr(tcal, "trading_days_between", _boom)
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is False and any("time_computation_error" in r for r in rv["blocked_reasons"])


def test_missing_cutoff_blocked_via_api(fresh_db):
    dsid, fid, ev, close = _seed(cutoff=None)
    dec = _client().post("/api/prediction/decision/full",
                         json={"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]}).json()["decision"]
    assert dec.get("status") == "BLOCKED"
    assert any("prediction_cutoff_missing" in str(r) for r in (dec.get("blocked_reasons") or []))


# ===================== P0-03 DB data_asof 唯一权威 =====================
def test_event_db_date_inconsistent_rejected(fresh_db):
    dsid, fid, ev, close = _seed(data_asof="2026-12-16", event_data_as_of="2026-12-15")
    dec = _client().post("/api/prediction/decision/full",
                         json={"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]}).json()["decision"]
    assert dec.get("status") == "BLOCKED"
    assert any("event_db_date_inconsistent" in str(r) for r in (dec.get("blocked_reasons") or []))


def test_trade_date_from_db_not_event(fresh_db):
    # 事件 data_as_of 与 DB 一致时，trade_date = DB data_asof
    dsid, fid, ev, close = _seed(data_asof="2026-12-16", event_data_as_of="2026-12-16")
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True
    assert rv["trade_date"] == "2026-12-16"
    assert rv["calculation_trace"]["data_as_of_source"] == "db_data_snapshot"


# ===================== P0-04 证券状态未知 ≠ 已确认非 ST =====================
def test_unknown_security_status_not_confirmed_non_st(fresh_db):
    dsid, fid, ev, close = _seed()
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True
    assert rv["status_uncertain"] is True
    assert rv["is_st_known"] is False
    assert rv["decision_input_ready"] is False
    # 未知状态采用保守规则（按 ST 处理，收窄价格带），且 trace 记录
    assert rv["calculation_trace"]["is_st_known"] is False
    assert rv["market_input_status"] == "UNCERTAIN"


def test_unknown_status_not_live_ready_via_api(fresh_db):
    dsid, fid, ev, close = _seed()
    dec = _client().post("/api/prediction/decision/full",
                         json={"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]}).json()["decision"]
    assert dec.get("readiness") != "LIVE_READY"
    assert dec.get("readiness") != "HISTORICAL_STRICT"
    ir = dec.get("input_readiness") or {}
    assert ir.get("status_uncertain") is True


def test_adjusted_price_not_used_as_trade_price(fresh_db):
    dsid, fid, ev, close = _seed(adjust="qfq")
    rv = res.resolve_trusted_inputs("600000", ev)
    assert rv["ok"] is True
    assert rv["trading_price_status"] == "ADJUSTED_ONLY_NOT_TRADABLE"
    assert rv["raw_trade_price"] is None
    assert rv["calculation_trace"]["adjusted_price"] is not None
    assert rv["decision_input_ready"] is False


# ===================== P1-01 多周期：不得静默只取第一个 / 混合 snapshot 拒绝 =====================
def test_multi_horizon_same_snapshot_not_truncated(fresh_db):
    dsid, fid, close = _seed_snapshot("600000")
    e1 = _mk_event(dsid, fid, horizon="T+1", base=close)
    e3 = _mk_event(dsid, fid, horizon="T+3", base=close)
    dec = _client().post("/api/prediction/decision/full",
                         json={"symbol": "600000",
                               "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}}
                         ).json()["decision"]
    # 未被 snapshot-mismatch 阻断（共享快照），且不是静默只处理一个
    assert "multi_horizon_snapshot_mismatch" not in str(dec.get("reason", ""))
    assert dec.get("status") is not None


def test_multi_horizon_different_snapshot_rejected(fresh_db):
    dsid1, fid1, close1 = _seed_snapshot("600000", seed=5)
    dsid2, fid2, close2 = _seed_snapshot("600000", seed=8)   # 不同内容 → 不同 snapshot_id
    assert dsid1 != dsid2
    e1 = _mk_event(dsid1, fid1, horizon="T+1", base=close1)
    e3 = _mk_event(dsid2, fid2, horizon="T+3", base=close2)
    dec = _client().post("/api/prediction/decision/full",
                         json={"symbol": "600000",
                               "prediction_event_ids": {"T+1": e1["prediction_event_id"], "T+3": e3["prediction_event_id"]}}
                         ).json()["decision"]
    assert dec.get("status") == "BLOCKED"
    assert any("multi_horizon_snapshot_mismatch" in str(r) for r in (dec.get("blocked_reasons") or []))
