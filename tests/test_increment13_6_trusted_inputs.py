"""增量13.6 · P0-05 服务器端可信决策输入 · 验收测试。

验证正式决策不再信任客户端：
- 改 current_price 不影响服务器行情（用 Data Snapshot 重建价）；
- 改 cost_config 不影响服务器成本配置（用服务器版本化配置）；
- board / 涨跌停规则由服务器端证券状态推导（按代码板块）；
- 异常 risk_params（越界/未知键/类型错）必须拒绝（BLOCKED）；
- 缺 Data Snapshot 必须阻断。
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
from app.prediction.decision import decision_repository as dr
from app.prediction.decision import decision_input_resolver
from app.prediction.decision import schemas


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    ps.init_phase1_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    dr._inited.discard(db); dr.init_decision_tables()
    yield db
    ps._inited[0] = False
    pe._inited.discard(db); dr._inited.discard(db)


def _synth(n=50, seed=5):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0003, 0.015, n)
    close = 10.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1_000_000, 4_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-16"), periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                         "close": close, "volume": vol, "amount": vol * close})


def _seed_full(sym="600000"):
    from app.prediction import data_versioning as dv
    df = _synth()
    fields = dv.data_snapshot_fields(df)
    dsid = ps.save_data_snapshot_metadata(
        sym, fields["source"], fields["adjust"], "2026-12-16", fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"], schema_version=fields["schema_version"],
        fetched_at="2026-12-16T15:00:00", content_json=fields.get("content_json"),
        source_version=fields.get("source_version"), adjust_method=fields.get("adjust_method"),
        adjust_factor_version="v1")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    last = float(df["close"].iloc[-1])
    dist = {"close": {"p10": last * 0.97, "p25": last * 0.99, "p50": last * 1.01, "p75": last * 1.02, "p90": last * 1.03},
            "high": {"p10": last * 1.00, "p25": last * 1.01, "p50": last * 1.02, "p75": last * 1.03, "p90": last * 1.05},
            "low": {"p10": last * 0.95, "p25": last * 0.97, "p50": last * 0.98, "p75": last * 0.99, "p90": last * 1.00}}
    ev = pe.create_prediction_event(
        symbol=sym, horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id=dsid, feature_snapshot_id=fid,
        model_name="statistical_mc", model_version="v1", feature_version="f1",
        source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
        data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
        data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00",
        pred_distribution=dist)
    return dsid, fid, ev, last


def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.prediction.decision import decision_api
    app = FastAPI(); app.include_router(decision_api.router)
    return TestClient(app)


# 1) 改客户端 current_price 不影响服务器行情
def test_client_price_ignored(fresh_db):
    dsid, fid, ev, close = _seed_full()
    body = {"symbol": "600000", "prediction_event_id": ev["prediction_event_id"], "current_price": 999.0}
    dec = _client().post("/api/prediction/decision/full", json=body).json()["decision"]
    assert abs(float(dec["current_price"]) - close) < 1e-6, (dec.get("current_price"), close)
    assert abs(float(dec["current_price"]) - 999.0) > 1.0
    tr = dec.get("trusted_input_resolution") or {}
    assert abs(float(tr.get("current_price")) - round(close, 4)) < 1e-4


# 2) 改客户端 cost_config 不影响服务器成本配置
def test_client_cost_config_ignored(fresh_db):
    dsid, fid, ev, close = _seed_full()
    body = {"symbol": "600000", "prediction_event_id": ev["prediction_event_id"],
            "cost_config": {"commission_rate": 0.5, "commission_min": 0.0, "cost_status": "broker_verified"}}
    dec = _client().post("/api/prediction/decision/full", json=body).json()["decision"]
    tr = dec.get("trusted_input_resolution") or {}
    assert tr.get("cost_config_version") == decision_input_resolver.SERVER_COST_CONFIG_VERSION


# 3) board / 涨跌停规则由服务器端证券状态推导（创业板 20%），与客户端无关
def test_server_board_rule_authoritative(fresh_db):
    dsid, fid, ev, close = _seed_full(sym="300750")
    rv = decision_input_resolver.resolve_trusted_inputs("300750", ev)
    assert rv["ok"], rv.get("blocked_reasons")
    assert rv["board"] == "chinext"
    assert abs(rv["calculation_trace"]["limit_up_pct"] - 0.20) < 1e-9
    assert rv["calculation_trace"]["quote_type"] == "close"


# 4) 异常 risk_params 拒绝（越界）
def test_invalid_risk_params_rejected(fresh_db):
    dsid, fid, ev, close = _seed_full()
    body = {"symbol": "600000", "prediction_event_id": ev["prediction_event_id"],
            "risk_params": {"r_min": 5.0}}
    dec = _client().post("/api/prediction/decision/full", json=body).json()["decision"]
    assert dec.get("status") == schemas.DECISION_BLOCKED
    assert any("invalid_risk_params" in str(r) for r in (dec.get("blocked_reasons") or []))


# 5) 未知 risk 键 → 拒绝
def test_unknown_risk_param_rejected(fresh_db):
    dsid, fid, ev, close = _seed_full()
    ok, issues, norm = decision_input_resolver.validate_risk_params({"hack_limit": 1})
    assert ok is False and any("unknown_risk_param" in x for x in issues)


# 6) 缺 Data Snapshot → 阻断
def test_missing_snapshot_blocked(fresh_db):
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id="ds-missing",
        feature_snapshot_id="fs-missing", model_name="m", model_version="v1",
        data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
        prediction_cutoff="2026-12-16T16:00:00",
        pred_distribution={"close": {"p10": 9.7, "p25": 9.9, "p50": 10.1, "p75": 10.2, "p90": 10.3},
                           "high": {"p10": 10.0, "p25": 10.1, "p50": 10.2, "p75": 10.3, "p90": 10.5},
                           "low": {"p10": 9.5, "p25": 9.7, "p50": 9.8, "p75": 9.9, "p90": 10.0}})
    body = {"symbol": "600000", "prediction_event_id": ev["prediction_event_id"]}
    dec = _client().post("/api/prediction/decision/full", json=body).json()["decision"]
    assert dec.get("status") == schemas.DECISION_BLOCKED
    assert any("data_snapshot" in str(r) for r in (dec.get("blocked_reasons") or []))


# 7) 事件 symbol 与请求 symbol 不一致 → 阻断
def test_event_symbol_mismatch_blocked(fresh_db):
    dsid, fid, ev, close = _seed_full(sym="600000")
    body = {"symbol": "300750", "prediction_event_id": ev["prediction_event_id"]}
    dec = _client().post("/api/prediction/decision/full", json=body).json()["decision"]
    assert dec.get("status") == schemas.DECISION_BLOCKED
