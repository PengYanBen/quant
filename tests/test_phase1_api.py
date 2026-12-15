"""Phase 1 · API 集成测试（FastAPI TestClient）。

覆盖：labels/build、labels 列表/成熟度、feature-snapshots 构建/查询、pit/validation、
非法输入 400、数据不可用 422、旧接口不受影响（通过独立 app 只挂载 phase1 router 验证）。
数据源 monkeypatch 为合成夹具，隔离测试库，不触网。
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

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _cal_days(start="2024-01-01", end="2027-12-31"):
    out, d = [], pd.Timestamp(start)
    while d <= pd.Timestamp(end):
        if d.weekday() < 5:
            out.append(d.strftime("%Y-%m-%d"))
        d += pd.Timedelta(days=1)
    return out


def _price_days(n=320, end="2026-12-10"):
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp(end), periods=n)]


def _synth():
    days = _price_days()
    close = np.linspace(10, 20, len(days))
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": "2026-12-10"}
    return df


class _DQ:
    ok = True
    source = "test"
    adjust = "qfq"
    data_asof = "2026-12-10"
    reason = None

    def to_dict(self):
        return {"ok": True, "source": "test", "adjust": "qfq", "data_asof": "2026-12-10"}


class _BadDQ(_DQ):
    ok = False
    reason = "no data"


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    from app.prediction import (config as pcfg, phase1_store, phase1_api,
                                data_adapter, trading_calendar as tcal)
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    tcal.set_calendar_for_test(_cal_days(), fetched_at="2020-01-01T00:00:00")
    df = _synth()
    monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
    app = FastAPI()
    app.include_router(phase1_api.router, prefix="/api/prediction")
    c = TestClient(app)
    yield {"client": c, "days": _price_days()}
    phase1_store._inited[0] = False
    tcal._reset_for_test()


def test_invalid_symbol_400(ctx):
    c = ctx["client"]
    r = c.post("/api/prediction/labels/build", json={"symbol": "abc"})
    assert r.status_code == 400


def test_data_unavailable_422(ctx, monkeypatch):
    from app.prediction import data_adapter
    monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (None, _BadDQ()))
    c = ctx["client"]
    r = c.post("/api/prediction/labels/build", json={"symbol": "600519"})
    assert r.status_code == 422


def test_build_labels_list_maturity(ctx):
    c = ctx["client"]
    r = c.post("/api/prediction/labels/build",
               json={"symbol": "600519", "horizon_ids": ["T+1", "T+5"], "n_anchors": 5, "today": "2026-12-31"})
    j = r.json()
    assert r.status_code == 200 and j["ok"] and j["count"] > 0
    g = c.get("/api/prediction/labels?symbol=600519").json()
    assert g["ok"] and g["total"] > 0
    m = c.get("/api/prediction/labels/maturity?symbol=600519").json()
    assert m["ok"] and "by_horizon" in m


def test_feature_snapshot_endpoint(ctx):
    c = ctx["client"]
    anchor = ctx["days"][-9]
    r = c.post("/api/prediction/feature-snapshots", json={"symbol": "600519", "anchor_date": anchor})
    j = r.json()
    assert r.status_code == 200 and j["ok"]
    sid = j["snapshot_id"]
    assert c.get("/api/prediction/feature-snapshots/%s" % sid).json()["ok"] is True
    assert c.get("/api/prediction/feature-snapshots?symbol=600519").json()["total"] >= 1
    # 分页结构
    lst = c.get("/api/prediction/feature-snapshots?symbol=600519&page=1&page_size=10").json()
    assert lst["page"] == 1 and lst["page_size"] == 10


def test_pit_validation_endpoint_happy(ctx):
    c = ctx["client"]
    anchor = ctx["days"][-9]
    c.post("/api/prediction/feature-snapshots", json={"symbol": "600519", "anchor_date": anchor})
    b = c.post("/api/prediction/labels/build",
               json={"symbol": "600519", "anchor_dates": [anchor],
                     "horizon_ids": ["T+1", "T+5"], "today": "2026-12-31"}).json()
    assert b["ok"] and b["by_status"].get("mature", 0) >= 1
    r = c.get("/api/prediction/pit/validation?symbol=600519&anchor_date=%s&prediction_cutoff=%s&mode=strict_point_in_time"
              % (anchor, "2026-12-31")).json()
    assert r["ok"] is True
    assert r["eligible"] is True, r


def test_data_quality_snapshots(ctx):
    c = ctx["client"]
    anchor = ctx["days"][-9]
    c.post("/api/prediction/feature-snapshots", json={"symbol": "600519", "anchor_date": anchor})
    r = c.get("/api/prediction/data-quality/snapshots?symbol=600519").json()
    assert r["ok"] and isinstance(r["data_snapshots"], list)
