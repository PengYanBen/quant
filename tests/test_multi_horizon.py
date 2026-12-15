"""多周期历史时点预测（Multi-Horizon PIT）回归测试。

真实行为测试（非字符串断言）：周期配置、交易日历、标签成熟度、模式 A/B、
防未来数据泄漏、持久化幂等、兑现、API 集成（TestClient）。全部用合成数据 + 注入交易日历，
不依赖外部网络。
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


def _weekday_calendar():
    from app.prediction import trading_calendar as tcal
    days = []
    d = pd.Timestamp("2024-01-01")
    while d <= pd.Timestamp("2026-12-31"):
        if d.weekday() < 5:
            days.append(d.strftime("%Y-%m-%d"))
        d += pd.Timedelta(days=1)
    tcal.set_calendar_for_test(days)


def _synth(n=400, seed=0, end="2026-12-10"):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0002, 0.02, n)
    close = 20 * np.exp(np.cumsum(ret))
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1e6, "amount": close * 1e6,
        "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100,
    })


class _DQ:
    ok = True
    adjust = "qfq"
    source = "eastmoney"
    reason = None

    def to_dict(self):
        return {"ok": True, "adjust": "qfq", "source": "eastmoney"}


@pytest.fixture
def mh_env(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, mh_repository, repository
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    mh_repository._inited[0] = False
    repository._inited[0] = False
    mh_repository.init_mh_tables()
    _weekday_calendar()
    yield
    mh_repository._inited[0] = False
    repository._inited[0] = False


# -------------------- 周期配置 --------------------
class TestHorizons:
    def test_six_horizons(self):
        from app.prediction import horizons
        ids = [h["horizon_id"] for h in horizons.list_horizons()]
        assert ids == ["T+1", "T+2", "T+3", "T+5", "T+10", "T+20"]

    def test_default_visible(self):
        from app.prediction import horizons
        vis = [h["horizon_id"] for h in horizons.list_horizons() if h["default_visible"]]
        assert vis == ["T+1", "T+3", "T+5"]

    def test_resolve_unknown_raises(self):
        from app.prediction import horizons
        with pytest.raises(ValueError):
            horizons.resolve_horizons(["T+99"])

    def test_trading_days_map(self):
        from app.prediction import horizons
        assert horizons.get_horizon("T+1")["trading_days"] == 1
        assert horizons.get_horizon("T+20")["trading_days"] == 20


# -------------------- 交易日历 --------------------
class TestCalendar:
    def test_weekend_not_trading(self):
        _weekday_calendar()
        from app.prediction import trading_calendar as tcal
        assert tcal.is_trading_day("2026-12-12") is False   # 周六
        assert tcal.is_trading_day("2026-12-11") is True    # 周五

    def test_friday_targets_skip_weekend(self):
        _weekday_calendar()
        from app.prediction import trading_calendar as tcal
        assert tcal.next_trading_day("2026-10-30", 1) == "2026-11-02"  # Fri->Mon
        assert tcal.next_trading_day("2026-10-30", 5) == "2026-11-06"

    def test_prev_trading_day(self):
        _weekday_calendar()
        from app.prediction import trading_calendar as tcal
        assert tcal.prev_trading_day("2026-11-02", 1) == "2026-10-30"


# -------------------- 标签成熟度 + 模式 --------------------
class TestEngine:
    def test_maturity_reduces_samples(self):
        from app.prediction import multi_horizon as mh
        df = _synth(300)
        s_all = mh._forward_samples(df, 5, len(df) - 1)
        s_b = mh._forward_samples(df, 5, 200)
        assert len(s_b["rets"]) < len(s_all["rets"])
        assert (max(s_b["base_idx"]) <= 200 - 5)

    def test_mode_b_fewer_and_strict(self):
        from app.prediction import multi_horizon as mh, horizons
        df = _synth(400); dq = _DQ(); bi = len(df) - 30
        hc = horizons.get_horizon("T+5")
        ra = mh.compute_horizon_prediction(df, "600519", "X", bi, hc, mh.MODE_A, dq)
        rb = mh.compute_horizon_prediction(df, "600519", "X", bi, hc, mh.MODE_B, dq)
        assert rb["sample_count"] < ra["sample_count"]
        # P0-02（增量5）：MODE_B 仅为"历史日期截断模拟"，无真实 Vintage 快照证据 → 不得宣称 strict
        assert rb["is_strict_backtest"] is False
        assert rb.get("strict_status") == "blocked"
        assert "historical_vintage_evidence_missing" in rb.get("strict_blocked_reasons", [])
        assert ra["is_strict_backtest"] is False
        assert rb["model_status"] == "ok"

    def test_no_future_leakage_appending_rows(self):
        """防未来泄漏：在基准日之后追加行情，不应改变模式 B 在该基准日的输出。"""
        from app.prediction import multi_horizon as mh, horizons
        df = _synth(400); dq = _DQ(); bi = len(df) - 30
        hc = horizons.get_horizon("T+5")
        r1 = mh.compute_horizon_prediction(df, "600519", "X", bi, hc, mh.MODE_B, dq)
        extra = _synth(40, seed=9)
        extra = extra.assign(date=pd.bdate_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1),
                                                 periods=40))
        df2 = pd.concat([df, extra], ignore_index=True)
        r2 = mh.compute_horizon_prediction(df2, "600519", "X", bi, hc, mh.MODE_B, dq)
        assert r1["expected_return"] == r2["expected_return"]
        assert r1["sample_count"] == r2["sample_count"]

    def test_insufficient_training_data(self):
        from app.prediction import multi_horizon as mh, horizons
        df = _synth(400); dq = _DQ()
        hc = horizons.get_horizon("T+20")
        r = mh.compute_horizon_prediction(df, "600519", "X", 30, hc, mh.MODE_B, dq)
        assert r["model_status"] == "insufficient_training_data"
        assert r["is_strict_backtest"] is False
        assert r["expected_return"] is None


# -------------------- 持久化幂等 / 快照不可覆盖 --------------------
class TestPersistence:
    def test_save_prediction_idempotent(self, mh_env):
        from app.prediction import mh_repository
        base = dict(run_id="r1", symbol="600519", name="X", base_date="2026-10-30",
                    horizon="T+5", trading_days=5, target_date="2026-11-06",
                    model_name="m", model_version="v1", model_status="ok",
                    prediction_mode="strict_point_in_time", expected_return=0.01)
        mh_repository.save_prediction(dict(base))
        mh_repository.save_prediction(dict(base, run_id="r2", expected_return=0.99))
        rows = mh_repository.list_mh_predictions(horizon="T+5")
        assert rows["total"] == 1
        assert rows["items"][0]["expected_return"] == 0.01  # 旧快照不被覆盖

    def test_outcome_idempotent(self, mh_env):
        from app.prediction import mh_repository
        o = dict(prediction_id="p1", symbol="600519", horizon="T+5", base_date="2026-10-30",
                 target_date="2026-11-06", actual_return=0.02, outcome_status="settled")
        mh_repository.save_outcome(dict(o))
        mh_repository.save_outcome(dict(o, actual_return=0.05))
        rows = mh_repository.list_outcomes()
        assert len(rows) == 1 and rows[0]["actual_return"] == 0.02


# -------------------- 兑现 --------------------
class TestSettlement:
    def test_settle_due_and_skip_not_due(self, mh_env, monkeypatch):
        from app.prediction import mh_repository, multi_horizon as mh, data_adapter
        df = _synth(400, end="2026-12-10")
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
        # due: base 2026-10-30, T+5 目标 2026-11-06（已过）
        mh_repository.save_prediction(dict(run_id="r", symbol="600519", name="X",
            base_date="2026-10-30", horizon="T+5", trading_days=5, target_date="2026-11-06",
            model_name="m", model_version="v1", model_status="ok",
            prediction_mode="strict_point_in_time", expected_return=0.01))
        # not due: 目标在未来
        mh_repository.save_prediction(dict(run_id="r", symbol="600519", name="X",
            base_date="2026-12-08", horizon="T+20", trading_days=20, target_date="2027-03-01",
            model_name="m", model_version="v1", model_status="ok",
            prediction_mode="strict_point_in_time", expected_return=0.01))
        summary = mh.settle_pending()
        assert summary["settled"] >= 1
        outs = mh_repository.list_outcomes(horizon="T+5")
        assert len(outs) == 1 and outs[0]["outcome_status"] == "settled"


# -------------------- API 集成（真实 TestClient）--------------------
class TestMHAPI:
    @pytest.fixture
    def client(self, mh_env, monkeypatch):
        from app.prediction import data_adapter
        df = _synth(400)
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
        import app.services as services
        monkeypatch.setattr(services, "stock_name", lambda code: "测试股")
        from fastapi.testclient import TestClient
        import app.main as m
        return TestClient(m.app), df

    def test_horizons_endpoint(self, client):
        c, _ = client
        r = c.get("/api/prediction/horizons")
        assert r.status_code == 200 and len(r.json()["horizons"]) == 6

    def test_validation(self, client):
        c, _ = client
        assert c.post("/api/prediction/multi-horizon", json={"symbols": ["ABC"]}).status_code == 400
        assert c.post("/api/prediction/multi-horizon",
                      json={"symbols": ["600519"], "horizons": ["T+99"]}).status_code == 400

    def test_multi_horizon_and_history(self, client):
        c, df = client
        base = df["date"].iloc[-30].strftime("%Y-%m-%d")
        r = c.post("/api/prediction/multi-horizon",
                   json={"symbols": ["600519"], "base_date": base,
                         "horizons": ["T+1", "T+5"], "prediction_mode": "strict_point_in_time"})
        assert r.status_code == 200 and r.json()["ok"]
        res = r.json()["results"][0]
        assert set(res["horizons"].keys()) == {"T+1", "T+5"}
        h = c.get("/api/prediction/history?horizon=T%2B5")
        assert h.status_code == 200 and h.json()["total"] >= 1

    def test_outcomes_and_eval_endpoints(self, client):
        c, _ = client
        assert c.get("/api/prediction/outcomes").status_code == 200
        assert c.get("/api/prediction/evaluation/multi-horizon").status_code == 200
        assert c.get("/api/prediction/available-dates?code=600519").status_code == 200
