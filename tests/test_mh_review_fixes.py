"""多周期审查整改回归测试（quant_code_review_2026-12-15_multihorizon）。

覆盖 P1-01/02/03/04/05/06/07 的修复行为（真实逻辑，非字符串断言）：
- P1-01 日历：优先用新 API 名；fallback 非权威。
- P1-02 前向标签按交易日历目标日 join（停牌/缺 K 线剔除），非“个股第 N 根”。
- P1-03 模型如实命名 historical_return_baseline + interpretation。
- P1-04 严格 PIT 资格：fallback/空结果/error 不得 True。
- P1-05 重复请求复用返回完整结果（非空）。
- P1-06 兑现可重试：临时缺数据不永久排除，恢复后可结算。
- P1-07 评估按模式隔离 + Brier。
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


def _weekday_days(start="2024-01-01", end="2026-12-31"):
    out = []
    d = pd.Timestamp(start)
    while d <= pd.Timestamp(end):
        if d.weekday() < 5:
            out.append(d.strftime("%Y-%m-%d"))
        d += pd.Timedelta(days=1)
    return out


class _DQ:
    ok = True
    adjust = "qfq"
    source = "eastmoney"
    reason = None
    data_asof = None

    def to_dict(self):
        return {"ok": True, "adjust": "qfq", "source": "eastmoney"}


def _synth(n=400, seed=0, end="2026-12-10"):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0002, 0.02, n)
    close = 20 * np.exp(np.cumsum(ret))
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    return pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1e6, "amount": close * 1e6,
                         "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100})


@pytest.fixture
def mh_db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, mh_repository, repository
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    mh_repository._inited[0] = False
    repository._inited[0] = False
    mh_repository.init_mh_tables()
    from app.prediction import trading_calendar as tcal
    tcal.set_calendar_for_test(_weekday_days())  # source=test => authoritative
    yield
    mh_repository._inited[0] = False
    repository._inited[0] = False
    tcal._reset_for_test()


# ---------------- P1-01 日历 ----------------
class TestP101Calendar:
    def test_uses_new_akshare_func_first(self):
        from app.prediction import trading_calendar as tcal
        assert tcal._CALENDAR_FUNCS[0] == "calendar_trade_date_hist_sina"

    def test_fallback_not_authoritative(self):
        from app.prediction import trading_calendar as tcal
        tcal.set_calendar_for_test(_weekday_days(), source="fallback_weekday")
        try:
            assert tcal.is_authoritative() is False
            assert tcal.calendar_info()["authoritative"] is False
        finally:
            tcal.set_calendar_for_test(_weekday_days())


# ---------------- P1-02 标签按交易日历 join ----------------
class TestP102DateJoin:
    def test_target_uses_calendar_not_row_offset(self):
        from app.prediction import trading_calendar as tcal, multi_horizon as mh
        days = _weekday_days("2024-01-01", "2024-06-30")
        tcal.set_calendar_for_test(days)
        # 构造个股：交易日去掉 2024-03-15（模拟停牌/缺 K 线）
        dates = [d for d in days if d != "2024-03-15"]
        n = len(dates)
        close = np.linspace(10, 20, n)
        df = pd.DataFrame({"date": pd.to_datetime(dates), "open": close, "high": close * 1.01,
                           "low": close * 0.99, "close": close, "volume": 1e6, "amount": close * 1e6})
        close_by_date = {d: float(c) for d, c in zip(dates, close)}
        samp = mh._forward_samples(df, 3, len(df) - 1)
        # base 2024-03-13(Wed) T+3=2024-03-18(Mon, 跳过缺失的03-15)；不应是行偏移的03-19
        bd = "2024-03-13"
        assert bd in samp["base_dates"]
        idx = samp["base_dates"].index(bd)
        expected = close_by_date["2024-03-18"] / close_by_date["2024-03-13"] - 1
        assert abs(samp["rets"][idx] - expected) < 1e-9
        # base 2024-03-12 的 T+3 目标=2024-03-15（缺 K 线）-> 该样本不可用（不进入收益序列）
        assert "2024-03-12" not in samp["base_dates"]
        assert samp["n_unavailable"] >= 1


# ---------------- P1-03 命名 ----------------
class TestP103Naming:
    def test_model_named_historical_baseline(self, mh_db):
        from app.prediction import multi_horizon as mh, horizons
        df = _synth(400)
        r = mh.compute_horizon_prediction(df, "600519", "X", len(df) - 30,
                                          horizons.get_horizon("T+5"), mh.MODE_A, _DQ())
        assert r["model_name"] == "historical_return_baseline"
        assert "interpretation" in r and "prob_up" in r["interpretation"]
        assert "频率" in r["interpretation"]["prob_up"]


# ---------------- P1-04 严格 PIT 资格 ----------------
class TestP104PitEligibility:
    def test_empty_results_not_strict(self):
        from app.prediction import multi_horizon as mh
        assert mh._overall_strict([], mh.MODE_B) is False

    def test_error_results_not_strict(self):
        from app.prediction import multi_horizon as mh
        results = [{"horizons": {"T+1": {"model_status": "error", "is_strict_backtest": False}}}]
        assert mh._overall_strict(results, mh.MODE_B) is False

    def test_mode_a_not_strict(self):
        from app.prediction import multi_horizon as mh
        results = [{"horizons": {"T+1": {"model_status": "ok", "is_strict_backtest": True}}}]
        assert mh._overall_strict(results, mh.MODE_A) is False
        assert mh._overall_strict(results, mh.MODE_B) is True

    def test_fallback_calendar_rejected(self):
        from app.prediction import multi_horizon as mh, trading_calendar as tcal
        tcal.set_calendar_for_test(_weekday_days(), source="fallback_weekday")
        try:
            ok, reasons = mh.validate_pit_eligibility(mh.MODE_B, _DQ(), 300, 100, "2026-11-06")
            assert ok is False and "calendar_not_authoritative" in reasons
        finally:
            tcal.set_calendar_for_test(_weekday_days())


# ---------------- P1-05 幂等复用返回完整结果 ----------------
class TestP105Reuse:
    def test_reuse_returns_full_results(self, mh_db, monkeypatch):
        from app.prediction import data_adapter, multi_horizon as mh
        df = _synth(400)
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
        import app.services as services
        monkeypatch.setattr(services, "stock_name", lambda c: "X")
        base = df["date"].iloc[-30].strftime("%Y-%m-%d")
        r1 = mh.run_multi_horizon(["600519"], base_date=base, horizon_ids=["T+1", "T+5"], mode=mh.MODE_B)
        assert r1["reused"] is False and r1["results"] and r1["results"][0]["horizons"]
        r2 = mh.run_multi_horizon(["600519"], base_date=base, horizon_ids=["T+1", "T+5"], mode=mh.MODE_B)
        assert r2["reused"] is True
        assert r2["results"] and set(r2["results"][0]["horizons"].keys()) == {"T+1", "T+5"}


# ---------------- P1-06 可重试结算 ----------------
class TestP106RetryableSettlement:
    def test_retry_then_settle(self, mh_db, monkeypatch):
        from app.prediction import data_adapter, mh_repository, multi_horizon as mh

        class _BadDQ:
            ok = False
            adjust = "qfq"
            source = "eastmoney"
            reason = "temporary"
            data_asof = None

            def to_dict(self):
                return {"ok": False}

        mh_repository.save_prediction(dict(run_id="r", symbol="600519", name="X",
            base_date="2026-10-30", horizon="T+5", trading_days=5, target_date="2026-11-06",
            model_name="historical_return_baseline", model_version="v1", model_status="ok",
            prediction_mode=mh.MODE_B, expected_return=0.01, prob_up=0.6))
        # 第一次：数据不可用 -> 可重试，不进终态，仍在待结算
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (pd.DataFrame(), _BadDQ()))
        mh.settle_pending()
        outs = mh_repository.list_outcomes(horizon="T+5")
        assert outs and outs[0]["outcome_status"] == "retryable_no_data"
        pend = mh_repository.list_pending_predictions()
        assert any(p["prediction_id"] == outs[0]["prediction_id"] for p in pend)
        # 第二次：数据恢复 -> 结算
        df = _synth(400, end="2026-12-10")
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
        mh.settle_pending()
        outs2 = mh_repository.list_outcomes(horizon="T+5")
        assert outs2[0]["outcome_status"] == "settled"


# ---------------- P1-07 模式隔离 + Brier ----------------
class TestP107EvalModeIsolation:
    def test_mode_isolated_eval_and_brier(self, mh_db):
        from app.prediction import mh_repository, multi_horizon as mh
        mh_repository.save_outcome(dict(prediction_id="pa", symbol="600519", horizon="T+5",
            base_date="2026-10-01", target_date="2026-10-09", actual_return=0.05, pred_return=0.02,
            pred_error=0.03, direction_correct=True, outcome_status="settled",
            prediction_mode=mh.MODE_A, is_strict_backtest=False, prob_up=0.7))
        mh_repository.save_outcome(dict(prediction_id="pb", symbol="600519", horizon="T+5",
            base_date="2026-10-02", target_date="2026-10-10", actual_return=-0.03, pred_return=0.01,
            pred_error=0.04, direction_correct=False, outcome_status="settled",
            prediction_mode=mh.MODE_B, is_strict_backtest=True, prob_up=0.6))
        evB = mh.evaluate_multi_horizon(horizon="T+5", mode=mh.MODE_B)
        keys = list(evB["by_horizon_mode"].keys())
        assert keys and all(k.endswith("::" + mh.MODE_B) for k in keys)
        g = evB["by_horizon_mode"]["T+5::" + mh.MODE_B]
        assert g["n"] == 1 and g["brier_direction"] is not None
        evAll = mh.evaluate_multi_horizon(horizon="T+5")
        assert evAll["by_horizon_mode"]["T+5::" + mh.MODE_A]["n"] == 1


# ---------------- P2-05 多周期后台任务化 + 进度 ----------------
class TestP205BackgroundTask:
    def test_repository_progress_roundtrip(self, mh_db):
        from app.prediction import repository
        tid = repository.create_task("multi_horizon")
        repository.update_task_progress(tid, {"percent": 42, "completed": 2, "total": 5})
        t = repository.get_task(tid)
        assert t["status"] == "pending"
        assert t["progress"]["percent"] == 42
        assert t["progress"]["total"] == 5

    def test_run_multi_horizon_reports_progress(self, mh_db, monkeypatch):
        from app.prediction import data_adapter, multi_horizon as mh
        import app.services as services
        df = _synth(400)
        monkeypatch.setattr(data_adapter, "load_history", lambda code, **k: (df.copy(), _DQ()))
        monkeypatch.setattr(services, "stock_name", lambda c: "X")
        base = df["date"].iloc[-30].strftime("%Y-%m-%d")
        seen = []
        r = mh.run_multi_horizon(["600519"], base_date=base, horizon_ids=["T+1", "T+5"],
                                 mode=mh.MODE_A, progress_cb=lambda p: seen.append(p))
        assert r["results"]
        assert seen, "应至少回调一次进度"
        last = seen[-1]
        assert last["stage"] == "done" and last["percent"] == 100
        assert last["total"] == 2 and last["completed"] == 2
        pcts = [p["percent"] for p in seen]
        assert pcts == sorted(pcts), "进度百分比应单调不减"

    def test_start_multi_horizon_task_plumbing(self, mh_db, monkeypatch):
        import time
        from app.prediction import repository, multi_horizon as mh, service

        def _fake_run(codes, base_date=None, horizon_ids=None, mode=None, progress_cb=None):
            if progress_cb:
                progress_cb({"stage": "starting", "completed": 0, "total": 2, "percent": 0})
                progress_cb({"stage": "computing", "completed": 1, "total": 2, "percent": 50})
                progress_cb({"stage": "done", "completed": 2, "total": 2, "percent": 100})
            return {"run_id": "run-x", "reused": False, "mode": mode,
                    "horizons": horizon_ids or [], "results": [{"code": codes[0], "horizons": {}}]}

        monkeypatch.setattr(mh, "run_multi_horizon", _fake_run)
        tid = service.start_multi_horizon_task(["600519"], base_date=None,
                                               horizon_ids=["T+1", "T+5"], mode=mh.MODE_A)
        t = None
        for _ in range(300):
            t = repository.get_task(tid)
            if t and t["status"] in ("done", "error"):
                break
            time.sleep(0.02)
        assert t is not None and t["status"] == "done", t
        assert t["result"]["run_id"] == "run-x"
        assert t["progress"]["percent"] == 100
