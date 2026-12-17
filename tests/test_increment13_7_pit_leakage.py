"""增量13.7 · P0-01 未来信息泄漏回归测试。

验证 Walk-Forward（walk_forward.run_backtest / backtest.compare.run_compare）在预测时点 t
只使用 as-of t 已知的证券状态与交易规则，不把 t+1 的未来状态/制度版本注入到 t 时点预测。

覆盖：
1. _predict_day 输出对「未来行(>t)行情」不敏感（不读取未来 OHLC）。
2. _predict_day 的交易规则以预测时点 t 为 as-of（t+1 变 ST 不影响 t 的 rule_id）。
3. run_backtest 整体仅用预测时点日期调用 get_status（绝不使用 t+1 日期）。
4. run_compare 同样仅用预测时点日期调用 get_status。
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd

from app.prediction.backtest import walk_forward, compare
from app.prediction import security_status


def _frame(n=120, seed=1):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, n)
    close = 20.0 * np.exp(np.cumsum(ret))
    dates = pd.bdate_range(start="2022-01-03", periods=n).strftime("%Y-%m-%d").tolist()
    return pd.DataFrame({
        "date": dates,
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(n, 1e6), "amount": close * 1e6,
    })


def _stub_predict(sub, code, mc_sims=2000, flat_th=None, rule=None):
    q = {"p10": 1.0, "p25": 1.0, "p50": 1.0, "p75": 1.0, "p90": 1.0}
    return {
        "error": None,
        "targets": {t: dict(q) for t in ("high", "low", "close")},
        "probabilities": {"up": 0.5, "down": 0.3, "flat": 0.2},
        "baselines": {
            "atr_baseline": {"high": 1.0, "low": 1.0, "close": 1.0},
            "naive": {"high": 1.0, "low": 1.0, "close": 1.0},
        },
        "_nrows": int(len(sub)),
        "_last_close": float(sub["close"].iloc[-1]),
        "_rule_id": getattr(rule, "rule_id", None),
    }


def _fake_quality_ok():
    return types.SimpleNamespace(ok=True, to_dict=lambda: {"ok": True})


def _install_status_recorder(monkeypatch):
    seen = []
    real = security_status.get_status

    def rec(code, trade_date=None, name=None):
        seen.append(str(trade_date)[:10] if trade_date else None)
        return real(code, trade_date=trade_date, name=name)

    monkeypatch.setattr(security_status, "get_status", rec)
    return seen


# ----------------------- 1. 未来行情不影响 past prediction -----------------------
def test_predict_day_ignores_future_ohlc(monkeypatch):
    df = _frame()
    t = 100
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    r1, a1 = walk_forward._predict_day(df, t, "600000", mc_sims=100)

    df2 = df.copy()
    df2.loc[t + 1:, ["open", "high", "low", "close"]] *= 5.0   # 篡改全部未来行
    r2, a2 = walk_forward._predict_day(df2, t, "600000", mc_sims=100)

    assert r1["_last_close"] == r2["_last_close"]
    assert r1["_nrows"] == r2["_nrows"] == t + 1
    assert a1["prediction_time"] == a2["prediction_time"] == str(df["date"].iloc[t])


# ----------------------- 2. 规则以预测时点 t 为 as-of -----------------------
def test_predict_day_rule_is_asof_prediction_time(monkeypatch):
    df = _frame()
    t = 100
    future_date = str(df["date"].iloc[t + 1])
    asof_date = str(df["date"].iloc[t])

    def fake_status(code, trade_date=None, name=None):
        d10 = str(trade_date)[:10] if trade_date else None
        is_st = (d10 == future_date)  # 仅未来日标记为 ST
        return {
            "board": "main", "is_st": is_st, "is_st_known": True,
            "is_ipo": False, "is_ipo_known": True,
            "is_delisting": False, "is_delisting_known": True,
            "reference_price": None, "trade_date": d10,
            "status_source": "fake", "note": "fake",
        }

    monkeypatch.setattr(security_status, "get_status", fake_status)
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)

    r, audit = walk_forward._predict_day(df, t, "600000", mc_sims=100)
    assert audit["rule_trade_date"] == asof_date, "规则必须以预测时点 t 为 as-of"
    assert audit["status_source_trade_date"] == asof_date
    assert audit["execution_time"] == future_date, "execution_time 应记录 t+1（仅报告用）"
    # 若误用 t+1（未来 ST）则会降为 ST 5% 规则；as-of t 应为正常主板 10%
    assert r["_rule_id"] == "board_main_10", "t+1 的未来 ST 状态不得污染 t 时点规则"


# ----------------------- 3. run_backtest 仅用预测时点日期 -----------------------
def test_run_backtest_calls_status_with_prediction_dates(monkeypatch):
    df = _frame(n=120, seed=2)
    monkeypatch.setattr(walk_forward.data_adapter, "load_history",
                        lambda code, days=None, **kw: (df, _fake_quality_ok()))
    monkeypatch.setattr(walk_forward.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    seen = _install_status_recorder(monkeypatch)

    days = 30
    walk_forward.run_backtest("600000", days=days, mc_sims=50)

    n = len(df)
    start = max(80, n - days - 1)
    expected = [str(df["date"].iloc[t]) for t in range(start, n - 1)]
    assert seen == expected, "run_backtest 只能用预测时点日期调用 get_status（不得用 t+1）"


# ----------------------- 4. run_compare 仅用预测时点日期 -----------------------
def test_run_compare_calls_status_with_prediction_dates(monkeypatch):
    df = _frame(n=120, seed=3)
    monkeypatch.setattr(compare.data_adapter, "load_history",
                        lambda code, days=None, **kw: (df, _fake_quality_ok()))
    monkeypatch.setattr(compare.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(compare.runner, "predict_equity_bundle",
                        lambda sub, code, **kw: ({}, float(sub["close"].iloc[-1])))
    # 让 ML 训练快速失败（走 except Exception 分支，不触发重型 fallback）
    from app.prediction.models.machine_learning import gbdt

    def _boom(*a, **k):
        raise RuntimeError("no-ml-in-test")

    monkeypatch.setattr(gbdt, "fit_models", _boom)
    seen = _install_status_recorder(monkeypatch)

    days = 30
    compare.run_compare("600000", days=days, mc_sims=50, refit_interval=1)

    n = len(df)
    start = max(80, n - days - 1)
    expected = [str(df["date"].iloc[t]) for t in range(start, n - 1)]
    assert seen == expected, "run_compare 只能用预测时点日期调用 get_status（不得用 t+1）"
