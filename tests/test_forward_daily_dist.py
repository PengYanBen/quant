"""P0-01/P0-04 回归：forward_daily 预测分布校验 + 日历不可用 fail-closed。"""
import os, sys, datetime as dt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))
import pandas as pd
import pytest
import forward_daily as fd


def _q(c):
    return {"p10": c - 1, "p25": c - 0.5, "p50": c, "p75": c + 0.5, "p90": c + 1,
            "interval_80": [c - 1, c + 1], "interval_50": [c - 0.5, c + 0.5]}


def _targets(high=11.0, close=10.5, low=10.0, drop=None, nonmono=False, inf=False):
    t = {"high": _q(high), "low": _q(low), "close": _q(close)}
    if drop:
        t["close"].pop(drop, None)
    if nonmono:
        t["close"]["p75"] = t["close"]["p10"] - 5
    if inf:
        t["close"]["p90"] = float("inf")
    return t


def test_validate_valid():
    assert fd._validate_dist_targets(_targets()) is not None


def test_validate_missing_p50():
    assert fd._validate_dist_targets(_targets(drop="p50")) is None


def test_validate_nonmonotonic():
    assert fd._validate_dist_targets(_targets(nonmono=True)) is None


def test_validate_nonfinite():
    assert fd._validate_dist_targets(_targets(inf=True)) is None


def test_validate_high_lt_close():
    assert fd._validate_dist_targets(_targets(high=10.0, close=10.5)) is None


def test_validate_no_targets():
    assert fd._validate_dist_targets(None) is None
    assert fd._validate_dist_targets({}) is None


def test_dist_uses_targets(monkeypatch):
    monkeypatch.setattr("app.prediction.models.statistical.baseline.predict_statistical",
                        lambda *a, **k: {"targets": _targets()})
    monkeypatch.setattr("app.prediction.models.runner.build_rule", lambda code, price: ({}, None))
    df = pd.DataFrame({"close": [10.0]})
    out = fd._dist(df, "000001")
    assert out is not None and set(out.keys()) == {"high", "low", "close"}


def test_dist_none_without_targets(monkeypatch):
    monkeypatch.setattr("app.prediction.models.statistical.baseline.predict_statistical",
                        lambda *a, **k: {"foo": 1})
    monkeypatch.setattr("app.prediction.models.runner.build_rule", lambda code, price: ({}, None))
    assert fd._dist(pd.DataFrame({"close": [10.0]}), "000001") is None


def test_pick_end_calendar_unavailable_raises():
    def bad(_d):
        raise RuntimeError("calendar down")
    with pytest.raises(fd._CalendarUnavailable):
        fd._pick_end_trading_day(dt.datetime(2026, 12, 27, 16, 0), bad)
