"""Increment 25.1 P1 — forward_daily 默认结束交易日动态推进 测试（纯函数，不触网）。"""
import importlib.util
import os
import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_fd():
    path = os.path.join(_ROOT, "scripts", "forward_daily.py")
    spec = importlib.util.spec_from_file_location("forward_daily_25_1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load_fd()


def _weekday_td(ds):
    return datetime.date.fromisoformat(ds).weekday() < 5


def test_after_close_trading_day_uses_today():
    d, basis = fd._pick_end_trading_day(datetime.datetime(2026, 12, 22, 16, 0), _weekday_td)
    assert d == "2026-12-22"
    assert "after_close" in basis


def test_before_close_uses_previous_trading_day():
    d, basis = fd._pick_end_trading_day(datetime.datetime(2026, 12, 22, 9, 30), _weekday_td)
    assert d == "2026-12-21"
    assert "previous" in basis


def test_weekend_uses_previous_trading_day():
    # 2026-12-26 是周六 → 回退到 2026-12-25（周五）
    d, basis = fd._pick_end_trading_day(datetime.datetime(2026, 12, 26, 16, 0), _weekday_td)
    assert d == "2026-12-25"
    assert "previous" in basis


def test_default_advances_across_consecutive_trading_days():
    d1, _ = fd._pick_end_trading_day(datetime.datetime(2026, 12, 22, 16, 0), _weekday_td)  # 周二收盘后
    d2, _ = fd._pick_end_trading_day(datetime.datetime(2026, 12, 23, 16, 0), _weekday_td)  # 周三收盘后
    assert d1 == "2026-12-22" and d2 == "2026-12-23" and d2 > d1


def test_before_close_advances_next_day():
    d1, _ = fd._pick_end_trading_day(datetime.datetime(2026, 12, 22, 9, 0), _weekday_td)  # 周二盘前
    d2, _ = fd._pick_end_trading_day(datetime.datetime(2026, 12, 23, 9, 0), _weekday_td)  # 周三盘前
    assert d1 == "2026-12-21" and d2 == "2026-12-22" and d2 > d1


def test_explicit_end_is_honored():
    end, basis = fd._resolve_end("2025-06-30")
    assert end == "2025-06-30" and basis == "explicit_arg"


def test_default_uses_latest_completed(monkeypatch):
    monkeypatch.setattr(fd, "_latest_completed_trading_day", lambda: ("2026-12-19", "stub_basis"))
    end, basis = fd._resolve_end(None)
    assert end == "2026-12-19" and basis == "stub_basis"
