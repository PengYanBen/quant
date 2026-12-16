"""round3 审查修复回归：P0-04 时间退出门禁 / P0-02 Vintage cutoff 严格化 / 生产训练 BLOCKED。

均为纯函数/契约测试，不依赖 ML 后端（core-pytest 可运行）。
"""
import os
import sys
import types

import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.decision import formulas as F
from app.prediction import multi_horizon as mh
from app.prediction import service

FEAS = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
            dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


# ---------------- P0-04：无 horizon/time_exit 不得 ready ----------------
def test_p0_04_exit_requires_horizon():
    r = F.solve_buy_range(**FEAS)
    ep = r["exit_plan"]
    assert ep["status"] != "ready"
    assert any("horizon_or_time_exit" in x for x in ep["reasons"])


def test_p0_04_exit_ready_with_horizon():
    r = F.solve_buy_range(horizon_days=3, **FEAS)
    assert r["exit_plan"]["status"] == "ready"
    assert r["exit_plan"]["horizon_days"] == 3


def test_p0_04_time_exit_derived_from_calendar():
    from app.prediction import trading_calendar as tcal
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-14", "2026-12-31")]
    tcal.set_calendar_for_test(days)
    ep = F.build_exit_plan(100.0, {"p50": 110, "p75": 120, "p90": 130}, 1000,
                           F.TradingCostConfig(), 95.0, horizon_days=3, trade_date="2026-12-14")
    assert ep["status"] == "ready"
    assert ep["time_exit_date"] == tcal.next_trading_day("2026-12-14", 3)
    tcal._reset_for_test()


# ---------------- P0-02：Vintage cutoff 严格比较 ----------------
def _dq(**kw):
    base = dict(data_snapshot_id="D1", content_hash="a" * 64, fetched_at="2020-06-01T10:00:00",
                adjust_factor_version="af1", calendar_version_id="cal1",
                data_vintage_id="v1", vendor_published_at="2020-05-30T00:00:00")
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_p0_02_vintage_cutoff_ok():
    ok, reasons = mh._strict_vintage_evidence(_dq(), cutoff="2020-06-01")
    assert ok is True, reasons


def test_p0_02_vintage_fetched_after_cutoff_blocked():
    ok, reasons = mh._strict_vintage_evidence(_dq(fetched_at="2020-06-02T10:00:00"), cutoff="2020-06-01")
    assert ok is False
    assert any("fetched_after_pit_cutoff" in r for r in reasons)


def test_p0_02_vintage_vendor_published_after_fetched_blocked():
    ok, reasons = mh._strict_vintage_evidence(
        _dq(vendor_published_at="2020-06-01T20:00:00", fetched_at="2020-06-01T10:00:00"), cutoff="2020-06-02")
    assert ok is False
    assert any("vendor_published_after_fetched" in r for r in reasons)


# ---------------- 生产训练在无真实多目标快照标签时 BLOCKED（不伪装成功）----------------
def test_train_models_blocked_without_multitarget_snapshot_labels(monkeypatch):
    # 不 mock；无 cutoff → fail-closed
    out = service.train_models(["600519"])
    assert out["trained"]["600519"]["ok"] is False
    # 给了 cutoff 但无真实三目标快照标签 → BLOCKED（ok False + status blocked/reason），绝不 raw df 训练
    out2 = service.train_models(["600519"], training_cutoff="2026-12-01", horizon_id="T+1")
    assert out2["trained"]["600519"]["ok"] is False
