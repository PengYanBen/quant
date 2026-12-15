"""Phase 1 · 六周期标签引擎测试（Task A / C + D3/D5/D9/D10）。

覆盖：六周期目标日、周末/节假日、停牌、连续停牌、缺失行情、复牌、上市不足、退市、
复权(adjusted)一致性、版本字段、成熟度、幂等。使用确定性交易日历 + 合成数据夹具，
不触网、不写入生产库。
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


def _weekday_days(start="2024-01-01", end="2026-12-31", exclude=()):
    out, d = [], pd.Timestamp(start)
    ex = set(exclude)
    while d <= pd.Timestamp(end):
        s = d.strftime("%Y-%m-%d")
        if d.weekday() < 5 and s not in ex:
            out.append(s)
        d += pd.Timedelta(days=1)
    return out


def _synth_df(days, drop=(), data_asof=None):
    rows, close = [], []
    for i, dt in enumerate(days):
        close.append(10.0 + i * 0.01)
    rows = []
    for i, dt in enumerate(days):
        if dt in set(drop):
            continue
        c = close[i]
        rows.append({"date": dt, "open": c * 0.995, "high": c * 1.01, "low": c * 0.99,
                     "close": c, "volume": 1e6, "amount": c * 1e6, "pct_chg": 0.0})
    df = pd.DataFrame(rows)
    df.attrs = {"source": "test", "adjust": "qfq",
                "data_asof": data_asof or (days[-1] if days else "na")}
    return df


@pytest.fixture
def cal():
    from app.prediction import trading_calendar as tcal
    tcal.set_calendar_for_test(_weekday_days())
    yield
    tcal._reset_for_test()


def _by_horizon(labels):
    return {l["horizon"]: l for l in labels}


def test_six_horizon_target_dates(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days)
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    h = _by_horizon(labels)
    # 2024-03-13 为周三；T+1=03-14、T+2=03-15、T+3=03-18(跳过周末)、T+5=03-20
    assert h["T+1"]["target_date"] == "2024-03-14"
    assert h["T+2"]["target_date"] == "2024-03-15"
    assert h["T+3"]["target_date"] == "2024-03-18"
    assert h["T+5"]["target_date"] == "2024-03-20"
    assert set(x["horizon"] for x in labels) == {"T+1", "T+2", "T+3", "T+5", "T+10", "T+20"}
    for l in labels:
        assert l["label_status"] == "mature"
        assert abs(l["raw_return"] - (l["target_price"] / l["anchor_price"] - 1)) < 1e-3  # 价格4位/收益6位四舍五入，放宽容差
        assert l["raw_return"] == l["adjusted_return"]  # qfq 口径一致
        assert l["trading_calendar_version"] and l["price_data_version"] and l["calculation_version"]


def test_holiday_skips_non_trading_day():
    # 将 2024-03-15 从交易日历剔除（模拟节假日/临时休市）
    from app.prediction import trading_calendar as tcal, label_engine as le
    tcal.set_calendar_for_test(_weekday_days(exclude=("2024-03-15",)))
    try:
        days = _weekday_days()
        df = _synth_df(days)
        labels = le.compute_labels("600519", df, ["2024-03-13"], horizon_ids=["T+2"], today="2026-12-31")
        assert labels[0]["target_date"] == "2024-03-18"  # 跳过 03-15
    finally:
        tcal._reset_for_test()


def test_suspension_target_bar_missing(cal):
    # anchor 2024-03-13，T+3 目标 03-18；把 03-18 从个股行情中删除（停牌但日历是交易日）
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days, drop={"2024-03-18", "2024-03-19"})  # 连续停牌两天
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    h = _by_horizon(labels)
    assert h["T+3"]["label_status"] == "unavailable"
    assert "suspension" in h["T+3"]["label_reason"]
    assert h["T+3"]["target_price"] is None and h["T+3"]["raw_return"] is None
    # T+1(03-14)/T+2(03-15) 仍成熟
    assert h["T+1"]["label_status"] == "mature" and h["T+2"]["label_status"] == "mature"


def test_resume_after_suspension(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days, drop={"2024-03-15"})
    # 以复牌后 03-18 为 anchor，仍可正常成熟
    labels = le.compute_labels("600519", df, ["2024-03-18"], horizon_ids=["T+1"], today="2026-12-31")
    assert labels[0]["label_status"] == "mature"


def test_missing_bar_beyond_data(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    # 构造只到 2024-03-13 的短行情；anchor=03-13，T+1 目标 03-14 超出数据
    short_days = [d for d in days if d <= "2024-03-13"]
    df = _synth_df(short_days, data_asof="2024-03-13")
    labels = le.compute_labels("600519", df, ["2024-03-13"], horizon_ids=["T+1"], today="2026-12-31")
    l = labels[0]
    assert l["label_status"] == "unavailable"
    assert "not_updated_or_delisted" in l["label_reason"]


def test_pending_when_target_not_reached(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days)
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2024-03-13")
    h = _by_horizon(labels)
    assert h["T+1"]["label_status"] == "pending"      # 目标 03-14 > today
    assert h["T+20"]["label_status"] == "pending"


def test_new_listing_anchor_bar_missing(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days)  # 从 2024-01-01 起
    # anchor 早于上市（无行情）→ invalid
    labels = le.compute_labels("600519", df, ["2023-12-29"], horizon_ids=["T+1"], today="2026-12-31")
    assert labels[0]["label_status"] == "invalid"
    assert labels[0]["label_reason"] in ("anchor_bar_missing", "anchor_not_trading_day")


def test_anchor_not_trading_day(cal):
    from app.prediction import label_engine as le
    days = _weekday_days()
    df = _synth_df(days)
    labels = le.compute_labels("600519", df, ["2024-03-16"], horizon_ids=["T+1"], today="2026-12-31")  # 周六
    assert labels[0]["label_status"] == "invalid"

def test_maturity_independent_by_horizon(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    days = _weekday_days()
    df = _synth_df(days)
    # today 设在 T+1 已到但 T+20 未到：anchor 03-13，T+1 目标 03-14，T+20 目标约 04-10
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2024-03-15")
    m = pv.maturity_by_horizon(labels)
    assert m["T+1"]["mature"] == 1
    assert m["T+20"]["pending"] == 1
    trainable = pv.select_training_labels(labels)
    assert all(x["label_status"] == "mature" for x in trainable)
    assert not any(x["horizon"] == "T+20" for x in trainable)


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    yield
    phase1_store._inited[0] = False


def test_label_idempotent_persist(cal, db):
    from app.prediction import label_engine as le, phase1_store
    days = _weekday_days()
    df = _synth_df(days)
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    phase1_store.save_labels(labels)
    t1 = phase1_store.list_labels(symbol="600519")["total"]
    phase1_store.save_labels(labels)  # 重复写入不应新增
    t2 = phase1_store.list_labels(symbol="600519")["total"]
    assert t1 == t2 == len(labels)
