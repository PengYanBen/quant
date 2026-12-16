"""增量12.1 P0-02 回归测试：Strict PIT 时间边界与时区一致性（任务书 §6 PIT 8 项）。

纯函数级测试，不依赖真实行情；无 mock 冒充，均为确定性时间输入。
"""
import os
import sys
import time

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.collector import snapshot_service as ss


def test_9_same_day_no_cutoff_forward_observed():
    # 同日观察但无 prediction_cutoff → forward_observed（绝不 strict pass）
    assert ss.classify_pit("2026-12-15", "2026-12-15T16:00:00") == "forward_observed"


def test_10_same_day_observed_after_cutoff_non_pit():
    # 同日观察，first_observed_at 晚于 prediction_cutoff → 该时点不可用
    assert ss.classify_pit("2026-12-15", "2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:00:00") == "historical_non_pit"


def test_11_same_day_observed_before_cutoff_strict_pass():
    # 同日观察，first_observed_at 早于 prediction_cutoff → strict_pit_pass
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00",
                           prediction_cutoff="2026-12-15T15:00:00") == "strict_pit_pass"


def test_12_vendor_missing_ok_late_vendor_blocks():
    # vendor_published_at 缺失 → 保持 NULL，不阻塞 strict pass
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00",
                           vendor_published_at=None,
                           prediction_cutoff="2026-12-15T15:00:00") == "strict_pit_pass"
    # vendor_published_at 晚于预测时点 → 该时点尚不可用
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00",
                           vendor_published_at="2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:00:00") == "historical_non_pit"


def test_13_fetched_after_cutoff_not_strict():
    # 真实采集完成时间晚于 prediction_cutoff → 该时点不可用（不得用未来采集数据冒充 PIT）
    assert ss.classify_pit("2026-12-15", "2026-12-15T14:00:00",
                           fetched_at="2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-15T15:00:00") == "historical_non_pit"


def test_14_historical_backfill_non_pit():
    # 数据日期早于首次观察日期 → 历史回填（即使给了预测时点也非 PIT）
    assert ss.classify_pit("2026-01-01", "2026-12-15T16:00:00",
                           prediction_cutoff="2026-12-16T15:00:00") == "historical_non_pit"
    # 无预测时点的历史回填同样 non_pit
    assert ss.classify_pit("2026-06-01", "2026-12-15T16:00:00") == "historical_non_pit"


def test_15_naive_aware_mixed_no_crash():
    # naive 视为 Asia/Shanghai：first_observed 09:00 <= cutoff 15:00 → strict pass，且不崩溃
    r = ss.classify_pit("2026-12-15T10:00:00", "2026-12-15T09:00:00+08:00",
                        prediction_cutoff="2026-12-15T15:00:00")
    assert r == "strict_pit_pass"
    # 反方向的 naive/aware 组合也不崩溃
    r2 = ss.classify_pit("2026-12-15", "2026-12-15T16:00:00+08:00",
                         prediction_cutoff="2026-12-15T15:00:00")
    assert r2 == "historical_non_pit"


def test_16_timezone_independent():
    # 不同系统时区下，同一输入的判定结果必须完全一致（naive 一律按 Asia/Shanghai 解释）
    calls = [
        (dict(data_as_of="2026-12-15", first_observed_at="2026-12-15T16:00:00",
              prediction_cutoff="2026-12-15T15:00:00"), "historical_non_pit"),
        (dict(data_as_of="2026-12-15", first_observed_at="2026-12-15T14:00:00",
              prediction_cutoff="2026-12-15T15:00:00"), "strict_pit_pass"),
        (dict(data_as_of="2026-12-15", first_observed_at="2026-12-15T16:00:00"), "forward_observed"),
    ]
    old = os.environ.get("TZ")
    results = {}
    try:
        for tz in ("UTC", "America/New_York", "Asia/Shanghai"):
            os.environ["TZ"] = tz
            time.tzset()
            results[tz] = [ss.classify_pit(**kw) for kw, _ in calls]
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()
    assert results["UTC"] == results["America/New_York"] == results["Asia/Shanghai"]
    assert results["UTC"] == [exp for _, exp in calls]
