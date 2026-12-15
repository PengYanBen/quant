"""Phase 1 · 严格 PIT 校验测试（Task D：D1/D2/D3/D6/D7/D8）+ 审查报告 P0-1/P1-1/P1-6。

验证：未来特征拦截、未成熟标签不可训练、六周期独立成熟、数据版本证据不足、
特征版本一致性、Current Model Replay 不得当作 Strict PIT、以及综合 strict_pit_eligible。

新增（审查报告）：
- P0-1：训练 cutoff 必须同时约束特征与标签可用时间（防未来标签泄漏）——含报告要求 5 类用例。
- P1-1：交易日历权威性/覆盖进入 Strict PIT。
- P1-6：available_at 带时区时刻，盘中 cutoff 不得放行收盘后特征。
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
    out, d = [], pd.Timestamp(start)
    while d <= pd.Timestamp(end):
        if d.weekday() < 5:
            out.append(d.strftime("%Y-%m-%d"))
        d += pd.Timedelta(days=1)
    return out


def _df():
    days = _weekday_days()
    close = np.linspace(10, 20, len(days))
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": days[-1]}
    return df


@pytest.fixture
def cal():
    from app.prediction import trading_calendar as tcal
    tcal.set_calendar_for_test(_weekday_days())
    yield
    tcal._reset_for_test()


def test_D2_non_mature_rejected(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-13"], today="2024-03-13")  # 全 pending
    r = pv.validate_labels_trainable(labels)
    assert r["ok"] is False
    assert r["mature_count"] == 0
    assert len(pv.select_training_labels(labels)) == 0


def test_D3_independent_maturity(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-13"], today="2024-03-15")
    m = pv.maturity_by_horizon(labels)
    assert m["T+1"]["mature"] == 1 and m["T+10"]["pending"] >= 1 and m["T+20"]["pending"] == 1


def test_D6_data_version_evidence_insufficient():
    from app.prediction import pit_validation as pv
    assert pv.validate_data_version_evidence("unknown|unknown|unknown")["ok"] is False
    assert pv.validate_data_version_evidence("")["ok"] is False
    assert pv.validate_data_version_evidence("2026-12-10|eastmoney|qfq")["ok"] is True


def test_D7_feature_version_mismatch():
    from app.prediction import pit_validation as pv
    snap = {"feature_version": "v2"}
    assert pv.validate_feature_version_consistency(snap, "v3")["ok"] is False
    assert pv.validate_feature_version_consistency(snap, "v2")["ok"] is True


def test_D8_replay_not_strict(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-13"], today="2026-12-31")
    r = pv.strict_pit_eligible(mode="current_model_replay", labels=labels,
                               price_data_version=labels[0]["price_data_version"])
    assert r["eligible"] is False
    assert any("mode_not_strict" in x for x in r["reasons"])


def test_strict_eligible_happy_path_all_mature(cal):
    """Strict 模式 + 全 mature + 数据版本有证据 + 特征版本一致 + cutoff 晚于所有目标日 → 合格。

    审查报告 P0-1：cutoff 必须晚于标签可用时间，否则视为未来标签泄漏。旧测试用 cutoff=anchor
    是错误的（正是报告指出的缺陷），此处修正为 cutoff=2026-12-31。
    """
    from app.prediction import label_engine as le, feature_snapshot as fsnap, pit_validation as pv
    df = _df()
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    anchor = "2024-03-13"
    snap = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    r = pv.strict_pit_eligible(
        mode="strict_point_in_time", snapshot=snap, labels=labels, prediction_cutoff="2026-12-31",
        expected_feature_version=snap["feature_version"],
        price_data_version=labels[0]["price_data_version"])
    assert r["eligible"] is True, r["reasons"]


def test_strict_eligible_blocked_by_future_feature(cal):
    """未来特征（available_at 晚于 cutoff）→ 综合判定不合格（D1 联动）。"""
    from app.prediction import label_engine as le, feature_snapshot as fsnap, pit_validation as pv
    df = _df()
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    snap = fsnap.build_snapshot("600519", df, anchor_date="2024-03-13")
    snap = dict(snap); snap["available_at"] = "2027-01-01"  # 未来
    r = pv.strict_pit_eligible(mode="strict_point_in_time", snapshot=snap, labels=labels,
                               prediction_cutoff="2024-03-13",
                               price_data_version=labels[0]["price_data_version"])
    assert r["eligible"] is False


# ================= P0-1：训练 cutoff 约束标签可用时间（防未来标签泄漏）=================

def test_P0_1_case1_future_label_leak_rejected(cal):
    """用例1：anchor 2024-03-01，六周期目标日均在 03-01 之后；cutoff=03-01 → 全部拒绝。"""
    from app.prediction import label_engine as le, phase1_training as pt
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")  # 现在都 mature
    res = pt.build_training_samples(labels, prediction_cutoff="2024-03-01")
    assert res["sample_count"] == 0 and res["ok"] is False
    assert all(any("label_future_leak" in x for x in e["reasons"]) for e in res["excluded"])


def test_P0_1_case2_label_available_at_cutoff_allowed(cal):
    """用例2：同一 T+5（目标 03-08）在 cutoff=03-11（>=目标日）时才可用。"""
    from app.prediction import label_engine as le, phase1_training as pt
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    res = pt.build_training_samples(labels, prediction_cutoff="2024-03-11", horizon="T+5")
    assert res["sample_count"] == 1 and res["ok"] is True, res


def test_P0_1_case3_independent_horizon_availability(cal):
    """用例3：T+1 已成熟可用，T+20 未成熟不可用（逐周期独立）。"""
    from app.prediction import label_engine as le, phase1_training as pt
    labels = le.compute_labels("600519", _df(), ["2024-03-13"], today="2024-03-15")
    r1 = pt.build_training_samples(labels, prediction_cutoff="2026-12-31", horizon="T+1")
    r20 = pt.build_training_samples(labels, prediction_cutoff="2026-12-31", horizon="T+20")
    assert r1["sample_count"] == 1 and r1["ok"] is True
    assert r20["sample_count"] == 0
    assert any("label_not_mature" in x for e in r20["excluded"] for x in e["reasons"])


def test_P0_1_case4_past_today_does_not_make_leak_trainable(cal):
    """用例4：今天已过去很久（标签现在 mature）不得使 cutoff 之前尚未成熟的标签变得可训练。"""
    from app.prediction import label_engine as le, phase1_training as pt
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    # T+20 目标约 2024-03-29，cutoff=2024-03-05 → 目标远晚于 cutoff，仍应泄漏拒绝
    res = pt.build_training_samples(labels, prediction_cutoff="2024-03-05", horizon="T+20")
    assert res["sample_count"] == 0
    assert any("label_future_leak" in x for e in res["excluded"] for x in e["reasons"])


def test_P0_1_case5_training_set_must_fail_not_just_filter(cal):
    """用例5：混入未来标签的训练集必须明确失败（ok=False），不是只返回过滤后的列表。"""
    from app.prediction import label_engine as le, phase1_training as pt
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    # cutoff=03-05：T+1(03-04)/T+2(03-05) 可用；T+3/T+5/T+10/T+20 泄漏
    res = pt.build_training_samples(labels, prediction_cutoff="2024-03-05")
    assert res["sample_count"] == 2
    assert res["excluded_count"] == 4
    assert res["ok"] is False                      # 明确失败
    assert res["prediction_cutoff"] == "2024-03-05"


# ================= P1-1：交易日历权威性进入 Strict PIT =================

def test_P1_1_calendar_not_authoritative_rejected(cal):
    from app.prediction import label_engine as le, phase1_training as pt, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    # 函数级：非权威日历 → 不合格
    r = pv.validate_calendar_authority(labels, calendar_info={"source": "fallback_weekday", "authoritative": False})
    assert r["ok"] is False and any("calendar_not_authoritative" in x for x in r["reasons"])
    # 训练构造：非权威日历 → ok False
    res = pt.build_training_samples(labels, prediction_cutoff="2026-12-31",
                                    calendar_info={"source": "fallback_weekday", "authoritative": False})
    assert res["ok"] is False


def test_P1_1_fallback_calendar_version_rejected(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    labels_fb = [dict(l, trading_calendar_version="fallback_weekday") for l in labels]
    r = pv.validate_calendar_authority(labels_fb, calendar_versions={})
    assert r["ok"] is False and any("calendar_version_untrusted" in x for x in r["reasons"])
    # 版本表缺失该版本 → 拒绝
    labels_missing = [dict(l, trading_calendar_version="vX") for l in labels]
    r2 = pv.validate_calendar_authority(labels_missing, calendar_versions={})
    assert r2["ok"] is False and any("calendar_version_missing" in x for x in r2["reasons"])


def test_P1_1_authoritative_covering_calendar_passes(cal):
    from app.prediction import label_engine as le, pit_validation as pv
    labels = le.compute_labels("600519", _df(), ["2024-03-01"], today="2026-12-31")
    cal_versions = {"test": {"authoritative": 1, "coverage_start": "2024-01-01",
                             "coverage_end": "2026-12-31"}}
    r = pv.validate_calendar_authority(labels, calendar_info={"source": "test", "authoritative": True},
                                       calendar_versions=cal_versions)
    assert r["ok"] is True, r["reasons"]


# ================= P1-6：available_at 带时区时刻 =================

def test_P1_6_intraday_cutoff_rejects_eod_feature(cal):
    from app.prediction import feature_snapshot as fsnap, pit_validation as pv
    df = _df()
    snap = fsnap.build_snapshot("600519", df, anchor_date="2024-03-13")
    assert snap["available_at"] == "2024-03-13T15:00:00+08:00"   # 收盘后可用时刻
    # 盘中（09:30，早于 15:00 收盘）→ 收盘后特征不可用 → 拒绝
    assert pv.validate_feature_snapshot_pit(snap, "2024-03-13T09:30:00")["ok"] is False
    # 当日 EOD（date-only 视为收盘后）→ 放行
    assert pv.validate_feature_snapshot_pit(snap, "2024-03-13")["ok"] is True
