"""Phase 1 · 严格 PIT 校验测试（Task D：D1/D2/D3/D6/D7/D8）。

验证：未来特征拦截、未成熟标签不可训练、六周期独立成熟、数据版本证据不足、
特征版本一致性、Current Model Replay 不得当作 Strict PIT、以及综合 strict_pit_eligible。
"""
import os
import sys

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
    import numpy as np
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
    """Strict 模式 + 全 mature + 数据版本有证据 + 特征版本一致 → 合格。"""
    from app.prediction import label_engine as le, feature_snapshot as fsnap, pit_validation as pv
    df = _df()
    labels = le.compute_labels("600519", df, ["2024-03-13"], today="2026-12-31")
    anchor = "2024-03-13"
    snap = fsnap.build_snapshot("600519", df, anchor_date=anchor)
    r = pv.strict_pit_eligible(
        mode="strict_point_in_time", snapshot=snap, labels=labels, prediction_cutoff=anchor,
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
