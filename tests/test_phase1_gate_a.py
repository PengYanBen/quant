"""Gate A（P0-01）· 训练样本逐条快照匹配 + 强制 PIT 测试。

覆盖报告 2.5 要求的 12 类场景：
1 多 anchor 分别匹配不同快照；2 最新快照不能用于历史 anchor；3 缺某 anchor 快照仅排除该样本；
4 不传 expected_feature_version 仍执行 PIT；5 source_data_version 不匹配拒绝；
6 feature_available_at 晚于 cutoff 拒绝；7 label_available_at 晚于 cutoff 拒绝；
8 同 anchor 多版本快照正确处理；9 六 horizon 分别构建；10 分页>200 不漏；
11 DB/输入顺序变化不改匹配；12 重复运行一致。
"""
import os
import sys
import hashlib

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import phase1_training as pt
from app.prediction import feature_snapshot as fsnap

DEFAULT_FV = fsnap.feature_schema_version()
CAL_INFO = {"source": "test", "authoritative": True}
CAL_VERSIONS = {"test": {"version": "test", "source": "test", "coverage_start": "2018-01-01",
                         "coverage_end": "2027-12-31", "authoritative": 1,
                         "fetched_at": "2020-01-01T00:00:00"}}


def _ident(seed):
    """生成一致的内容 hash(64) 与 price_data_version（content=完整64位，P0-03 Strict PIT）。"""
    full = hashlib.sha256(seed.encode()).hexdigest()
    pdv = "2026-12-01|test|qfq|content=" + full
    return full, pdv


def mk_label(symbol, anchor, horizon="T+1", status="mature", target=None, avail=None,
             pdv=None, cal="test", lv="label_v1", label_id=None):
    return {"symbol": symbol, "anchor_date": anchor, "horizon": horizon, "label_status": status,
            "target_date": target or anchor,
            "label_available_at": avail or (anchor + "T15:00:00+08:00"),
            "price_data_version": pdv, "trading_calendar_version": cal,
            "calculation_version": lv, "label_id": label_id or ("L_%s_%s_%s" % (symbol, anchor, horizon))}


def mk_snap(symbol, anchor, sdv, fv=None, avail=None, values=None, snapshot_id=None):
    fv = DEFAULT_FV if fv is None else fv
    vals = values if values is not None else {"close": 10.0}
    avail_ts = avail or (anchor + "T15:00:00+08:00")
    return {"snapshot_id": snapshot_id or ("S_%s_%s_%s" % (symbol, anchor, fv)),
            "symbol": symbol, "anchor_date": anchor, "feature_version": fv,
            "source_data_version": sdv, "available_at": avail_ts, "feature_values": vals,
            "feature_quality": {"per_feature_available_at": {k: avail_ts for k in vals}}}


def mk_data(symbol, full_hash, snapshot_id=None):
    return {"snapshot_id": snapshot_id or ("D_%s" % full_hash[:8]),
            "symbol": symbol, "content_hash": full_hash}


def _build(labels, snaps, datas, cutoff="2026-12-31", **kw):
    kw.setdefault("source_data_check", False)   # 纯匹配测试不校验原始行情 PIT（由专门 P0-01 测试覆盖）
    return pt.build_training_samples_matched(
        labels, snaps, datas, prediction_cutoff=cutoff, calendar_info=CAL_INFO,
        calendar_versions=CAL_VERSIONS, **kw)


def test_case1_multiple_anchors_distinct_snapshots():
    f1, p1 = _ident("a1"); f2, p2 = _ident("a2")
    labels = [mk_label("600519", "2024-03-13", pdv=p1), mk_label("600519", "2024-03-14", pdv=p2)]
    snaps = [mk_snap("600519", "2024-03-13", p1), mk_snap("600519", "2024-03-14", p2)]
    datas = [mk_data("600519", f1), mk_data("600519", f2)]
    res = _build(labels, snaps, datas)
    assert res["summary"]["eligible"] == 2
    by_anchor = {s["anchor_date"]: s["feature_snapshot_id"] for s in res["samples"]}
    assert by_anchor["2024-03-13"] == "S_600519_2024-03-13_%s" % DEFAULT_FV
    assert by_anchor["2024-03-14"] == "S_600519_2024-03-14_%s" % DEFAULT_FV
    assert len(set(by_anchor.values())) == 2  # 不同快照，未被复用


def test_case2_latest_snapshot_not_reused_for_historical_anchor():
    f, p = _ident("x")
    label = mk_label("600519", "2024-03-01", pdv=p)         # 历史 anchor
    snap = mk_snap("600519", "2024-03-20", p)               # 仅有一条「最新」快照（另一 anchor）
    res = _build([label], [snap], [mk_data("600519", f)])
    assert res["summary"]["eligible"] == 0
    assert any("feature_snapshot_anchor_missing" in e["validation_errors"] for e in res["excluded_samples"])


def test_case3_missing_one_anchor_only_excludes_that_sample():
    f, p = _ident("m")
    labels = [mk_label("600519", "2024-03-11", pdv=p), mk_label("600519", "2024-03-12", pdv=p)]
    snaps = [mk_snap("600519", "2024-03-11", p)]            # 只有第一个 anchor 的快照
    res = _build(labels, snaps, [mk_data("600519", f)])
    assert res["summary"]["eligible"] == 1
    assert res["summary"]["excluded"] == 1
    assert res["excluded_samples"][0]["anchor_date"] == "2024-03-12"
    assert any("feature_snapshot_anchor_missing" in e for e in res["excluded_samples"][0]["validation_errors"])


def test_case4_no_expected_version_still_runs_pit():
    f, p = _ident("p4")
    label = mk_label("600519", "2024-03-13", pdv=p)
    snap = mk_snap("600519", "2024-03-13", p, avail="2027-06-30T15:00:00+08:00")  # 未来特征
    res = _build([label], [snap], [mk_data("600519", f)], expected_feature_version=None,
                 cutoff="2026-12-31")
    assert res["summary"]["eligible"] == 0
    assert any("available_at" in e for e in res["excluded_samples"][0]["validation_errors"])


def test_case5_source_data_version_mismatch_rejected():
    f1, p1 = _ident("s1"); _f2, p2 = _ident("s2")
    label = mk_label("600519", "2024-03-13", pdv=p1)
    snap = mk_snap("600519", "2024-03-13", p2)              # 快照数据版本与标签不一致
    res = _build([label], [snap], [mk_data("600519", f1)])
    assert res["summary"]["eligible"] == 0
    assert any("feature_snapshot_data_version_mismatch" in e for e in res["excluded_samples"][0]["validation_errors"])


def test_case6_feature_available_after_cutoff_rejected():
    f, p = _ident("p6")
    label = mk_label("600519", "2024-03-13", pdv=p)
    snap = mk_snap("600519", "2024-03-13", p, avail="2024-03-13T15:00:00+08:00")
    # 盘中 cutoff（09:30，早于收盘 15:00）→ 收盘后特征不可用
    res = _build([label], [snap], [mk_data("600519", f)], cutoff="2024-03-13T09:30:00")
    assert res["summary"]["eligible"] == 0
    assert any("available_at" in e for e in res["excluded_samples"][0]["validation_errors"])


def test_case7_label_available_after_cutoff_rejected():
    f, p = _ident("p7")
    label = mk_label("600519", "2024-03-13", pdv=p, avail="2026-12-31T15:00:00+08:00")
    snap = mk_snap("600519", "2024-03-13", p, avail="2024-03-13T15:00:00+08:00")
    res = _build([label], [snap], [mk_data("600519", f)], cutoff="2026-06-30")
    assert res["summary"]["eligible"] == 0
    assert any("label_future_leak" in e for e in res["excluded_samples"][0]["validation_errors"])


def test_case8_same_anchor_multiple_versions():
    f, p = _ident("p8")
    label = mk_label("600519", "2024-03-13", pdv=p)
    snaps = [mk_snap("600519", "2024-03-13", p, fv=DEFAULT_FV),
             mk_snap("600519", "2024-03-13", p, fv="v_other")]
    datas = [mk_data("600519", f)]
    # 显式指定 v_other
    r1 = _build([label], snaps, datas, expected_feature_version="v_other")
    assert r1["summary"]["eligible"] == 1 and r1["samples"][0]["feature_version"] == "v_other"
    # 未指定 → 默认取当前注册版本 DEFAULT_FV
    r2 = _build([label], snaps, datas, expected_feature_version=None)
    assert r2["summary"]["eligible"] == 1 and r2["samples"][0]["feature_version"] == DEFAULT_FV
    # 两个都非默认版本 + 未指定 → 歧义拒绝
    snaps_amb = [mk_snap("600519", "2024-03-13", p, fv="v_a"),
                 mk_snap("600519", "2024-03-13", p, fv="v_b")]
    r3 = _build([label], snaps_amb, datas, expected_feature_version=None)
    assert r3["summary"]["eligible"] == 0
    assert any("feature_snapshot_ambiguous" in e for e in r3["excluded_samples"][0]["validation_errors"])


def test_case9_six_horizons_built_separately():
    f, p = _ident("p9")
    hs = ["T+1", "T+2", "T+3", "T+5", "T+10", "T+20"]
    labels = [mk_label("600519", "2024-03-13", horizon=h, pdv=p) for h in hs]
    snaps = [mk_snap("600519", "2024-03-13", p)]            # 同 anchor 一条快照服务六周期
    res = _build(labels, snaps, [mk_data("600519", f)])
    assert res["summary"]["eligible"] == 6
    assert set(res["summary"]["by_horizon"].keys()) == set(hs)
    assert all(v == 1 for v in res["summary"]["by_horizon"].values())


def test_case11_order_independence():
    f1, p1 = _ident("o1"); f2, p2 = _ident("o2")
    labels = [mk_label("600519", "2024-03-13", pdv=p1), mk_label("600519", "2024-03-14", pdv=p2)]
    snaps_a = [mk_snap("600519", "2024-03-13", p1), mk_snap("600519", "2024-03-14", p2)]
    snaps_b = list(reversed(snaps_a))
    datas = [mk_data("600519", f1), mk_data("600519", f2)]
    r_a = _build(labels, snaps_a, datas)
    r_b = _build(labels, snaps_b, datas)
    assert {s["sample_id"] for s in r_a["samples"]} == {s["sample_id"] for s in r_b["samples"]}


def test_case12_repeatability_identical():
    f, p = _ident("r12")
    labels = [mk_label("600519", "2024-03-13", pdv=p)]
    snaps = [mk_snap("600519", "2024-03-13", p)]
    datas = [mk_data("600519", f)]
    r1 = _build(labels, snaps, datas)
    r2 = _build(labels, snaps, datas)
    assert [s["sample_id"] for s in r1["samples"]] == [s["sample_id"] for s in r2["samples"]]
    assert r1["summary"] == r2["summary"]


# ---------------- Test 10：分页 >200 不漏（store 集成）----------------

@pytest.fixture
def db(tmp_path, monkeypatch):
    import pandas as pd
    from app.prediction import config as pcfg, phase1_store, trading_calendar as tcal
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "gate_a.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    # 安装确定性权威日历并落库版本（否则 store 构建器读到实时日历会因非权威而正确拒绝样本）
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, fetched_at="2020-01-01T00:00:00")
    phase1_store.save_calendar_version(tcal.calendar_info())
    yield phase1_store
    tcal._reset_for_test()
    phase1_store._inited[0] = False


def test_case10_pagination_over_200_not_missed(db):
    import pandas as pd, numpy as np
    from app.prediction import trading_calendar as tcal, data_versioning as dv
    phase1_store = db
    symbol = "600519"
    price_days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", periods=260)]
    close = np.linspace(10, 20, len(price_days))
    df = pd.DataFrame({"date": price_days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": price_days[-1],
                "adjust_factor_version": "af_v1", "fetched_at": "2020-06-01T00:00:00"}
    fields = dv.data_snapshot_fields(df)
    pdv = dv.price_data_version(df)
    cal_id = tcal.calendar_info()["calendar_version_id"]
    anchors = price_days[:205]
    for a in anchors:
        phase1_store.save_feature_snapshot(mk_snap(symbol, a, pdv))
    phase1_store.save_data_snapshot_metadata(
        symbol, fields["source"], fields["adjust"], fields["data_asof"], fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"], schema_version=fields["schema_version"],
        fetched_at=fields["fetched_at"], content_json=fields["content_json"],
        source_version=fields["source_version"], adjust_method=fields["adjust_method"],
        adjust_factor_version=fields["adjust_factor_version"])
    target_anchor = anchors[-1]
    lbl = mk_label(symbol, target_anchor, pdv=pdv); lbl["calendar_version_id"] = cal_id
    phase1_store.save_labels([lbl])
    assert len(phase1_store.list_all_feature_snapshots(symbol=symbol)) == 205
    res = pt.build_training_dataset_from_store(symbol, prediction_cutoff="2030-12-31")
    got_anchors = {s["anchor_date"] for s in res["samples"]}
    assert target_anchor in got_anchors
    assert res["summary"]["eligible"] >= 1
    assert res["dataset_complete"] is True
    s = res["samples"][0]
    for k in ["sample_id", "symbol", "anchor_date", "horizon", "prediction_cutoff",
              "feature_snapshot_id", "label_id", "source_data_snapshot_id", "feature_version",
              "label_version", "source_data_version", "pit_validation_status", "validation_errors"]:
        assert k in s
    assert s["pit_validation_status"] == "passed"
