"""第五轮专项测试（test_fifth_review.py）。

本轮已实现并测试的增量：
- P0-03：Strict PIT 强制完整 64 位十六进制 SHA-256；禁止前缀/短 hash 兜底；显式 snapshot_id 不能绕过 Hash 校验。
- P0-04：标签分页读取 fail-closed —— 第二次 count 失败必须 dataset_complete=False（不得用第一次 count 冒充成功），
         并补充真实 SQLite 全量读取完整性用例（1999/2000/2001/5000）。

本轮未实现（见 docs/stage2/quant_phase1_fifth_review_fix_report.md 的诚实状态）：
- P0-01 逐样本预测时点/训练截止拆分；P0-02 Vendor Vintage 证据库；P1-01 日历内容身份强化；
  P1-02 订单可执行状态重定义；P2 辅助函数/接口隔离加固。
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
from app.prediction import phase1_store


# ================= P0-03：完整 SHA-256 =================
def _pdv(tok, source="test", adjust="qfq"):
    return "2026-12-01|%s|%s|content=%s" % (source, adjust, tok)


def _ds(h, symbol="600519", sid="d1"):
    return {"snapshot_id": sid, "symbol": symbol, "content_hash": h, "source": "test", "adjust": "qfq"}


def test_p0_03_content_abc_rejected():
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": "2020-12-31|test|qfq|content=abc"}, [])
    assert got is None and any("legacy_short_hash" in e for e in errs)


def test_p0_03_63_hex_rejected():
    tok = "a" * 63
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(tok)}, [_ds(tok)])
    assert got is None and any("legacy_short_hash" in e for e in errs)


def test_p0_03_non_hex_rejected():
    tok = "z" * 64  # 长度够但非十六进制
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(tok)}, [_ds(tok)])
    assert got is None and any("legacy_short_hash" in e for e in errs)


def test_p0_03_wrong_full_hash_rejected():
    h1 = hashlib.sha256(b"a").hexdigest()
    h2 = hashlib.sha256(b"b").hexdigest()
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(h1)}, [_ds(h2)])
    assert got is None and any("source_data_snapshot_missing" in e for e in errs)


def test_p0_03_correct_full_hash_passes():
    h = hashlib.sha256(b"a").hexdigest()
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(h)}, [_ds(h)])
    assert got is not None and not errs and got["snapshot_id"] == "d1"


def test_p0_03_explicit_snapshot_id_cannot_bypass_hash():
    h1 = hashlib.sha256(b"a").hexdigest()
    h2 = hashlib.sha256(b"b").hexdigest()
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(h1), "source_data_snapshot_id": "dX"},
        [_ds(h2, sid="dX")])
    assert got is None and any("content_hash_mismatch" in e for e in errs)


def test_p0_03_short_ds_hash_no_prefix_match():
    h = hashlib.sha256(b"a").hexdigest()
    got, errs = pt.match_data_snapshot_for_label(
        {"symbol": "600519", "price_data_version": _pdv(h)},
        [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h[:16], "source": "test", "adjust": "qfq"}])
    assert got is None and any("source_data_snapshot_missing" in e for e in errs)


# ================= P0-04：分页 fail-closed =================
def test_p0_04_second_count_failure_fail_closed():
    calls = {"n": 0}

    def count_fn():
        calls["n"] += 1
        if calls["n"] == 1:
            return 3
        raise RuntimeError("db gone")

    rows = [{"label_id": i, "symbol": "s", "anchor_date": "2020-01-0%d" % i, "horizon": "T+1"} for i in (1, 2, 3)]

    def page_fn(page, size):
        return rows if page == 1 else []

    out = phase1_store.load_all_labels(symbol="s", page_size=10, _count_fn=count_fn, _page_fn=page_fn)
    assert out["dataset_complete"] is False
    assert out["dataset_status"] == "count_recheck_failed"
    assert out["truncation_detected"] is True
    assert out["error"] and "count_recheck_failed" in out["error"]


def test_p0_04_page_read_failure_fail_closed():
    def count_fn():
        return 5

    def page_fn(page, size):
        if page == 1:
            raise RuntimeError("mid read fail")
        return []

    out = phase1_store.load_all_labels(symbol="s", page_size=10, _count_fn=count_fn, _page_fn=page_fn)
    assert out["dataset_complete"] is False
    assert out["dataset_status"] == "page_read_failed"


def _tmpdb(tmp_path, monkeypatch):
    from app.prediction import config as pcfg
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p1.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    return phase1_store


def _real_labels(n):
    import datetime
    d = datetime.date(2015, 1, 1)
    dates = []
    while len(dates) < n:
        if d.weekday() < 5:
            dates.append(d.strftime("%Y-%m-%d"))
        d += datetime.timedelta(days=1)
    pdv = "2020-12-31|test|qfq|content=" + "a" * 64
    return [{"label_id": "L%06d" % i, "symbol": "600519", "anchor_date": dates[i], "horizon": "T+1",
             "target_date": dates[i], "label_status": "mature",
             "label_available_at": dates[i] + "T15:00:00+08:00",
             "trading_calendar_version": "cv", "price_data_version": pdv,
             "calculation_version": "v1"} for i in range(n)]


@pytest.mark.parametrize("n", [1999, 2000, 2001, 5000])
def test_p0_04_real_sqlite_full_read_complete(tmp_path, monkeypatch, n):
    store = _tmpdb(tmp_path, monkeypatch)
    try:
        counts = store.save_labels(_real_labels(n))
        assert counts["rejected_count"] == 0, counts
        out = store.load_all_labels(symbol="600519", page_size=500)
        assert out["dataset_complete"] is True, {k: out[k] for k in
                                                 ("dataset_status", "database_label_count", "loaded_label_count", "error")}
        assert out["dataset_status"] == "complete"
        assert out["database_label_count"] == n
        assert out["loaded_label_count"] == n
        assert out["pagination_count"] >= 1
        assert len(out["labels"]) == n
        assert len({l["label_id"] for l in out["labels"]}) == n  # 无重复
        assert out["duplicate_detected"] is False
        assert out["truncation_detected"] is False
    finally:
        phase1_store._inited[0] = False


def test_p0_04_real_sqlite_duplicate_detected(tmp_path, monkeypatch):
    """真实 SQLite：分页期间出现重复 label_id（同一页重复返回）应被识别且不判定 complete。"""
    store = _tmpdb(tmp_path, monkeypatch)
    try:
        store.save_labels(_real_labels(5))
        real_page = store.get_labels_page

        def dup_page(page, size):
            if page == 1:
                rows = real_page(symbol="600519", page=1, page_size=3)
                return rows + rows[:1]  # 人为重复一条
            return []

        out = store.load_all_labels(symbol="600519", page_size=3, _page_fn=dup_page)
        assert out["duplicate_detected"] is True
        assert out["dataset_complete"] is False
    finally:
        phase1_store._inited[0] = False


# ================= P0-02：Vendor Vintage 真实证据（增量2） =================
def _vds(**over):
    d = {"snapshot_id": "Dv", "symbol": "600519", "content_hash": "a" * 64, "source": "test",
         "adjust": "qfq", "adjust_factor_version": "af_v1", "schema_version": "ohlcv_content_v2",
         "data_asof": "2020-12-01", "fetched_at": None, "data_vintage_id": "vendor_v1",
         "provider": "prov", "dataset": "ohlcv", "vendor_published_at": "2019-01-01T00:00:00"}
    d.update(over)
    return d


def _ev(ds, **over):
    e = {"verification_status": "verified", "content_hash": ds["content_hash"], "source": "test",
         "adjust_method": "qfq", "adjust_factor_version": "af_v1", "schema_version": "ohlcv_content_v2",
         "provider": "prov", "dataset": "ohlcv", "symbol": "600519",
         "vendor_published_at": "2019-01-01T00:00:00"}
    e.update(over)
    return e


def _verify(ds, lookup):
    return pt._verify_vendor_vintage(ds, "2028-12-31", lookup=lookup)


def test_p0_02_no_evidence_rejected():
    r = _verify(_vds(), lambda _ds: None)
    assert not r["ok"] and any("vendor_vintage_evidence_unavailable" in x for x in r["reasons"])


def test_p0_02_valid_evidence_passes():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds))
    assert r["ok"], r["reasons"]


def test_p0_02_content_hash_mismatch_rejected():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds, content_hash="b" * 64))
    assert not r["ok"] and any("vendor_evidence_content_hash_mismatch" in x for x in r["reasons"])


def test_p0_02_published_after_rejected():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds, vendor_published_at="2030-01-01T00:00:00"))
    assert not r["ok"] and any("published_after_sample_prediction_at" in x for x in r["reasons"])


def test_p0_02_adjust_factor_version_mismatch_rejected():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds, adjust_factor_version="af_v2"))
    assert not r["ok"] and any("adjust_factor_version_mismatch" in x for x in r["reasons"])


def test_p0_02_not_verified_rejected():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds, verification_status="unverified"))
    assert not r["ok"] and any("vendor_evidence_not_verified" in x for x in r["reasons"])


def test_p0_02_symbol_mismatch_rejected():
    ds = _vds()
    r = _verify(ds, lambda _ds: _ev(ds, symbol="000001"))
    assert not r["ok"] and any("vendor_evidence_symbol_mismatch" in x for x in r["reasons"])


def test_p0_02_store_conflict_and_lookup(tmp_path, monkeypatch):
    from app.prediction import config as pcfg
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "v.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    try:
        rec = {"provider": "prov", "dataset": "ohlcv", "symbol": "600519", "data_vintage_id": "vendor_v1",
               "vendor_published_at": "2019-01-01T00:00:00", "content_hash": "a" * 64, "source": "test",
               "adjust_method": "qfq", "adjust_factor_version": "af_v1", "schema_version": "ohlcv_content_v2",
               "evidence_uri": "vendor://prov/ohlcv/600519/vendor_v1", "verification_status": "verified",
               "verified_at": "2020-01-01T00:00:00"}
        eid = phase1_store.save_vendor_vintage_evidence(rec)
        got = phase1_store.get_vendor_vintage_evidence("prov", "ohlcv", "600519", "vendor_v1")
        assert got and got["content_hash"] == "a" * 64 and got["verification_status"] == "verified"
        assert phase1_store.save_vendor_vintage_evidence(rec) == eid  # 幂等
        rec2 = dict(rec); rec2["content_hash"] = "b" * 64
        with pytest.raises(ValueError):
            phase1_store.save_vendor_vintage_evidence(rec2)  # 冲突不静默覆盖
    finally:
        phase1_store._inited[0] = False


# ================= P0-01：sample_prediction_at / training_cutoff 分离（增量2） =================
def _p01(anchor="2020-06-01", fetched="2020-05-01T00:00:00", feat_avail="2020-06-01T15:00:00+08:00",
         label_avail="2020-06-02T15:00:00+08:00", target="2020-06-02", cal_fetched="2020-01-01T00:00:00"):
    from app.prediction import data_versioning as dv
    import pandas as pd
    import numpy as np
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp(anchor), periods=60)]
    close = np.linspace(10, 12, len(days))
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": days[-1],
                "adjust_factor_version": "af_v1", "fetched_at": fetched}
    fields = dv.data_snapshot_fields(df)
    pdv = dv.price_data_version(df)
    ds = {"snapshot_id": "D1", "symbol": "600519", "content_hash": fields["content_hash"], "source": "test",
          "adjust": "qfq", "adjust_factor_version": fields["adjust_factor_version"],
          "schema_version": fields["schema_version"], "data_asof": fields["data_asof"],
          "fetched_at": fields["fetched_at"], "content_json": fields["content_json"]}
    label = {"symbol": "600519", "anchor_date": anchor, "horizon": "T+1", "label_status": "mature",
             "target_date": target, "label_available_at": label_avail, "price_data_version": pdv,
             "trading_calendar_version": "cv", "calendar_version_id": "cal-x",
             "calculation_version": "v1", "label_id": "L1"}
    snap = {"snapshot_id": "S1", "symbol": "600519", "anchor_date": anchor, "feature_version": "v2",
            "source_data_version": pdv, "available_at": feat_avail, "feature_values": {"close": 10.0},
            "feature_quality": {"per_feature_available_at": {"close": feat_avail}}}
    import json as _json
    import hashlib as _hl
    cal_days = sorted(["2020-01-02", "2020-01-03", "2020-06-01", "2020-06-02"])
    days_json = _json.dumps(cal_days)
    cal_hash = _hl.sha256(_json.dumps(cal_days, separators=(",", ":")).encode("utf-8")).hexdigest()
    cid = "cal-" + cal_hash[:16]
    label["calendar_version_id"] = cid
    cal_by_id = {cid: {"calendar_version_id": cid, "version": "cv", "source": "test",
                       "coverage_start": "2018-01-01", "coverage_end": "2027-12-31", "authoritative": 1,
                       "content_hash": cal_hash, "days_json": days_json, "fetched_at": cal_fetched}}
    return label, snap, ds, cal_by_id


def _p01_run(label, snap, ds, cal_by_id, training_cutoff="2028-12-31"):
    return pt.build_training_samples_matched(
        [label], [snap], [ds], prediction_cutoff="2028-12-31",
        calendar_info={"source": "test", "authoritative": True}, calendar_versions=None,
        calendar_versions_by_id=cal_by_id, source_data_check=True, training_cutoff=training_cutoff)


def test_p0_01_fetched_after_sample_prediction_at_but_before_training_cutoff_rejected():
    # 反例：anchor=2020-06-01, fetched=2021-01-01, training_cutoff=2028-12-31 → 必须拒绝
    label, snap, ds, cal = _p01(fetched="2021-01-01T00:00:00")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 0
    errs = r["excluded_samples"][0]["validation_errors"]
    assert any("source_data_fetched_after_sample_prediction_at" in e for e in errs), errs


def test_p0_01_valid_strict_passes_with_evidence():
    label, snap, ds, cal = _p01(fetched="2020-05-01T00:00:00")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 1, r["excluded_samples"]
    s = r["samples"][0]
    assert s["sample_prediction_at"] == "2020-06-01T15:05:00+08:00"  # 增量12.2 P0-01：默认信号时刻改为 15:05（收盘后采集完成），非 15:00
    assert s["training_cutoff"] == "2028-12-31"
    for k in ["sample_prediction_at", "training_cutoff", "source_data_fetched_at", "source_data_available_at",
              "feature_snapshot_available_at", "per_feature_available_at_evidence", "calendar_fetched_at",
              "label_available_at", "pit_validation_status", "validation_errors"]:
        assert k in s, k


def test_p0_01_feature_after_sample_prediction_rejected():
    label, snap, ds, cal = _p01(fetched="2020-05-01T00:00:00", feat_avail="2020-08-01T00:00:00+08:00")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 0


def test_p0_01_calendar_fetched_after_sample_prediction_rejected():
    label, snap, ds, cal = _p01(fetched="2020-05-01T00:00:00", cal_fetched="2021-01-01T00:00:00")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 0


def test_p0_01_label_after_training_cutoff_rejected():
    label, snap, ds, cal = _p01(fetched="2020-05-01T00:00:00", label_avail="2029-06-01T15:00:00+08:00")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 0


def test_p0_01_target_not_after_sample_prediction_rejected():
    label, snap, ds, cal = _p01(fetched="2020-05-01T00:00:00", target="2020-06-01")
    r = _p01_run(label, snap, ds, cal)
    assert r["sample_count"] == 0
    assert any("target_date_not_after_sample_prediction_at" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_p0_01_legacy_mode_not_marked_strict():
    label, snap, ds, cal = _p01(fetched="2021-01-01T00:00:00")  # 晚于 anchor 但早于 cutoff 2028
    r = pt.build_training_samples_matched(
        [label], [snap], [ds], prediction_cutoff="2028-12-31",
        calendar_info={"source": "test", "authoritative": True}, calendar_versions=None,
        calendar_versions_by_id=cal, source_data_check=True)  # 不传 training_cutoff → legacy
    assert r["pit_mode"] == "legacy_single_cutoff" and r["strict_pit_eligible"] is False



# ================= P1-01：交易日历内容身份（增量2） =================
def _cal_ident(days, cid=None, ch=None):
    import json as _json
    import hashlib as _hl
    dl = sorted(days)
    dj = _json.dumps(dl)
    h = _hl.sha256(_json.dumps(dl, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"calendar_version_id": cid or ("cal-" + h[:16]), "version": "cv", "source": "test",
            "coverage_start": "2018-01-01", "coverage_end": "2027-12-31", "authoritative": 1,
            "content_hash": ch if ch is not None else h, "days_json": dj, "fetched_at": "2020-01-01T00:00:00"}, h


def _cal_label(cid):
    return {"symbol": "600519", "anchor_date": "2020-06-01", "horizon": "T+1", "label_status": "mature",
            "target_date": "2020-06-02", "trading_calendar_version": "cv", "calendar_version_id": cid,
            "price_data_version": "2020-12-01|test|qfq|content=" + "a" * 64}


def _vca(rec, cid, require=True):
    from app.prediction import pit_validation as pv
    return pv.validate_calendar_authority([_cal_label(cid)], calendar_versions_by_id={cid: rec},
                                          require_calendar_version_id=True,
                                          require_full_content_identity=require)


def test_p1_01_full_identity_ok():
    rec, h = _cal_ident(["2020-01-02", "2020-01-03"])
    cid = "cal-" + h[:16]
    r = _vca(rec, cid)
    assert r["ok"], r["reasons"]


def test_p1_01_hash_vs_days_json_mismatch_rejected():
    rec, h = _cal_ident(["2020-01-02", "2020-01-03"])
    rec["content_hash"] = "b" * 64  # 与 days_json 重算不一致
    cid = "cal-" + h[:16]
    r = _vca(rec, cid)
    assert not r["ok"] and any("calendar_content_hash_mismatch" in x for x in r["reasons"])


def test_p1_01_id_hash_binding_mismatch_rejected():
    rec, h = _cal_ident(["2020-01-02", "2020-01-03"])
    wrong_cid = "cal-" + ("0" * 16)  # 与内容 hash 不绑定
    rec["calendar_version_id"] = wrong_cid
    r = _vca(rec, wrong_cid)
    assert not r["ok"] and any("calendar_version_id_hash_binding_mismatch" in x for x in r["reasons"])


def test_p1_01_missing_days_json_rejected_in_strict():
    rec, h = _cal_ident(["2020-01-02"])
    rec["days_json"] = None
    cid = rec["calendar_version_id"]
    r = _vca(rec, cid)
    assert not r["ok"] and any("calendar_days_json_missing" in x or "calendar_content_hash_missing" in x
                               for x in r["reasons"])


def test_p1_01_same_source_version_diff_content_distinct(tmp_path, monkeypatch):
    from app.prediction import config as pcfg
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "cal.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    try:
        rec1, h1 = _cal_ident(["2020-01-02"])
        rec2, h2 = _cal_ident(["2020-01-02", "2020-01-03"])  # 同 source_version('cv','test')，不同内容
        rec1["version"] = "cv"; rec2["version"] = "cv"
        c1 = phase1_store.save_calendar_version(rec1)
        c2 = phase1_store.save_calendar_version(rec2)
        assert c1 != c2
        m = phase1_store.calendar_versions_by_id()
        assert c1 in m and c2 in m  # 两版本均保留
    finally:
        phase1_store._inited[0] = False


# ================= P0-03（增量5）：买入决策市场规则 + 交易成本证据门禁 =================
def _p03_feas():
    return dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
                dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


def _p03_mre():
    from app.prediction.decision import formulas as F
    return F.MarketRuleEvidence(exchange="SSE", board="main", security_type="stock",
                                price_limit_rule_version="v1", effective_date="2026-01-01", data_source="manual")


def _p03_ce(status="broker_verified"):
    from app.prediction.decision import formulas as F
    return F.TradingCostEvidence(broker_or_account_source="t", commission_rate=0.00025, commission_min=5.0,
                                 stamp_tax_rate=0.0005, transfer_fee_rate=0.00001, config_version="v1",
                                 effective_date="2026-01-01", confirmed_status=status)


def test_p0_03_status_string_without_evidence_not_executable():
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          entry_rule={"entry_lower_bound": 85}, **_p03_feas())
    assert r["executable"] is False
    assert "market_rule_evidence_missing" in r["executable_reasons"]
    assert "trading_cost_evidence_missing" in r["executable_reasons"]


def test_p0_03_full_evidence_executable():
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_p03_mre(), cost_evidence=_p03_ce(),
                          entry_rule={"entry_lower_bound": 85}, **_p03_feas())
    assert r["executable"] is True and r["decision_ready"] is True


def test_p0_03_entry_missing_not_executable_but_buy_high_returned():
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_p03_mre(), cost_evidence=_p03_ce(), **_p03_feas())
    assert r["feasible"] is True and r["buy_high"] is not None
    assert r["executable"] is False
    assert "entry_lower_bound_not_established" in r["executable_reasons"]


def test_p0_03_cost_evidence_unconfirmed_not_executable():
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_p03_mre(), cost_evidence=_p03_ce(status="estimated_default"),
                          entry_rule={"entry_lower_bound": 85}, **_p03_feas())
    assert r["executable"] is False
    assert "trading_cost_evidence_missing" in r["executable_reasons"]
