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
