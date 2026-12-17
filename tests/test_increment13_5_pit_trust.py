"""增量13.5 · P0-01 Strict PIT 信任边界 · 验收测试（隔离临时 DB + 合成/fixture 证据，不冒充真实行情）。

核心命题（对应任务书「五、必须增加的测试」1–9）：
- 调用方伪造 trusted_publish_time=True，不能获得 Strict PIT；
- 本地哈希验证不能单独证明供应商发布时间（local_capture ≠ vendor publish time）；
- 缺 data_as_of 不能通过正式验证；
- 缺 vendor evidence 不能通过要求供应商证据的正式接口；
- 供应商证据 symbol/provider/hash 不匹配、发布时间晚于 prediction_cutoff、feature/data 快照不匹配 → 拒绝。

实现口径：`prediction_events.validate_event_for_formal(event, require_db_strict_pit=True)` 为**权威严格 PIT 校验**，
严格 PIT 只能由 DB 中持久化、已验证的 vendor_vintage_evidence 重算，绝不信任事件 JSON 自报字段。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.decision import decision_repository as dr


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    # 各家 store 的建表缓存复位（phase1_store 用 list，pe/dr 用 set）
    ps._inited[0] = False
    ps.init_phase1_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    dr._inited.discard(db); dr.init_decision_tables()
    yield db
    ps._inited[0] = False
    pe._inited.discard(db)
    dr._inited.discard(db)


def _seed_data_and_feature(sym="600000", ds_content_hash="hash-ds", anchor="2026-12-16",
                           fetched_at="2026-12-16T15:00:00", computed_at="2026-12-16T15:00:00"):
    dsid = ps.save_data_snapshot_metadata(sym, "eastmoney", "qfq", anchor, "fp1",
                                          content_hash=ds_content_hash, fetched_at=fetched_at)
    fid = ps.save_feature_snapshot({
        "symbol": sym, "anchor_date": anchor, "feature_version": "f1",
        "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
        "feature_schema_version": "fsv1", "computed_at": computed_at, "available_at": computed_at})
    return dsid, fid


def _seed_vendor(sym="600000", src="rec1", vendor="eastmoney",
                 vendor_pub="2026-12-16T14:50:00", content_hash="hash-ds",
                 status="verified", verified_at="2026-12-16T15:10:00", vv_symbol=None):
    return ps.save_vendor_vintage_evidence({
        "provider": vendor, "dataset": "ohlcv", "symbol": vv_symbol or sym,
        "data_vintage_id": src, "content_hash": content_hash,
        "vendor_published_at": vendor_pub, "verification_status": status,
        "verified_at": verified_at})


def _mk_event(dsid, fid, sym="600000", src="rec1", vendor="eastmoney",
              vendor_pub="2026-12-16T14:50:00", **over):
    base = dict(symbol=sym, horizon="T+1",
                prediction_started_at="2026-12-16T15:06:00",
                prediction_completed_at="2026-12-16T15:06:05",
                feature_available_at="2026-12-16T15:00:00",
                input_data_snapshot_id=dsid, feature_snapshot_id=fid,
                model_name="statistical_mc", model_version="v1", feature_version="f1",
                source_record_id=src, vendor=vendor, vendor_published_at=vendor_pub,
                data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
                data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00",
                trusted_publish_time=True, local_hash_verified=True)
    base.update(over)
    return pe.create_prediction_event(**base)


# ---------------------------------------------------------------------------
# 1) 伪造 trusted_publish_time=True（无 DB 证据）→ 权威正式校验拒绝
# ---------------------------------------------------------------------------
def test_forged_trusted_publish_time_not_strict(fresh_db):
    ev = _mk_event("ds-x", "fs-x")   # 快照/供应商证据均未入库
    # 证明：事件自报/存储的 pit_status 会因 trusted_publish_time=True 被判 strict（这就是历史漏洞）
    assert ev["pit_status"] == pe.PIT_STRICT
    # 但权威 DB 校验：伪造 trusted_publish_time 绝不能获得 strict
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("pit_not_strict_from_db" in i for i in issues)


# 2) 本地哈希验证不能单独证明供应商发布时间
def test_local_hash_only_not_strict(fresh_db):
    sym, src = "600000", "rec-local"
    dsid, fid = _seed_data_and_feature(sym, ds_content_hash="hash-local")
    # 只有 local_capture 证据（本地采集），没有 vendor_vintage（供应商发布时间）证据
    ps.save_local_capture_evidence({
        "evidence_id": src, "evidence_type": "local_capture", "provider": "eastmoney",
        "dataset": "ohlcv", "symbol": sym, "data_snapshot_id": dsid,
        "data_vintage_id": "local_%s" % dsid, "content_hash": "hash-local",
        "verification_status": "verified", "verified_at": "2026-12-16T15:10:00"})
    ev = _mk_event(dsid, fid, sym=sym, src=src, local_hash_verified=True)
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("only_local_capture_evidence_no_vendor_publish_time" in i for i in issues)


# 3) 缺 vendor evidence → 不能通过要求供应商证据的正式接口
def test_missing_vendor_evidence_rejected(fresh_db):
    sym = "600000"
    dsid, fid = _seed_data_and_feature(sym)
    ev = _mk_event(dsid, fid, sym=sym, src="rec-no-vendor")   # 无 vendor 记录
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True,
                                              require_vendor_evidence=True)
    assert ok is False
    assert any("vendor_vintage_evidence_not_found" in i or "pit_not_strict_from_db" in i for i in issues)


# 4) 缺 data_as_of → 不能通过正式验证
def test_missing_data_as_of_not_strict(fresh_db):
    sym, src = "600000", "rec1"
    # data snapshot 的 data_asof 也为空（DB 与事件都没有 data_as_of）→ 无论如何不得 strict
    dsid = ps.save_data_snapshot_metadata(sym, "eastmoney", "qfq", None, "fp-na",
                                          content_hash="hash-ds", fetched_at="2026-12-16T15:00:00")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    _seed_vendor(sym, src, content_hash="hash-ds", vendor_pub="2026-12-16T14:50:00")
    ev = _mk_event(dsid, fid, sym=sym, src=src, data_as_of=None)
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("pit_not_strict_from_db" in i for i in issues)


# 5) 供应商证据 symbol 不匹配（证据属于别的票）→ 拒绝
def test_vendor_wrong_symbol_rejected(fresh_db):
    sym = "600000"
    dsid, fid = _seed_data_and_feature(sym)
    # 供应商证据登记在 000001 名下，事件却是 600000 → 查不到该票的 vendor 证据
    _seed_vendor(sym="000001", src="rec1", content_hash="hash-ds")
    ev = _mk_event(dsid, fid, sym=sym, src="rec1")
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("vendor_vintage_evidence_not_found" in i for i in issues)


# 6) 供应商证据 content_hash 与 data snapshot 不一致 → 拒绝
def test_vendor_hash_mismatch_rejected(fresh_db):
    sym, src = "600000", "rec1"
    dsid, fid = _seed_data_and_feature(sym, ds_content_hash="hash-DS")
    _seed_vendor(sym, src, content_hash="hash-VV-DIFFERENT")
    ev = _mk_event(dsid, fid, sym=sym, src=src)
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("vendor_content_hash_mismatch" in i for i in issues)


# 7) 供应商发布时间晚于 prediction_cutoff → 拒绝
def test_vendor_published_after_cutoff_rejected(fresh_db):
    sym, src = "600000", "rec1"
    dsid, fid = _seed_data_and_feature(sym)
    _seed_vendor(sym, src, content_hash="hash-ds", vendor_pub="2026-12-16T17:00:00")  # > cutoff 16:00
    ev = _mk_event(dsid, fid, sym=sym, src=src, vendor_pub="2026-12-16T17:00:00")
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("vendor_published_after_cutoff" in i or "pit_reclassify_not_strict" in i for i in issues)


# 8) Feature Snapshot 与 Data Snapshot 不匹配 → 拒绝
def test_feature_data_snapshot_mismatch_rejected(fresh_db):
    sym = "600000"
    dsid1, fid1 = _seed_data_and_feature(sym, ds_content_hash="hash-ds", anchor="2026-12-16")
    # 另一个 data snapshot（不同指纹 → 不同 id）
    dsid2 = ps.save_data_snapshot_metadata(sym, "eastmoney", "qfq", "2026-12-16", "fp2",
                                           content_hash="hash-ds2")
    assert dsid1 != dsid2
    ev = _mk_event(dsid2, fid1, sym=sym)   # feature 绑定 dsid1，却声明 input=dsid2 → 不匹配
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("feature_snapshot_source_mismatch" in i for i in issues)


# 9) 正例：完整真实证据（data+feature+vendor verified, published<=cutoff）→ 严格 PIT 通过
def test_full_real_evidence_db_strict_pass(fresh_db):
    sym, src = "600000", "rec1"
    dsid, fid = _seed_data_and_feature(sym, ds_content_hash="hash-ds")
    _seed_vendor(sym, src, content_hash="hash-ds", vendor_pub="2026-12-16T14:50:00",
                 status="verified", verified_at="2026-12-16T15:10:00")
    ev = _mk_event(dsid, fid, sym=sym, src=src, vendor_pub="2026-12-16T14:50:00")
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True,
                                              require_vendor_evidence=True)
    assert ok is True, issues


# 10) 供应商证据未 verified → 拒绝
def test_vendor_not_verified_rejected(fresh_db):
    sym, src = "600000", "rec1"
    dsid, fid = _seed_data_and_feature(sym)
    _seed_vendor(sym, src, content_hash="hash-ds", status="pending", verified_at=None)
    ev = _mk_event(dsid, fid, sym=sym, src=src)
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False
    assert any("vendor_evidence_not_verified" in i for i in issues)
