"""增量13.6 · 证据模式（STRICT_PIT / LIVE_OBSERVED / NONE）· 验收测试。

验证：
- 真实 local_capture 采集链（observe_and_snapshot）可判为 LIVE_OBSERVED；
- local_capture **永远**不能升级为 STRICT_PIT（且 validate require_db_strict_pit 拒绝）；
- 伪造 trusted_publish_time 不能获得 STRICT_PIT；
- 缺 vendor_vintage_evidence 的历史事件必须拒绝 Strict PIT；
- 完整 vendor vintage 正例可通过 STRICT_PIT；
- 快照 symbol / hash / 绑定不匹配 → 拒绝 Strict。

模式口径：classify_evidence_mode(event) → {mode, issues, ...}；STRICT 仅由 DB verified vendor vintage 证据裁定。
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

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.decision import decision_repository as dr
from app.prediction import timeutil


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    ps.init_phase1_tables()
    pe._inited.discard(db); pe.init_prediction_event_tables()
    dr._inited.discard(db); dr.init_decision_tables()
    yield db
    ps._inited[0] = False
    pe._inited.discard(db); dr._inited.discard(db)


def _synth(n=60, seed=3):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.018, n)
    close = 10.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.007, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.007, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-16"), periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                         "close": close, "volume": vol, "amount": vol * close})


def _seed_data_feature_vendor(sym="600000", src="rec1", vv_hash="hash-ds"):
    dsid = ps.save_data_snapshot_metadata(sym, "eastmoney", "qfq", "2026-12-16", "fp1",
                                          content_hash="hash-ds", fetched_at="2026-12-16T15:00:00")
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    ps.save_vendor_vintage_evidence({"provider": "eastmoney", "dataset": "ohlcv", "symbol": sym,
                                     "data_vintage_id": src, "content_hash": vv_hash,
                                     "vendor_published_at": "2026-12-16T14:50:00",
                                     "verification_status": "verified", "verified_at": "2026-12-16T15:10:00"})
    return dsid, fid


def _mk_event(dsid, fid, **over):
    base = dict(symbol="600000", horizon="T+1",
                prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
                feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id=dsid,
                feature_snapshot_id=fid, model_name="statistical_mc", model_version="v1", feature_version="f1",
                source_record_id="rec1", vendor="eastmoney", vendor_published_at="2026-12-16T14:50:00",
                data_as_of="2026-12-16", first_observed_at="2026-12-16T15:00:00",
                data_fetched_at="2026-12-16T15:00:00", prediction_cutoff="2026-12-16T16:00:00",
                trusted_publish_time=True, local_hash_verified=True)
    base.update(over)
    return pe.create_prediction_event(**base)


def _seed_live_chain(sym="600000"):
    """构造一条确定性、可验证通过的 local_capture 证据链（data+feature+local evidence）。"""
    from app.prediction import data_versioning as dv
    df = _synth()
    fields = dv.data_snapshot_fields(df)
    dsid = ps.save_data_snapshot_metadata(
        sym, fields["source"], fields["adjust"], "2026-12-16", fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"], schema_version=fields["schema_version"],
        fetched_at="2026-12-16T15:00:00", content_json=fields.get("content_json"),
        source_version=fields.get("source_version"), adjust_method=fields.get("adjust_method"),
        adjust_factor_version="v1")
    eid = ps.save_local_capture_evidence({
        "evidence_type": "local_capture", "provider": fields["source"], "dataset": "ohlcv", "symbol": sym,
        "data_snapshot_id": dsid, "data_vintage_id": "local_%s" % dsid, "content_hash": fields["content_hash"],
        "source_version": fields.get("source_version"), "adjust_method": fields.get("adjust_method"),
        "adjust_factor_version": "v1", "schema_version": fields["schema_version"],
        "captured_at": "2026-12-16T15:00:00", "fetched_at": "2026-12-16T15:00:00",
        "evidence_uri": "sqlite://ds/%s" % dsid})
    vr = ps.verify_local_capture_evidence(eid)
    assert vr.get("ok"), vr
    fid = ps.save_feature_snapshot({"symbol": sym, "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    return dsid, fid, eid, "2026-12-16"


# 1) 合法 local_capture 证据链（DB 重算 hash 通过）→ LIVE_OBSERVED；且绝不 strict
def test_live_observed_real_chain(fresh_db):
    dsid, fid, eid, data_as_of = _seed_live_chain("600000")
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at="2026-12-16T15:06:00", prediction_completed_at="2026-12-16T15:06:05",
        feature_available_at="2026-12-16T15:00:00", input_data_snapshot_id=dsid, feature_snapshot_id=fid,
        model_name="statistical_mc", model_version="v1", feature_version="f1", source_record_id=eid,
        data_as_of=data_as_of, first_observed_at="2026-12-16T15:00:00", data_fetched_at="2026-12-16T15:00:00",
        prediction_cutoff="2026-12-16T16:00:00")
    res = pe.classify_evidence_mode(ev)
    assert res["mode"] == pe.EVIDENCE_LIVE, res
    ok_strict, _ = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok_strict is False


# 2) 完整 vendor vintage 证据 → STRICT_PIT 正例
def test_strict_pit_full_vendor(fresh_db):
    dsid, fid = _seed_data_feature_vendor()
    ev = _mk_event(dsid, fid)
    res = pe.classify_evidence_mode(ev)
    assert res["mode"] == pe.EVIDENCE_STRICT, res
    ok, issues = pe.validate_event_for_formal(ev, require_db_strict_pit=True, require_vendor_evidence=True)
    assert ok is True, issues


# 3) local_capture 永不升级 strict：只有本地证据 → LIVE/NONE，绝不 STRICT
def test_local_capture_never_strict(fresh_db):
    from app.prediction.collector import snapshot_service as snapsvc
    df = _synth(seed=9)
    s = snapsvc.observe_and_snapshot("600000", df, "2026-12-16")
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1",
        prediction_started_at=timeutil.now_iso(), prediction_completed_at=timeutil.now_iso(),
        feature_available_at=s["feature"]["feature_computed_at"] or s["data"]["fetched_at"],
        input_data_snapshot_id=s["data"]["data_snapshot_id"],
        feature_snapshot_id=s["feature"]["feature_snapshot_id"],
        model_name="m", model_version="v1", source_record_id=s["local_capture_evidence_id"],
        data_as_of=s["data"]["data_as_of"], first_observed_at=s["data"]["first_observed_at"],
        data_fetched_at=s["data"]["fetched_at"], prediction_cutoff=timeutil.now_iso())
    res = pe.classify_evidence_mode(ev)
    assert res["mode"] != pe.EVIDENCE_STRICT


# 4) 伪造 trusted_publish_time（无 DB 证据）→ 不 STRICT
def test_forged_trusted_not_strict(fresh_db):
    ev = _mk_event("ds-x", "fs-x")   # 无任何 DB 快照/证据
    res = pe.classify_evidence_mode(ev)
    assert res["mode"] != pe.EVIDENCE_STRICT


# 5) 缺 vendor_vintage_evidence → 拒绝 Strict
def test_no_vendor_strict_rejected(fresh_db):
    dsid = ps.save_data_snapshot_metadata("600000", "eastmoney", "qfq", "2026-12-16", "fp1",
                                          content_hash="hash-ds", fetched_at="2026-12-16T15:00:00")
    fid = ps.save_feature_snapshot({"symbol": "600000", "anchor_date": "2026-12-16", "feature_version": "f1",
                                    "source_data_version": "sdv1", "source_data_snapshot_id": dsid,
                                    "feature_schema_version": "fsv1",
                                    "computed_at": "2026-12-16T15:00:00", "available_at": "2026-12-16T15:00:00"})
    ev = _mk_event(dsid, fid, source_record_id="rec-none")
    ok, _ = pe.validate_event_for_formal(ev, require_db_strict_pit=True)
    assert ok is False


# 6) vendor content_hash 与 data snapshot 不一致 → 拒绝 Strict
def test_vendor_hash_mismatch_not_strict(fresh_db):
    dsid, fid = _seed_data_feature_vendor(vv_hash="hash-DIFFERENT")
    ev = _mk_event(dsid, fid)
    res = pe.classify_evidence_mode(ev)
    assert res["mode"] != pe.EVIDENCE_STRICT
