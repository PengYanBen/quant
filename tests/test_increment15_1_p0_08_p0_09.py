"""增量15.1 · P0-08（快照分离核验）+ P0-09（批量评估加固）测试。

P0-08：预测输入快照 vs 实际标签快照分别核验；标签内容哈希对照标签自身快照（不与输入快照混算）；
       输入快照无未来数据泄漏。P0-09：resolver 隔离 / 权威标签版本 / 分页 / 断点恢复 / 触发入口。
"""
from __future__ import annotations

import datetime as dt
import inspect

import pytest

import app.prediction.config as pconfig
import app.prediction.phase1_store as ps
import app.prediction.prediction_events as pe
from app.prediction.oos_evaluation import (
    validator, batch_evaluation_service as B, evaluation_service, repository, schemas,
)

_TZ = dt.timezone(dt.timedelta(hours=8))


# =============== P0-08 快照分离 ===============
def test_p0_08_input_snapshot_future_data_leak(monkeypatch):
    event = {"symbol": "600000", "input_data_snapshot_id": "ds-in"}
    monkeypatch.setattr(ps, "get_data_snapshot",
                        lambda sid: {"symbol": "600000", "data_asof": "2026-06-05", "content_hash": "H"}
                        if sid == "ds-in" else None)
    issues = validator._verify_input_snapshot(event, dt.datetime(2026, 6, 1, 15, 0, tzinfo=_TZ), True)
    assert any("future_data_leak" in i for i in issues), issues


def test_p0_08_input_snapshot_symbol_mismatch(monkeypatch):
    event = {"symbol": "600000", "input_data_snapshot_id": "ds-in"}
    monkeypatch.setattr(ps, "get_data_snapshot",
                        lambda sid: {"symbol": "000001", "data_asof": "2026-06-01"} if sid == "ds-in" else None)
    issues = validator._verify_input_snapshot(event, dt.datetime(2026, 6, 1, tzinfo=_TZ), True)
    assert "input_snapshot_symbol_mismatch" in issues


def test_p0_08_input_snapshot_missing_record_no_hard_block(monkeypatch):
    monkeypatch.setattr(ps, "get_data_snapshot", lambda sid: None)
    assert validator._verify_input_snapshot(
        {"symbol": "600000", "input_data_snapshot_id": "ds-x"},
        dt.datetime(2026, 6, 1, tzinfo=_TZ), True) == []


def _lb(**over):
    d = {"label_id": "lb1", "symbol": "600000", "horizon": "T+1", "label_status": "mature",
         "label_available_at": "2026-06-02T15:00:00+08:00",
         "label_observed_at": "2026-06-02T15:05:00+08:00",
         "label_availability_source": "vendor_published_at", "vendor_evidence_id": "vv1",
         "provider": "eastmoney", "dataset": "ohlcv", "data_vintage_id": "vint1",
         "price_data_version": "pdv1", "content_hash": "pdv1", "snapshot_id": "ds-label", "adjustment_version": None}
    d.update(over)
    return d


def _vv(h="pdv1"):
    return {"evidence_id": "vv1", "verification_status": "verified",
            "verified_at": "2026-06-02T15:00:00+08:00", "symbol": "600000",
            "provider": "eastmoney", "dataset": "ohlcv", "content_hash": h,
            "vendor_published_at": "2026-06-02T15:00:00+08:00", "adjust_factor_version": None}


def test_p0_08_no_conflation_between_input_and_label_snapshot(monkeypatch):
    # 输入快照 hash 与 标签快照 hash 不同（合法，不要求相等）；标签内容需对照标签自身快照，不得与输入快照混算
    event = {"symbol": "600000", "input_data_snapshot_id": "ds-input"}
    monkeypatch.setattr(ps, "get_vendor_vintage_evidence", lambda p, d, s, v: _vv("pdv1"))

    def gds(sid):
        if sid == "ds-label":
            return {"symbol": "600000", "content_hash": "pdv1", "source": "eastmoney", "adjust_factor_version": None}
        if sid == "ds-input":
            return {"symbol": "600000", "content_hash": "DIFFERENT_INPUT_HASH", "data_asof": "2026-06-01"}
        return None
    monkeypatch.setattr(ps, "get_data_snapshot", gds)
    block, reject = validator._verify_label_evidence_formal(
        _lb(), event, dt.datetime(2026, 6, 1, 15, 0, tzinfo=_TZ), True)
    assert not any("content_hash" in b for b in block), block


def test_p0_08_label_snapshot_hash_mismatch_blocks(monkeypatch):
    event = {"symbol": "600000", "input_data_snapshot_id": "ds-input"}
    monkeypatch.setattr(ps, "get_vendor_vintage_evidence", lambda p, d, s, v: _vv("pdv1"))

    def gds(sid):
        if sid == "ds-label":
            return {"symbol": "600000", "content_hash": "WRONG_HASH", "source": "eastmoney", "adjust_factor_version": None}
        if sid == "ds-input":
            return {"symbol": "600000", "content_hash": "H", "data_asof": "2026-06-01"}
        return None
    monkeypatch.setattr(ps, "get_data_snapshot", gds)
    block, reject = validator._verify_label_evidence_formal(
        _lb(), event, dt.datetime(2026, 6, 1, 15, 0, tzinfo=_TZ), True)
    assert "vendor_evidence_content_hash_vs_label_snapshot_mismatch" in block  # P0-05：pdv≠content_hash，改由 vendor vs 快照哈希不匹配判定


# =============== P0-09 批处理加固 ===============
@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    repository.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    try:
        ps._inited[0] = False
    except Exception:
        pass
    ps.init_phase1_tables()
    repository.init_oos_tables()
    yield
    repository.reset_for_tests()


def _fake_eval(eid, lid, **kw):
    return {"eligibility_status": "BLOCKED", "evaluation_id": "ev-%s" % eid,
            "eligibility_reasons_json": "[]"}


def test_p0_09_resolver_exception_isolated(tmpdb, monkeypatch):
    pairs = [({"prediction_event_id": "A", "symbol": "600000", "horizon": "T+1", "data_as_of": "2026-06-01"}, {"label_id": "la"}),
             ({"prediction_event_id": "B", "symbol": "600000", "horizon": "T+1", "data_as_of": "2026-06-02"}, {"label_id": "lb"})]
    monkeypatch.setattr(B, "discover_pairs", lambda *a, **k: pairs)
    monkeypatch.setattr(evaluation_service, "evaluate", _fake_eval)

    def resolver(ev, lb):
        if ev["prediction_event_id"] == "A":
            raise RuntimeError("boom")
        return {}
    res = B.run_batch_evaluation_isolated_for_tests(model_info_resolver=resolver)
    assert res["resolver_errors"] == 1
    assert res["processed"] == 1     # B 仍被处理，整批不崩
    assert res["status"] == "completed_with_failures"


def test_p0_09_checkpoint_resume(tmpdb, monkeypatch):
    ev = {"prediction_event_id": "C", "symbol": "600000", "horizon": "T+1", "data_as_of": "2026-06-01"}
    monkeypatch.setattr(B, "discover_pairs", lambda *a, **k: [(ev, {"label_id": "lc"})])
    monkeypatch.setattr(evaluation_service, "evaluate", _fake_eval)
    r1 = B.run_batch_evaluation_isolated_for_tests()
    assert r1["processed"] == 1 and r1["checkpoint"]["processed_pairs"] == ["C|lc"]
    r2 = B.run_batch_evaluation_isolated_for_tests(checkpoint=r1["checkpoint"])
    assert r2["skipped_resumed"] == 1 and r2["processed"] == 0


def test_p0_09_authoritative_label_selection():
    a = {"label_id": "v1", "label_observed_at": "2026-06-02T15:00:00+08:00", "calculation_version": "c1"}
    b = {"label_id": "v2", "label_observed_at": "2026-06-03T15:00:00+08:00", "calculation_version": "c2"}
    assert B._authoritative_label(a, b)["label_id"] == "v2"
    assert B._authoritative_label(b, a)["label_id"] == "v2"


def test_p0_09_pagination_discovers_all(monkeypatch):
    LAB = [{"label_status": "mature", "symbol": "600000", "horizon": "T+1",
            "anchor_date": "2026-06-%02d" % (i + 1), "label_id": "l%d" % i} for i in range(5)]
    EV = [{"symbol": "600000", "horizon": "T+1", "data_as_of": "2026-06-%02d" % (i + 1),
           "prediction_event_id": "e%d" % i} for i in range(5)]
    monkeypatch.setattr(ps, "list_multitarget_labels",
                        lambda **kw: LAB[kw.get("offset", 0):kw.get("offset", 0) + kw.get("limit", 100)])
    monkeypatch.setattr(pe, "list_prediction_events",
                        lambda **kw: EV[kw.get("offset", 0):kw.get("offset", 0) + kw.get("limit", 100)])
    pairs = B.discover_pairs(page_size=2)
    assert len(pairs) == 5   # limit 上限不会静默遗漏


def test_p0_09_prod_entry_no_fixture_and_trigger():
    assert "fixture_mode" not in inspect.signature(B.run_batch_evaluation).parameters
    assert callable(B.trigger_batch_evaluation)
