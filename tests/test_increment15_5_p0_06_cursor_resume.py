"""增量15.5 · P0-06 真实游标分页跨页续跑 —— 真实 SQLite 集成测试。

缺陷：15.4 恢复时读取 prior_next_cursor 却未用于发现/分页，导致每次都从第一条重处理，永远返回同一 cursor。
修复：discover 结果确定性排序后按游标偏移切片；恢复从已保存 next_cursor 继续；每页持久化 next_cursor；
      数据耗尽返回 COMPLETED（next_cursor=None），不再永远停在同一个 cursor。
覆盖：max_pairs=1 第一页 → 恢复第二页 → 恢复第三页 → COMPLETED；且第二页不重复处理第一页。
"""
from __future__ import annotations

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import repository as oosrepo, schemas
from app.prediction.oos_evaluation import batch_evaluation_service as B


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    try:
        ps._inited[0] = False
    except Exception:
        pass
    try:
        pe.init_prediction_event_tables()
    except Exception:
        pass
    ps.init_phase1_tables()
    oosrepo.init_oos_tables()
    yield


def _mk_pair(symbol, horizon="T+1", anchor="2026-06-01"):
    lid = "lb-%s-%s" % (symbol, horizon)
    ps.save_multitarget_labels([{
        "label_id": lid, "symbol": symbol, "horizon": horizon, "anchor_date": anchor,
        "target_date": "2026-06-02", "label_status": "mature", "calculation_version": "c1",
        "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
        "provider": "eastmoney", "dataset": "ohlcv", "data_vintage_id": "vint1",
        "vendor_evidence_id": "vv1", "price_data_version": "pdv1", "content_hash": "pdv1",
        "vendor_published_at": "2026-06-02T15:00:00+08:00",
        "label_observed_at": "2026-06-02T15:05:00+08:00",
        "label_available_at": "2026-06-02T15:00:00+08:00",
        "label_availability_source": "vendor_published_at"}])
    ev = pe.create_prediction_event(
        symbol=symbol, horizon=horizon,
        prediction_started_at="2026-06-01T15:01:00+08:00",
        prediction_completed_at="2026-06-01T15:02:00+08:00",
        feature_available_at="2026-06-01T15:00:00+08:00",
        input_data_snapshot_id="ds1", feature_snapshot_id="fs1",
        model_name="lightgbm", model_version="v1", feature_version="fv1", calibration_version="cv1",
        prediction_cutoff="2026-06-01T15:00:00+08:00", prediction_status="produced",
        pred_distribution={"high": {"p50": 101.0}, "low": {"p50": 99.0}, "close": {"p50": 100.0}},
        model_artifact_id="art1", data_as_of=anchor)
    return ev["prediction_event_id"], lid


def test_cursor_resume_advances_across_pages_and_completes(env):
    for s in ("600000", "600001", "600002"):
        _mk_pair(s, "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests(max_pairs=1)
    assert r1["truncated"] is True and r1["next_cursor"] == "1"
    assert r1["processed"] == 1
    r2 = B.resume_batch_evaluation(r1["batch_id"])
    assert r2["status"] != "version_mismatch", r2
    assert r2["truncated"] is True and r2["next_cursor"] == "2"
    assert r2["processed"] == 1
    r3 = B.resume_batch_evaluation(r1["batch_id"])
    assert r3["truncated"] is False and r3["next_cursor"] is None
    assert r3["status"] in ("completed", "completed_with_failures")
    assert r3["processed"] == 1


def test_cursor_resume_does_not_reprocess_first_page(env):
    for s in ("600000", "600001", "600002"):
        _mk_pair(s, "T+1")
    r1 = B.run_batch_evaluation_isolated_for_tests(max_pairs=1)
    # 第一页处理 1 对
    assert r1["processed"] == 1
    # 恢复只应推进到第二页：不重复处理第一页（skipped_resumed 不含第一页）
    r2 = B.resume_batch_evaluation(r1["batch_id"])
    assert r2["processed"] == 1
    assert r2["skipped_resumed"] == 0
