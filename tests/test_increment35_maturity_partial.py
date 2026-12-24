"""增量35 回归测试：成熟阶段部分失败状态（P0）。

修复：旧 _maturity_status 仅在 failed>0 且 matured==0 且 pending==0 时判 failed，
导致「部分成功部分失败」被标 ok、「pending+failed」只显示 pending、_combine_overall 不识别
partial、_already_done_today 误判完成阻止重试。

覆盖任务书 §二 验收：全部成功 / 全部 pending / matured>0&failed>0 / pending>0&failed>0 /
全部 failed / partial 下次 tick 可重试 / 重试不重复保存已成功标签 / 旧任务兼容。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import phase1_store as ps
from app.prediction.collector import scheduler
from app.prediction.collector import run_task_store
from app.prediction.collector import collection_repository as crepo


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    ps._inited[0] = False
    ps.init_phase1_tables()
    crepo._inited[0] = False
    crepo.init_collection_tables()
    run_task_store._inited.discard(db)
    run_task_store._ensure()
    yield tmp_path
    ps._inited[0] = False
    crepo._inited[0] = False


# ---------- unit: _maturity_status ----------
def test_all_success_completed():
    assert scheduler._maturity_status({"matured": 5, "pending": 0, "failed": 0}) == "completed"


def test_all_pending():
    assert scheduler._maturity_status({"matured": 0, "pending": 5, "failed": 0}) == "pending"


def test_matured_and_failed_is_partial():
    assert scheduler._maturity_status({"matured": 3, "pending": 0, "failed": 2}) == "partial"


def test_pending_and_failed_is_partial():
    assert scheduler._maturity_status({"matured": 0, "pending": 3, "failed": 2}) == "partial"


def test_all_failed():
    assert scheduler._maturity_status({"matured": 0, "pending": 0, "failed": 5}) == "failed"


def test_none_skipped():
    assert scheduler._maturity_status(None) == "skipped"


def test_error_failed():
    assert scheduler._maturity_status({"error": "boom"}) == "failed"


# ---------- unit: _combine_overall ----------
def test_combine_partial_from_maturity():
    assert scheduler._combine_overall("complete", "complete", "partial", "ok", [], "complete") == "partial"


def test_combine_failed_from_maturity():
    assert scheduler._combine_overall("complete", "complete", "failed", "ok", [], "complete") == "failed"


def test_combine_pending_is_completed():
    # pending 只是正常前向等待，不应阻断/触发重试
    assert scheduler._combine_overall("complete", "complete", "pending", "ok", [], "complete") == "completed"


# ---------- _phase_summary maturity_detail ----------
def test_phase_summary_partial_detail():
    res = {"collection": {"status": "complete"},
           "maturity": {"matured": 3, "pending": 0, "failed": 2,
                        "failed_reasons": ["600000/T+3:error"]},
           "production": {"status": "complete",
                          "phases": {"production": "complete", "maturity": "skipped", "oos": "ok"},
                          "persist_errors": []}}
    s = scheduler._phase_summary(res)
    assert s["maturity"] == "partial"
    assert s["overall"] == "partial"
    assert s["maturity_detail"]["matured"] == 3 and s["maturity_detail"]["failed"] == 2
    assert "600000/T+3:error" in s["maturity_detail"]["failed_reasons"]


# ---------- integration: retry next tick after partial ----------
def _res(matured, pending, failed):
    return {"collection": {"status": "complete"},
            "maturity": {"matured": matured, "pending": pending, "failed": failed,
                         "failed_reasons": (["x"] if failed else [])},
            "production": {"status": "complete",
                           "phases": {"production": "complete", "maturity": "skipped", "oos": "ok"},
                           "persist_errors": []}}


def test_partial_retry_then_done(fresh_db, monkeypatch):
    seq = {"n": 0}

    def cycle(symbols, trade_date=None, days=None):
        seq["n"] += 1
        return _res(3, 0, 2) if seq["n"] == 1 else _res(5, 0, 0)

    monkeypatch.setattr(scheduler, "run_cycle", cycle)
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    assert scheduler.get_run_status(r1["task_id"])["status"] == "partial"
    assert scheduler._already_done_today("2026-12-15") is False      # 允许下次 tick 重试
    r2 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    assert scheduler.get_run_status(r2["task_id"])["status"] == "completed"
    assert scheduler._already_done_today("2026-12-15") is True


def test_health_shows_maturity_detail(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle",
                        lambda s, trade_date=None, days=None: _res(3, 0, 2))
    sch = scheduler.Scheduler(lambda: ["600000"])
    sch.last_run = scheduler.run_once(["600000"], trade_date="2026-12-16", timeout_sec=10)
    h = sch.health()
    assert h["last_run_phases"]["maturity"] == "partial"
    assert h["last_run_phases"]["maturity_detail"]["failed"] == 2


# ---------- idempotency: retry does not duplicate matured labels ----------
def test_label_save_idempotent(fresh_db):
    lab = {"symbol": "600000", "anchor_date": "2026-12-01", "horizon": "T+1",
           "label_status": "mature", "price_data_version": "v1", "calculation_version": "c1"}
    c1 = ps.save_multitarget_labels([dict(lab)])
    c2 = ps.save_multitarget_labels([dict(lab)])
    assert c1["inserted_count"] == 1
    assert c2["inserted_count"] == 0 and c2["reused_count"] == 1
    rows = ps.list_multitarget_labels(symbol="600000", horizon="T+1")
    assert len([r for r in rows if r.get("anchor_date") == "2026-12-01"]) == 1


# ---------- legacy compatibility ----------
def test_legacy_collection_only():
    s = scheduler._phase_summary({"collection": {"status": "complete"}})
    assert s["overall"] == "completed" and s["maturity"] == "skipped"
