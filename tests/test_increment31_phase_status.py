"""增量31 回归测试：自动生产分阶段状态（P0）。

修复目标：此前 collector.scheduler._derive_task_status 只看 collection.status，
导致「行情采集成功、预测生产失败」仍被标记 completed，且 _already_done_today 判定
当天已完成后不再自动重试。本测试用**合成 run_cycle 结果**覆盖任务书 §三 的验收场景：
  1 采集成功/预测成功/OOS成功 → completed
  2 采集成功/模型生产失败 → failed（不再 completed）
  3 采集成功/事件持久化失败（persist_errors） → failed
  4 预测成功/标签仍 pending → 整体 completed，但 maturity 明确为 pending
  5 预测成功/OOS 阶段失败 → failed
  6 失败后重试成功 → 先 failed，重试后 completed；失败期间允许重试，成功后才算 done
  + 向后兼容（仅 collection 的旧调用）、blocked 透传、采集失败

不触真实行情、不污染生产库。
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


def _res(col="complete", prod_status=None, prod_phase=None, oos="ok",
         persist_errors=None, mat=None):
    res = {"collection": {"status": col}}
    if mat is not None:
        res["maturity"] = mat
    if prod_status is not None:
        res["production"] = {
            "status": prod_status,
            "phases": {"production": prod_phase or prod_status, "maturity": "skipped", "oos": oos},
            "persist_errors": persist_errors or [],
            "trade_date": "2026-12-15",
        }
    return res


# ---------- 纯逻辑：_phase_summary ----------
def test_1_all_success_completed():
    s = scheduler._phase_summary(_res(prod_status="complete", prod_phase="complete", oos="ok"))
    assert s["overall"] == "completed"
    assert s["collection"] == "complete" and s["production"] == "complete" and s["oos"] == "ok"


def test_2_production_failed_is_failed():
    s = scheduler._phase_summary(_res(prod_status="failed", prod_phase="failed"))
    assert s["overall"] == "failed"


def test_3_persist_errors_is_failed():
    s = scheduler._phase_summary(_res(prod_status="complete", prod_phase="complete",
                                      persist_errors=["persist boom"]))
    assert s["overall"] == "failed"
    assert s["persist_errors"] == ["persist boom"]


def test_4_labels_pending_completed_but_reported():
    s = scheduler._phase_summary(_res(prod_status="complete", prod_phase="complete",
                                      mat={"matured": 1, "pending": 5, "failed": 0}))
    assert s["overall"] == "completed"      # 生产成功，标签前向等待属正常，不应判失败
    assert s["maturity"] == "pending"       # 但必须如实报告 pending，而非假装全部成熟


def test_5_oos_failed_is_failed():
    s = scheduler._phase_summary(_res(prod_status="ok", prod_phase="complete", oos="failed"))
    assert s["overall"] == "failed"


def test_blocked_propagates():
    s = scheduler._phase_summary(_res(prod_status="blocked", prod_phase="blocked"))
    assert s["overall"] == "blocked"


def test_collection_only_backward_compatible():
    # 旧调用/单测注入仅含 collection（无 production）→ 向后兼容按 collection 判定
    s = scheduler._phase_summary({"collection": {"status": "complete"}})
    assert s["overall"] == "completed"
    assert s["production"] == "skipped"


def test_collection_failed():
    s = scheduler._phase_summary(_res(col="failed", prod_status="complete", prod_phase="complete"))
    assert s["overall"] == "failed"


# ---------- 集成：重试与阶段化「当天已完成」判定 ----------
def test_6_retry_after_production_failure(fresh_db, monkeypatch):
    seq = {"n": 0}

    def cycle(symbols, trade_date=None, days=None):
        seq["n"] += 1
        if seq["n"] == 1:
            return _res(prod_status="failed", prod_phase="failed")   # 第一次生产失败
        return _res(prod_status="complete", prod_phase="complete")   # 第二次重试成功

    monkeypatch.setattr(scheduler, "run_cycle", cycle)

    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    st1 = scheduler.get_run_status(r1["task_id"])
    assert st1["status"] == "failed"                              # 生产失败 → 任务失败，不再 completed
    assert scheduler._already_done_today("2026-12-15") is False   # → 允许当天自动重试

    r2 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    st2 = scheduler.get_run_status(r2["task_id"])
    assert st2["status"] == "completed"                           # 重试成功
    assert scheduler._already_done_today("2026-12-15") is True    # 全阶段成功后才算 done


def test_7_success_today_not_rerun(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle",
                        lambda s, trade_date=None, days=None: _res(prod_status="complete", prod_phase="complete"))
    r = scheduler.run_once(["600000"], trade_date="2026-12-16", timeout_sec=10)
    assert scheduler.get_run_status(r["task_id"])["status"] == "completed"
    assert scheduler._already_done_today("2026-12-16") is True


def test_8_health_exposes_phases(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle",
                        lambda s, trade_date=None, days=None: _res(prod_status="failed", prod_phase="failed"))
    sch = scheduler.Scheduler(lambda: ["600000"])
    # 直接驱动一次并记录 last_run，验证 health 暴露分阶段状态
    res = scheduler.run_once(["600000"], trade_date="2026-12-17", timeout_sec=10)
    sch.last_run = res
    h = sch.health()
    assert h["last_run_phases"]["production"] == "failed"
    assert h["last_run_phases"]["overall"] == "failed"
