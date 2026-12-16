"""增量12.1 P0-01 回归测试：Scheduler 并发 / 超时 / 锁生命周期 / 崩溃恢复。

原则：隔离临时 DB + 注入 run_cycle（不触真实行情、不污染生产库、不 mock 冒充真实数据）。
覆盖任务书 §6 Scheduler 8 项。
"""
import os
import sys
import time
import multiprocessing as mp

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import config as pconfig
from app.prediction import phase1_store as ps
from app.prediction import timeutil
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


def _slow_cycle(seconds, status="complete"):
    def _f(symbols, trade_date=None, days=None):
        time.sleep(seconds)
        return {"collection": {"status": status, "ok_count": len(symbols or [])}}
    return _f


def _wait_task_done(task_id, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        st = scheduler.get_run_status(task_id)
        if st and st.get("derived_state") in ("completed", "failed", "orphaned"):
            return st
        time.sleep(0.05)
    return scheduler.get_run_status(task_id)


def test_1_second_run_blocked_during_execution(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle", _slow_cycle(1.5))
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r1["status"] == "timeout" and r1.get("task_id")
    r2 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r2["status"] == "locked"                 # 任务执行期间拿不到第二把锁
    _wait_task_done(r1["task_id"])


def test_2_lock_released_after_normal_completion(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle", _slow_cycle(0.1))
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    assert r1["status"] in ("complete", "partial")   # 正常完成
    assert run_task_store.lock_held() is False       # 正常结束后锁才释放
    r2 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=10)
    assert r2["status"] in ("complete", "partial")   # 可再次获取（无僵尸锁）


def test_3_lock_retained_after_timeout(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle", _slow_cycle(1.5))
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r1["status"] == "timeout"
    assert run_task_store.lock_held() is True        # 超时后锁仍然有效
    st = scheduler.get_run_status(r1["task_id"])
    assert st["derived_state"] == "running" and st["timed_out"] == 1   # timeout != stopped
    _wait_task_done(r1["task_id"])


def test_4_timed_out_task_blocks_second_run(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle", _slow_cycle(1.5))
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r1["status"] == "timeout"
    r2 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r2["status"] == "locked"                  # 超时任务仍执行时第二次被阻止
    _wait_task_done(r1["task_id"])


def test_5_lock_released_when_background_really_exits(fresh_db, monkeypatch):
    monkeypatch.setattr(scheduler, "run_cycle", _slow_cycle(1.2))
    r1 = scheduler.run_once(["600000"], trade_date="2026-12-15", timeout_sec=1)
    assert r1["status"] == "timeout"
    assert run_task_store.lock_held() is True
    st = _wait_task_done(r1["task_id"])              # 等后台真正结束
    assert st["derived_state"] in ("completed", "failed")
    assert run_task_store.lock_held() is False       # 后台真正退出后锁释放


def test_6_orphan_lock_recovered_safely(fresh_db):
    # 模拟崩溃遗留：dead pid + running 状态 + 锁行
    dead_pid = 2000000000
    now = timeutil.now_iso()
    c = run_task_store._ac_conn()
    try:
        c.execute("INSERT OR REPLACE INTO collector_tasks(task_id,trade_date,status,pid,host,proc_start_token,"
                  "started_at,last_heartbeat,finished_at,timeout_sec,timed_out,result_json,error,updated_at) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  ("crashed", "2026-12-15", "running", dead_pid, run_task_store.host(), None,
                   now, now, None, 60, 0, None, None, time.time()))
        c.execute("INSERT OR REPLACE INTO collector_run_lock(id,task_id,acquired_at) VALUES(1,?,?)",
                  ("crashed", now))
    finally:
        c.close()
    assert run_task_store.lock_held() is False       # dead pid → 判定为不活跃
    rec = run_task_store.recover_orphans()
    assert rec["count"] >= 1                          # 遗留锁被安全恢复
    assert run_task_store.get_task("crashed")["status"] == "orphaned"
    acq = run_task_store.acquire("fresh", "2026-12-15", 60)
    assert acq["acquired"] is True                    # 恢复后可正常获取


def _mp_child_acquire(q, db_path, task_id):
    from app.prediction import config as pc
    from app.prediction.collector import run_task_store as rts
    from app.prediction import timeutil as tu
    pc.PREDICTION_DB_PATH = db_path
    rts._inited.discard(db_path)
    res = rts.acquire(task_id, "2026-12-15", 60, stale_after=120, now_iso=tu.now_iso())
    q.put(bool(res.get("acquired")))
    if res.get("acquired"):
        rts.finish(task_id, "completed", tu.now_iso())


def test_7_two_processes_not_concurrent(fresh_db):
    db = pconfig.PREDICTION_DB_PATH
    acq = run_task_store.acquire("P", "2026-12-15", 60, stale_after=120, now_iso=timeutil.now_iso())
    assert acq["acquired"] is True
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_mp_child_acquire, args=(q, db, "C1"))
    p.start()
    p.join(20)
    assert q.get(timeout=5) is False                  # 独立进程被阻塞（不能并发运行）
    run_task_store.finish("P", "completed", timeutil.now_iso())
    q2 = ctx.Queue()
    p2 = ctx.Process(target=_mp_child_acquire, args=(q2, db, "C2"))
    p2.start()
    p2.join(20)
    assert q2.get(timeout=5) is True                  # 释放后独立进程可获取


def test_8_stop_does_not_falsely_report_terminated(fresh_db):
    acq = run_task_store.acquire("runX", "2026-12-15", 60, stale_after=120, now_iso=timeutil.now_iso())
    assert acq["acquired"] is True
    s = scheduler.Scheduler(lambda: [])
    res = s.stop()                                    # 无 loop 线程，但仍有活跃后台任务
    assert res["all_stopped"] is False
    assert "runX" in res["active_run_tasks"]
    run_task_store.finish("runX", "completed", timeutil.now_iso())
    res2 = s.stop()
    assert res2["all_stopped"] is True
