"""增量12.1 P0-01：SQLite 持久化任务锁 / 任务注册表（跨进程安全，绑定真实任务生命周期）。

背景（已发现缺陷）：
- 旧实现用「文件锁 + finally 无条件删除」：`thread.join(timeout)` 超时后后台线程仍在跑，
  但锁已被释放 → 第二个任务可并发执行。Python 无法杀死线程，超时 ≠ 线程停止。

本模块解决：
- 锁与**真实任务生命周期**绑定：任务真正结束时（worker 线程 finally）才释放锁；
- 运行锁/任务记录持久化在 SQLite（与预测库共库），跨进程安全（BEGIN IMMEDIATE 串行化写）；
- 记录 task_id / 状态 / pid / host / 进程启动令牌 / 开始时间 / 最后心跳；
- 提供真实运行状态查询 `get_status(task_id)`（区分 running / completed / failed / timeout / orphaned）；
- 进程重启后区分：正常完成 / 失败 / 超时仍运行 / 崩溃遗留（orphaned）；安全恢复不误删活跃锁；
- 不依赖 threading.Lock（多应用进程下无效）。
"""
from __future__ import annotations

import os
import socket
import sqlite3
import threading
import time

from .. import config
from .. import timeutil

_init_lock = threading.RLock()
_inited = set()  # 按 DB 路径缓存初始化（测试会用不同 tmp 路径）

_TASK_COLS = ["task_id", "trade_date", "status", "pid", "host", "proc_start_token",
              "started_at", "last_heartbeat", "finished_at", "timeout_sec", "timed_out",
              "result_json", "error", "updated_at"]

_ACTIVE_STATUSES = ("running", "timeout", "timeout_running")


def _db_path():
    return config.PREDICTION_DB_PATH


def _ensure():
    path = _db_path()
    if path in _inited:
        return
    with _init_lock:
        if path in _inited:
            return
        d = os.path.dirname(os.path.abspath(path))
        if d:
            try:
                os.makedirs(d, exist_ok=True)
            except Exception:
                pass
        c = sqlite3.connect(path, timeout=30)
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS collector_tasks("
                      "task_id TEXT PRIMARY KEY, trade_date TEXT, status TEXT, pid INTEGER, host TEXT, "
                      "proc_start_token TEXT, started_at TEXT, last_heartbeat TEXT, finished_at TEXT, "
                      "timeout_sec INTEGER, timed_out INTEGER DEFAULT 0, result_json TEXT, error TEXT, "
                      "updated_at REAL)")
            c.execute("CREATE TABLE IF NOT EXISTS collector_run_lock("
                      "id INTEGER PRIMARY KEY CHECK(id=1), task_id TEXT, acquired_at TEXT)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ac_conn():
    """autocommit 连接（显式 BEGIN IMMEDIATE 控制跨进程写锁）。"""
    c = sqlite3.connect(_db_path(), timeout=30, isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=30000")
    return c


# ---------------- 进程 / 主机标识 ----------------
def host() -> str:
    try:
        return socket.gethostname()
    except Exception:  # pragma: no cover
        return "unknown"


def proc_start_token(pid):
    """读取 /proc/<pid>/stat 的 starttime（第 22 字段），用于识别 pid 复用；不可用返回 None。"""
    try:
        with open("/proc/%d/stat" % int(pid), "r") as f:
            data = f.read()
        rest = data.rsplit(")", 1)[1].split()
        # rest[0]=state(field3) ... starttime = field22 → rest[19]
        return rest[19]
    except Exception:
        return None


def pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 存在但非本进程，仍视为存活
    except Exception:
        return False


def default_stale_sec() -> int:
    return int(getattr(config, "COLLECTOR_LOCK_STALE_SEC", 120))


def default_heartbeat_sec() -> int:
    return int(getattr(config, "COLLECTOR_HEARTBEAT_SEC", 5))


def _task_is_active(trow, stale_after, this_host) -> bool:
    """判断一条任务记录是否**真实活跃**（用于安全恢复，避免误删活跃锁）。"""
    status = trow.get("status")
    if status not in _ACTIVE_STATUSES:
        return False
    t_host = trow.get("host")
    pid = trow.get("pid")
    tok = trow.get("proc_start_token")
    if t_host == this_host and pid:
        if not pid_alive(pid):
            return False
        cur = proc_start_token(pid)
        if tok and cur and str(tok) != str(cur):
            return False  # pid 被复用 → 原进程已死
        return True
    # 跨机 / 未知 pid：用带时区心跳租约判断新鲜度
    hb = timeutil.to_aware(trow.get("last_heartbeat"))
    now = timeutil.to_aware(timeutil.now_iso())
    if hb is None or now is None:
        return False
    try:
        age = (now - hb).total_seconds()
    except Exception:  # pragma: no cover
        return False
    return age <= float(stale_after)


def _row_to_task(r):
    return dict(zip(_TASK_COLS, r)) if r else None


# ---------------- 获取 / 心跳 / 结束 ----------------
def acquire(task_id, trade_date, timeout_sec, stale_after=None, now_iso=None,
            host_id=None, pid=None, token=None):
    """尝试获取运行锁并登记任务。跨进程原子（BEGIN IMMEDIATE）。"""
    _ensure()
    stale_after = default_stale_sec() if stale_after is None else int(stale_after)
    now_iso = now_iso or timeutil.now_iso()
    this_host = host_id or host()
    pid = os.getpid() if pid is None else int(pid)
    token = proc_start_token(pid) if token is None else token
    c = _ac_conn()
    try:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT task_id FROM collector_run_lock WHERE id=1").fetchone()
        reclaimed = None
        if row and row[0]:
            cur = row[0]
            t = c.execute("SELECT %s FROM collector_tasks WHERE task_id=?" % ",".join(_TASK_COLS),
                          (cur,)).fetchone()
            trow = _row_to_task(t)
            if trow and _task_is_active(trow, stale_after, this_host):
                c.execute("COMMIT")
                return {"acquired": False, "task_id": cur, "reason": "active_task_running"}
            if trow:
                # 陈旧/崩溃遗留 → 标记 orphaned 后回收
                c.execute("UPDATE collector_tasks SET status='orphaned', updated_at=? "
                          "WHERE task_id=? AND status IN ('running','timeout','timeout_running')",
                          (time.time(), cur))
                reclaimed = cur
            # trow 为 None：锁指向已不存在的任务 → 直接回收
        c.execute("INSERT OR REPLACE INTO collector_tasks(%s) VALUES(%s)"
                  % (",".join(_TASK_COLS), ",".join(["?"] * len(_TASK_COLS))),
                  (task_id, str(trade_date), "running", int(pid), this_host, token,
                   now_iso, now_iso, None, int(timeout_sec), 0, None, None, time.time()))
        c.execute("INSERT OR REPLACE INTO collector_run_lock(id,task_id,acquired_at) VALUES(1,?,?)",
                  (task_id, now_iso))
        c.execute("COMMIT")
        return {"acquired": True, "task_id": task_id, "reclaimed_task_id": reclaimed}
    except Exception as e:  # noqa
        try:
            c.execute("ROLLBACK")
        except Exception:
            pass
        return {"acquired": False, "task_id": task_id, "reason": "acquire_error:%s" % e}
    finally:
        c.close()


def heartbeat(task_id, now_iso=None):
    """更新任务最后心跳（仅活跃任务）。"""
    _ensure()
    now_iso = now_iso or timeutil.now_iso()
    c = _ac_conn()
    try:
        c.execute("UPDATE collector_tasks SET last_heartbeat=?, updated_at=? "
                  "WHERE task_id=? AND status IN ('running','timeout','timeout_running')",
                  (now_iso, time.time(), task_id))
    finally:
        c.close()


def set_timed_out(task_id):
    _ensure()
    c = _ac_conn()
    try:
        c.execute("UPDATE collector_tasks SET timed_out=1, updated_at=? WHERE task_id=?",
                  (time.time(), task_id))
    finally:
        c.close()


def finish(task_id, status, now_iso=None, result_json=None, error=None):
    """任务真正结束：写终态并**仅当本任务仍是锁持有者**时释放锁（不误删他人锁）。"""
    _ensure()
    now_iso = now_iso or timeutil.now_iso()
    c = _ac_conn()
    try:
        c.execute("BEGIN IMMEDIATE")
        c.execute("UPDATE collector_tasks SET status=?, finished_at=?, result_json=?, error=?, updated_at=? "
                  "WHERE task_id=?", (status, now_iso, result_json, error, time.time(), task_id))
        c.execute("DELETE FROM collector_run_lock WHERE id=1 AND task_id=?", (task_id,))
        c.execute("COMMIT")
    except Exception:  # noqa
        try:
            c.execute("ROLLBACK")
        except Exception:
            pass
    finally:
        c.close()


# ---------------- 查询 ----------------
def get_task(task_id):
    _ensure()
    c = _ac_conn()
    try:
        r = c.execute("SELECT %s FROM collector_tasks WHERE task_id=?" % ",".join(_TASK_COLS),
                      (task_id,)).fetchone()
    finally:
        c.close()
    return _row_to_task(r)


def get_status(task_id, stale_after=None):
    """真实运行状态查询：区分 running / completed / failed / orphaned / timeout。"""
    t = get_task(task_id)
    if not t:
        return None
    stale_after = default_stale_sec() if stale_after is None else int(stale_after)
    this_host = host()
    active = _task_is_active(t, stale_after, this_host)
    derived = t["status"]
    if t["status"] in _ACTIVE_STATUSES:
        derived = "running" if active else "orphaned"
    d = dict(t)
    d["derived_state"] = derived
    d["thread_active"] = bool(active)
    d["timed_out"] = int(t.get("timed_out") or 0)
    return d


def active_tasks(host_id=None, stale_after=None):
    """当前真实活跃的任务列表（用于 stop() 诚实汇报 / 健康检查）。"""
    _ensure()
    stale_after = default_stale_sec() if stale_after is None else int(stale_after)
    this_host = host_id or host()
    c = _ac_conn()
    try:
        rows = c.execute("SELECT %s FROM collector_tasks WHERE status IN "
                         "('running','timeout','timeout_running')" % ",".join(_TASK_COLS)).fetchall()
    finally:
        c.close()
    out = []
    for r in rows:
        t = _row_to_task(r)
        if _task_is_active(t, stale_after, this_host):
            out.append(t)
    return out


def lock_held() -> bool:
    """锁是否被某活跃任务持有。"""
    _ensure()
    c = _ac_conn()
    try:
        row = c.execute("SELECT task_id FROM collector_run_lock WHERE id=1").fetchone()
    finally:
        c.close()
    if not row or not row[0]:
        return False
    t = get_task(row[0])
    if not t:
        return False
    return _task_is_active(t, default_stale_sec(), host())


def recover_orphans(stale_after=None, now_iso=None):
    """进程重启安全恢复：把崩溃遗留（非活跃）running 任务标记 orphaned，清理指向非活跃任务的锁。"""
    _ensure()
    stale_after = default_stale_sec() if stale_after is None else int(stale_after)
    this_host = host()
    recovered = []
    c = _ac_conn()
    try:
        c.execute("BEGIN IMMEDIATE")
        rows = c.execute("SELECT %s FROM collector_tasks WHERE status IN "
                         "('running','timeout','timeout_running')" % ",".join(_TASK_COLS)).fetchall()
        for r in rows:
            t = _row_to_task(r)
            if not _task_is_active(t, stale_after, this_host):
                c.execute("UPDATE collector_tasks SET status='orphaned', updated_at=? WHERE task_id=?",
                          (time.time(), t["task_id"]))
                recovered.append(t["task_id"])
        lock = c.execute("SELECT task_id FROM collector_run_lock WHERE id=1").fetchone()
        if lock and lock[0]:
            lt = get_task(lock[0])
            if (lt is None) or (not _task_is_active(lt, stale_after, this_host)):
                c.execute("DELETE FROM collector_run_lock WHERE id=1 AND task_id=?", (lock[0],))
                if lock[0] not in recovered:
                    recovered.append(lock[0])
        c.execute("COMMIT")
    except Exception:  # noqa
        try:
            c.execute("ROLLBACK")
        except Exception:
            pass
    finally:
        c.close()
    return {"recovered": recovered, "count": len(recovered)}


def list_tasks(trade_date=None, limit=50):
    """按 started_at 倒序列出任务（可按 trade_date 过滤）。用于阶段化完成判定/健康检查。"""
    _ensure()
    c = _ac_conn()
    try:
        if trade_date is not None:
            rows = c.execute("SELECT %s FROM collector_tasks WHERE trade_date=? "
                             "ORDER BY updated_at DESC LIMIT ?"
                             % ",".join(_TASK_COLS), (str(trade_date), int(limit))).fetchall()
        else:
            rows = c.execute("SELECT %s FROM collector_tasks ORDER BY started_at DESC LIMIT ?"
                             % ",".join(_TASK_COLS), (int(limit),)).fetchall()
    finally:
        c.close()
    return [_row_to_task(r) for r in rows]
