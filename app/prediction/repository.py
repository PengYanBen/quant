"""预测模块独立持久化（data/prediction.db）。与主系统 stock.db 完全隔离。"""
import json
import sqlite3
import threading
import time
import uuid

from . import config

_lock = threading.RLock()
_inited = [False]


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init_db():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id TEXT PRIMARY KEY, code TEXT, asof TEXT, model TEXT, created REAL, payload TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tasks(
            id TEXT PRIMARY KEY, type TEXT, status TEXT, created REAL, updated REAL,
            error TEXT, result TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS backtests(
            id TEXT PRIMARY KEY, code TEXT, created REAL, status TEXT,
            params TEXT, metrics TEXT, error TEXT)""")
    _inited[0] = True


def _ensure():
    if not _inited[0]:
        init_db()


def new_id(prefix: str) -> str:
    return prefix + "-" + uuid.uuid4().hex[:12]


# ---------------- predictions ----------------
def save_prediction(p: dict) -> str:
    _ensure()
    pid = p.get("id") or new_id("pred")
    p["id"] = pid
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO predictions(id,code,asof,model,created,payload) "
                  "VALUES(?,?,?,?,?,?)",
                  (pid, p.get("code"), p.get("asof"), p.get("model"),
                   p.get("created") or time.time(),
                   json.dumps(p, ensure_ascii=False, default=str)))
    return pid


def list_predictions(limit: int = 50) -> list:
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT id,code,asof,model,created,payload FROM predictions "
                         "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        try:
            p = json.loads(r[5])
        except Exception:
            p = {}
        out.append({"id": r[0], "code": r[1], "asof": r[2], "model": r[3],
                    "created": r[4], "name": p.get("name"),
                    "probabilities": p.get("probabilities"),
                    "error": p.get("error")})
    return out


def get_prediction(pid: str):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT payload FROM predictions WHERE id=?", (pid,)).fetchone()
    return json.loads(r[0]) if r else None


# ---------------- tasks ----------------
def create_task(type_: str) -> str:
    _ensure()
    tid = new_id("task")
    now = time.time()
    with _lock, _conn() as c:
        c.execute("INSERT INTO tasks(id,type,status,created,updated) VALUES(?,?,?,?,?)",
                  (tid, type_, "pending", now, now))
    return tid


def update_task(tid, status=None, error=None, result=None):
    _ensure()
    now = time.time()
    with _lock, _conn() as c:
        cur = c.execute("SELECT status,error,result FROM tasks WHERE id=?", (tid,)).fetchone()
        if not cur:
            return
        st = status if status is not None else cur[0]
        er = error if error is not None else cur[1]
        res = json.dumps(result, ensure_ascii=False, default=str) if result is not None else cur[2]
        c.execute("UPDATE tasks SET status=?,updated=?,error=?,result=? WHERE id=?",
                  (st, now, er, res, tid))


def get_task(tid):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT id,type,status,created,updated,error,result FROM tasks WHERE id=?",
                      (tid,)).fetchone()
    if not r:
        return None
    result = None
    if r[6]:
        try:
            result = json.loads(r[6])
        except Exception:
            result = r[6]
    return {"id": r[0], "type": r[1], "status": r[2], "created": r[3],
            "updated": r[4], "error": r[5], "result": result}


# ---------------- backtests ----------------
def save_backtest(bid, code, status, params, metrics, error=None):
    _ensure()
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO backtests(id,code,created,status,params,metrics,error) "
                  "VALUES(?,?,?,?,?,?,?)",
                  (bid, code, time.time(), status,
                   json.dumps(params, ensure_ascii=False, default=str),
                   json.dumps(metrics, ensure_ascii=False, default=str) if metrics is not None else None,
                   error))


def list_backtests(limit: int = 50) -> list:
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT id,code,created,status,metrics FROM backtests "
                         "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        try:
            m = json.loads(r[4]) if r[4] else None
        except Exception:
            m = None
        out.append({"id": r[0], "code": r[1], "created": r[2], "status": r[3], "metrics": m})
    return out


def list_predictions_full(limit: int = 20) -> list:
    """返回完整预测 payload（供 /actuals 回填真实值使用）。"""
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT payload FROM predictions ORDER BY created DESC LIMIT ?",
                         (limit,)).fetchall()
    out = []
    for r in rows:
        try:
            out.append(json.loads(r[0]))
        except Exception:
            pass
    return out
