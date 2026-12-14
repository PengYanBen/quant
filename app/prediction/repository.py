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
    import os as _os
    try:
        _os.makedirs(_os.path.dirname(config.PREDICTION_DB_PATH) or ".", exist_ok=True)
    except Exception:
        pass
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id TEXT PRIMARY KEY, code TEXT, asof TEXT, model TEXT, created REAL, payload TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tasks(
            id TEXT PRIMARY KEY, type TEXT, status TEXT, created REAL, updated REAL,
            error TEXT, result TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS backtests(
            id TEXT PRIMARY KEY, code TEXT, created REAL, status TEXT,
            params TEXT, metrics TEXT, error TEXT)""")
        # P2-06：持久化的预测兑现记录（按 code+asof 幂等，避免重复预测污染统计）
        c.execute("""CREATE TABLE IF NOT EXISTS actuals(
            code TEXT, asof TEXT, prediction_id TEXT, actual_date TEXT,
            actual TEXT, pred_close_p50 REAL, close_abs_err REAL, close_in_80 INTEGER,
            interval_type TEXT, created REAL, updated REAL,
            PRIMARY KEY(code, asof))""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_pred_code_asof ON predictions(code, asof)")
        c.execute("""CREATE TABLE IF NOT EXISTS calibration(
            code TEXT, target TEXT, level TEXT, qhat REAL, n_calib INTEGER, updated REAL,
            PRIMARY KEY(code, target, level))""")
    _inited[0] = True


def _ensure():
    if not _inited[0]:
        init_db()


def new_id(prefix: str) -> str:
    return prefix + "-" + uuid.uuid4().hex[:12]


def _clamp_limit(limit, lo=1, hi=200):
    try:
        limit = int(limit)
    except Exception:
        return 50
    return max(lo, min(hi, limit))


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
    limit = _clamp_limit(limit)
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


def list_predictions_full(limit: int = 20) -> list:
    """返回完整预测 payload（供 /actuals 回填真实值使用）。"""
    _ensure()
    limit = _clamp_limit(limit)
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


def mark_stale_tasks():
    """P2-04：服务启动时把上次遗留的 pending/running 任务标记为 interrupted（不永久卡住）。"""
    _ensure()
    with _lock, _conn() as c:
        c.execute("UPDATE tasks SET status='interrupted', updated=? "
                  "WHERE status IN ('pending','running')", (time.time(),))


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
    limit = _clamp_limit(limit)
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


# ---------------- actuals（P2-06 持久化兑现记录）----------------
def upsert_actual(code, asof, prediction_id, actual_date, actual, pred_close_p50,
                  close_abs_err, close_in_80, interval_type="nominal_p10_p90"):
    _ensure()
    now = time.time()
    with _lock, _conn() as c:
        c.execute("""INSERT INTO actuals(code,asof,prediction_id,actual_date,actual,pred_close_p50,
                     close_abs_err,close_in_80,interval_type,created,updated)
                     VALUES(?,?,?,?,?,?,?,?,?,?,?)
                     ON CONFLICT(code,asof) DO UPDATE SET
                     prediction_id=excluded.prediction_id, actual_date=excluded.actual_date,
                     actual=excluded.actual, pred_close_p50=excluded.pred_close_p50,
                     close_abs_err=excluded.close_abs_err, close_in_80=excluded.close_in_80,
                     interval_type=excluded.interval_type, updated=excluded.updated""",
                  (code, asof, prediction_id, actual_date,
                   json.dumps(actual, ensure_ascii=False, default=str),
                   pred_close_p50, close_abs_err, int(bool(close_in_80)), interval_type,
                   now, now))


def list_actuals(limit: int = 50) -> list:
    _ensure()
    limit = _clamp_limit(limit)
    with _lock, _conn() as c:
        rows = c.execute("SELECT code,asof,prediction_id,actual_date,actual,pred_close_p50,"
                         "close_abs_err,close_in_80,interval_type,updated FROM actuals "
                         "ORDER BY asof DESC, code LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        try:
            actual = json.loads(r[4]) if r[4] else None
        except Exception:
            actual = None
        out.append({"code": r[0], "asof": r[1], "prediction_id": r[2], "actual_date": r[3],
                    "actual": actual, "pred_close_p50": r[5], "close_abs_err": r[6],
                    "close_in_80": bool(r[7]), "interval_type": r[8], "updated": r[9]})
    return out



# ---------------- calibration (P2-09 共形区间校准状态) ----------------
def upsert_calibration(code, target, level, qhat, n_calib):
    _ensure()
    with _lock, _conn() as c:
        c.execute("""INSERT INTO calibration(code,target,level,qhat,n_calib,updated)
                     VALUES(?,?,?,?,?,?)
                     ON CONFLICT(code,target,level) DO UPDATE SET
                     qhat=excluded.qhat, n_calib=excluded.n_calib, updated=excluded.updated""",
                  (str(code), str(target), str(level), float(qhat), int(n_calib), time.time()))


def get_calibration(code):
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT target, level, qhat, n_calib FROM calibration WHERE code=?",
                         (str(code),)).fetchall()
    out = {}
    for target, level, qhat, n in rows:
        out.setdefault(target, {})[level] = qhat
        out[target]["n_calib"] = n
    return out
