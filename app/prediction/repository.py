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
            error TEXT, result TEXT, progress TEXT)""")
        # P2-05：旧库增量迁移——补 tasks.progress 列（后台任务进度 JSON）
        try:
            _task_cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)").fetchall()}
            if "progress" not in _task_cols:
                c.execute("ALTER TABLE tasks ADD COLUMN progress TEXT")
        except Exception:
            pass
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
            calibration_asof TEXT, window_start TEXT, window_end TEXT,
            data_source TEXT, adjust TEXT, model_version TEXT, feature_version TEXT,
            PRIMARY KEY(code, target, level))""")
        # P2-02：对旧库做增量迁移（补齐校准可追溯元数据列，避免 SELECT * 列缺失）
        _cal_cols = ("calibration_asof", "window_start", "window_end",
                     "data_source", "adjust", "model_version", "feature_version")
        try:
            _existing = {r[1] for r in c.execute("PRAGMA table_info(calibration)").fetchall()}
            for _col in _cal_cols:
                if _col not in _existing:
                    c.execute("ALTER TABLE calibration ADD COLUMN %s TEXT" % _col)
        except Exception:
            pass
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


def update_task_progress(tid, progress):
    """P2-05：更新后台任务进度（JSON）。仅更新 progress/updated，不改 status/result。"""
    _ensure()
    now = time.time()
    try:
        blob = json.dumps(progress, ensure_ascii=False, default=str)
    except Exception:
        blob = "{}"
    with _lock, _conn() as c:
        c.execute("UPDATE tasks SET progress=?, updated=? WHERE id=?", (blob, now, tid))


def get_task(tid):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT id,type,status,created,updated,error,result,progress FROM tasks WHERE id=?",
                      (tid,)).fetchone()
    if not r:
        return None
    result = None
    if r[6]:
        try:
            result = json.loads(r[6])
        except Exception:
            result = r[6]
    progress = None
    if r[7]:
        try:
            progress = json.loads(r[7])
        except Exception:
            progress = None
    return {"id": r[0], "type": r[1], "status": r[2], "created": r[3],
            "updated": r[4], "error": r[5], "result": result, "progress": progress}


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
def upsert_calibration(code, target, level, qhat, n_calib,
                       calibration_asof=None, window_start=None, window_end=None,
                       data_source=None, adjust=None, model_version=None, feature_version=None):
    """P2-02：写入/更新某 (code,target,level) 的共形校准 qhat，并记录可追溯元数据。"""
    _ensure()
    now = time.time()
    with _lock, _conn() as c:
        c.execute("""INSERT INTO calibration(code,target,level,qhat,n_calib,updated,
                     calibration_asof,window_start,window_end,data_source,adjust,model_version,feature_version)
                     VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                     ON CONFLICT(code,target,level) DO UPDATE SET
                     qhat=excluded.qhat, n_calib=excluded.n_calib, updated=excluded.updated,
                     calibration_asof=excluded.calibration_asof, window_start=excluded.window_start,
                     window_end=excluded.window_end, data_source=excluded.data_source,
                     adjust=excluded.adjust, model_version=excluded.model_version,
                     feature_version=excluded.feature_version""",
                  (str(code), str(target), str(level), float(qhat), int(n_calib), now,
                   calibration_asof, window_start, window_end, data_source, adjust,
                   model_version, feature_version))


def _rows_to_qhat(rows):
    """rows: [(target, level, qhat, n_calib)] -> {target:{level:qhat, 'n_calib':n}}。"""
    out = {}
    for target, level, qhat, n in rows:
        out.setdefault(target, {})[level] = qhat
        out[target]["n_calib"] = n
    return out


def get_calibration(code):
    """向后兼容：仅返回 qhat 映射 {target:{level:qhat,'n_calib':n}}。"""
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT target, level, qhat, n_calib FROM calibration WHERE code=?",
                         (str(code),)).fetchall()
    return _rows_to_qhat(rows)


def get_calibration_state(code, *, model_version=None, feature_version=None,
                          max_age_days=None, min_samples=None):
    """P2-02：返回 (qhat_map, meta, ok, reason)。

    ok=False 表示该校准不可用（无记录/过期/版本不符/样本不足），调用方应退回名义 P10-P90。
    meta 含 calibration_asof / window_start / window_end / data_source / adjust /
    model_version / feature_version / n_samples / updated，便于追溯。
    """
    _ensure()
    try:
        with _lock, _conn() as c:
            rows = c.execute(
                "SELECT target, level, qhat, n_calib, updated, calibration_asof, window_start, "
                "window_end, data_source, adjust, model_version, feature_version "
                "FROM calibration WHERE code=?", (str(code),)).fetchall()
    except Exception:
        return {}, {}, False, "calibration_read_error"
    if not rows:
        return {}, {}, False, "no_calibration"
    qhat_map = _rows_to_qhat([(r[0], r[1], r[2], r[3]) for r in rows])
    n_samples = max(int(r[3] or 0) for r in rows)
    _first = rows[0]
    meta = {"code": str(code), "updated": _first[4],
            "calibration_asof": _first[5], "window_start": _first[6], "window_end": _first[7],
            "data_source": _first[8], "adjust": _first[9],
            "model_version": _first[10], "feature_version": _first[11],
            "n_samples": n_samples}
    if min_samples is not None and n_samples < int(min_samples):
        return qhat_map, meta, False, "insufficient_samples"
    if max_age_days is not None and max_age_days > 0:
        try:
            if _first[4] is not None and (time.time() - float(_first[4])) > int(max_age_days) * 86400:
                return qhat_map, meta, False, "calibration_expired"
        except Exception:
            pass
    if model_version is not None and _first[10] and str(_first[10]) != str(model_version):
        return qhat_map, meta, False, "model_version_mismatch"
    if feature_version is not None and _first[11] and str(_first[11]) != str(feature_version):
        return qhat_map, meta, False, "feature_version_mismatch"
    return qhat_map, meta, True, "ok"
