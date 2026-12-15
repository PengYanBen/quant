"""多周期预测持久化（复用同一 prediction.db，增量建表，不破坏旧表）。

审查整改（多周期 round）：
- P1-06：兑现区分“可重试”与“终态”，临时缺数据不再被永久排除；save_outcome 允许可重试行被后续覆盖（终态 settled 不被覆盖）。
- P1-07：mh_outcomes 保存 prediction_mode / is_strict_backtest / model_name / model_version / prob_up/down/flat，评估可按模式隔离并从已存概率算 Brier。
- P1-05：新增 get_predictions_by_run_id，供幂等复用分支重建完整结果。
- P2-06：mh_predictions 唯一键加入 data_fingerprint（数据/版本维度），旧快照保留、新版本形成新快照。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from . import config

_lock = threading.RLock()
_inited = [False]

TERMINAL_OUTCOME = ("settled", "delisted_final", "cancelled")
_RETRYABLE = ("retryable_no_data", "retryable_missing_bar", "pending_data")


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _cols(c, table):
    try:
        return {r[1] for r in c.execute("PRAGMA table_info(%s)" % table).fetchall()}
    except Exception:
        return set()


def init_mh_tables():
    import os as _os
    try:
        _os.makedirs(_os.path.dirname(config.PREDICTION_DB_PATH) or ".", exist_ok=True)
    except Exception:
        pass
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS mh_runs(
            run_id TEXT PRIMARY KEY, run_key TEXT, base_date TEXT, prediction_mode TEXT,
            horizons TEXT, symbols TEXT, status TEXT, is_strict_backtest INTEGER,
            data_cutoff TEXT, started_at REAL, completed_at REAL, error_message TEXT)""")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_mh_run_key ON mh_runs(run_key)")
        c.execute("""CREATE TABLE IF NOT EXISTS mh_predictions(
            prediction_id TEXT PRIMARY KEY, run_id TEXT, symbol TEXT, name TEXT,
            base_date TEXT, horizon TEXT, trading_days INTEGER, target_date TEXT,
            model_name TEXT, model_version TEXT, data_fingerprint TEXT,
            expected_return REAL, predicted_target_price REAL,
            ret_lower REAL, ret_upper REAL, price_lower REAL, price_upper REAL,
            prob_up REAL, prob_down REAL, prob_flat REAL, confidence_score REAL,
            expected_mfe REAL, expected_mae REAL, risk_reward_ratio REAL,
            model_status TEXT, calibration_status TEXT, calibration_applied INTEGER,
            is_strict_backtest INTEGER, prediction_mode TEXT, data_vintage_status TEXT,
            training_cutoff_date TEXT, payload TEXT, created REAL,
            UNIQUE(symbol, base_date, horizon, prediction_mode, data_fingerprint))""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mh_pred_sym ON mh_predictions(symbol, base_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mh_pred_hz ON mh_predictions(horizon)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mh_pred_created ON mh_predictions(created)")
        c.execute("""CREATE TABLE IF NOT EXISTS mh_outcomes(
            prediction_id TEXT PRIMARY KEY, run_id TEXT, symbol TEXT, horizon TEXT,
            base_date TEXT, target_date TEXT, actual_target_date TEXT, actual_close REAL,
            actual_return REAL, pred_return REAL, pred_error REAL, direction_correct INTEGER,
            actual_mfe REAL, actual_mae REAL, outcome_status TEXT, data_source TEXT,
            settled_at REAL, prediction_mode TEXT, is_strict_backtest INTEGER,
            model_name TEXT, model_version TEXT, prob_up REAL, prob_down REAL, prob_flat REAL)""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mh_out_status ON mh_outcomes(outcome_status, horizon)")
        c.execute("""CREATE TABLE IF NOT EXISTS mh_training(
            horizon TEXT, model_name TEXT, model_version TEXT, training_cutoff_date TEXT,
            sample_count INTEGER, feature_version TEXT, label_version TEXT, model_status TEXT,
            error_message TEXT, validation_metrics TEXT, created REAL,
            PRIMARY KEY(horizon, model_name, model_version, training_cutoff_date))""")
        # 增量迁移既有库（旧表结构补齐新列）
        try:
            pc = _cols(c, "mh_predictions")
            if pc and "data_fingerprint" not in pc:
                c.execute("ALTER TABLE mh_predictions ADD COLUMN data_fingerprint TEXT")
            oc = _cols(c, "mh_outcomes")
            for col, typ in (("prediction_mode", "TEXT"), ("is_strict_backtest", "INTEGER"),
                             ("model_name", "TEXT"), ("model_version", "TEXT"),
                             ("prob_up", "REAL"), ("prob_down", "REAL"), ("prob_flat", "REAL")):
                if oc and col not in oc:
                    c.execute("ALTER TABLE mh_outcomes ADD COLUMN %s %s" % (col, typ))
        except Exception:
            pass
    _inited[0] = True


def _ensure():
    if not _inited[0]:
        init_mh_tables()


def new_id(prefix: str) -> str:
    return prefix + "-" + uuid.uuid4().hex[:12]


# ---------------- runs ----------------
def find_run(run_key: str):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT run_id,status FROM mh_runs WHERE run_key=?", (run_key,)).fetchone()
    return {"run_id": r[0], "status": r[1]} if r else None


def save_run(run: dict) -> str:
    _ensure()
    rid = run.get("run_id") or new_id("mhrun")
    run["run_id"] = rid
    with _lock, _conn() as c:
        try:
            c.execute("""INSERT INTO mh_runs(run_id,run_key,base_date,prediction_mode,horizons,
                symbols,status,is_strict_backtest,data_cutoff,started_at,completed_at,error_message)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (rid, run.get("run_key"), run.get("base_date"), run.get("prediction_mode"),
                       json.dumps(run.get("horizons"), ensure_ascii=False),
                       json.dumps(run.get("symbols"), ensure_ascii=False),
                       run.get("status"), int(bool(run.get("is_strict_backtest"))),
                       run.get("data_cutoff"), run.get("started_at"),
                       run.get("completed_at"), run.get("error_message")))
        except sqlite3.IntegrityError:
            # 并发下 run_key 冲突：复用已存在 run
            r = c.execute("SELECT run_id FROM mh_runs WHERE run_key=?", (run.get("run_key"),)).fetchone()
            if r:
                return r[0]
    return rid


def finish_run(run_id, status, completed_at=None, error_message=None, data_cutoff=None,
               is_strict_backtest=None):
    _ensure()
    with _lock, _conn() as c:
        if is_strict_backtest is None:
            c.execute("UPDATE mh_runs SET status=?, completed_at=?, error_message=?, "
                      "data_cutoff=COALESCE(?,data_cutoff) WHERE run_id=?",
                      (status, completed_at or time.time(), error_message, data_cutoff, run_id))
        else:
            c.execute("UPDATE mh_runs SET status=?, completed_at=?, error_message=?, "
                      "data_cutoff=COALESCE(?,data_cutoff), is_strict_backtest=? WHERE run_id=?",
                      (status, completed_at or time.time(), error_message, data_cutoff,
                       int(bool(is_strict_backtest)), run_id))


# ---------------- predictions ----------------
def save_prediction(p: dict) -> str:
    """保存预测快照；同 (symbol,base_date,horizon,mode,data_fingerprint) 已存在则不覆盖。"""
    _ensure()
    pid = p.get("prediction_id") or new_id("mhpred")
    p["prediction_id"] = pid
    with _lock, _conn() as c:
        c.execute("""INSERT OR IGNORE INTO mh_predictions(
            prediction_id,run_id,symbol,name,base_date,horizon,trading_days,target_date,
            model_name,model_version,data_fingerprint,
            expected_return,predicted_target_price,ret_lower,ret_upper,price_lower,price_upper,
            prob_up,prob_down,prob_flat,confidence_score,expected_mfe,expected_mae,risk_reward_ratio,
            model_status,calibration_status,calibration_applied,is_strict_backtest,prediction_mode,
            data_vintage_status,training_cutoff_date,payload,created)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (pid, p.get("run_id"), p.get("symbol"), p.get("name"), p.get("base_date"),
                   p.get("horizon"), p.get("trading_days"), p.get("target_date"),
                   p.get("model_name"), p.get("model_version"), p.get("data_fingerprint") or "",
                   p.get("expected_return"), p.get("predicted_target_price"),
                   p.get("ret_lower"), p.get("ret_upper"), p.get("price_lower"), p.get("price_upper"),
                   p.get("prob_up"), p.get("prob_down"), p.get("prob_flat"),
                   p.get("confidence_score"), p.get("expected_mfe"), p.get("expected_mae"),
                   p.get("risk_reward_ratio"), p.get("model_status"),
                   p.get("calibration_status"), int(bool(p.get("calibration_applied"))),
                   int(bool(p.get("is_strict_backtest"))), p.get("prediction_mode"),
                   p.get("data_vintage_status"), p.get("training_cutoff_date"),
                   json.dumps(p.get("payload", p), ensure_ascii=False, default=str),
                   p.get("created") or time.time()))
    return pid


def get_predictions_by_run_id(run_id) -> list:
    """P1-05：按 run_id 读取全部预测快照（含 payload），供幂等复用重建结果。"""
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT symbol,name,base_date,horizon,payload FROM mh_predictions "
                         "WHERE run_id=? ORDER BY symbol,horizon", (run_id,)).fetchall()
    out = []
    for symbol, name, base_date, horizon, payload in rows:
        try:
            pl = json.loads(payload) if payload else {}
        except Exception:
            pl = {}
        out.append({"symbol": symbol, "name": name, "base_date": base_date,
                    "horizon": horizon, "payload": pl})
    return out


def _clamp(limit, lo=1, hi=500):
    try:
        limit = int(limit)
    except Exception:
        return 50
    return max(lo, min(hi, limit))


def list_mh_predictions(symbol=None, horizon=None, base_date=None, mode=None,
                        start_date=None, end_date=None, page=1, page_size=50) -> dict:
    _ensure()
    if horizon:  # 查询串里 "T+5" 会被解码成 "T 5"，此处归一化
        horizon = str(horizon).replace(" ", "+").upper()
    page_size = _clamp(page_size)
    try:
        page = max(1, int(page))
    except Exception:
        page = 1
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon))
    if base_date:
        where.append("base_date=?"); args.append(str(base_date))
    if mode:
        where.append("prediction_mode=?"); args.append(str(mode))
    if start_date:
        where.append("base_date>=?"); args.append(str(start_date))
    if end_date:
        where.append("base_date<=?"); args.append(str(end_date))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM mh_predictions" + wsql, args).fetchone()[0]
        rows = c.execute(
            "SELECT prediction_id,symbol,name,base_date,horizon,target_date,expected_return,"
            "predicted_target_price,ret_lower,ret_upper,prob_up,prob_down,prob_flat,"
            "confidence_score,model_status,calibration_status,is_strict_backtest,prediction_mode,created "
            "FROM mh_predictions" + wsql + " ORDER BY created DESC, symbol LIMIT ? OFFSET ?",
            args + [page_size, (page - 1) * page_size]).fetchall()
    cols = ["prediction_id", "symbol", "name", "base_date", "horizon", "target_date",
            "expected_return", "predicted_target_price", "ret_lower", "ret_upper",
            "prob_up", "prob_down", "prob_flat", "confidence_score", "model_status",
            "calibration_status", "is_strict_backtest", "prediction_mode", "created"]
    items = []
    for r in rows:
        d = dict(zip(cols, r)); d["is_strict_backtest"] = bool(d["is_strict_backtest"]); items.append(d)
    return {"page": page, "page_size": page_size, "total": int(total), "items": items}


# ---------------- outcomes ----------------
def save_outcome(o: dict) -> None:
    """幂等 upsert：可重试状态可被后续覆盖为 settled；终态（settled 等）不被覆盖。"""
    _ensure()
    cols = ("prediction_id,run_id,symbol,horizon,base_date,target_date,actual_target_date,"
            "actual_close,actual_return,pred_return,pred_error,direction_correct,"
            "actual_mfe,actual_mae,outcome_status,data_source,settled_at,"
            "prediction_mode,is_strict_backtest,model_name,model_version,prob_up,prob_down,prob_flat")
    upd = ("actual_target_date=excluded.actual_target_date,actual_close=excluded.actual_close,"
           "actual_return=excluded.actual_return,pred_return=excluded.pred_return,"
           "pred_error=excluded.pred_error,direction_correct=excluded.direction_correct,"
           "actual_mfe=excluded.actual_mfe,actual_mae=excluded.actual_mae,"
           "outcome_status=excluded.outcome_status,data_source=excluded.data_source,"
           "settled_at=excluded.settled_at,prediction_mode=excluded.prediction_mode,"
           "is_strict_backtest=excluded.is_strict_backtest,model_name=excluded.model_name,"
           "model_version=excluded.model_version,prob_up=excluded.prob_up,"
           "prob_down=excluded.prob_down,prob_flat=excluded.prob_flat")
    dc = o.get("direction_correct")
    vals = (o.get("prediction_id"), o.get("run_id"), o.get("symbol"), o.get("horizon"),
            o.get("base_date"), o.get("target_date"), o.get("actual_target_date"),
            o.get("actual_close"), o.get("actual_return"), o.get("pred_return"),
            o.get("pred_error"), (None if dc is None else int(bool(dc))),
            o.get("actual_mfe"), o.get("actual_mae"), o.get("outcome_status"),
            o.get("data_source"), o.get("settled_at") or time.time(),
            o.get("prediction_mode"),
            (None if o.get("is_strict_backtest") is None else int(bool(o.get("is_strict_backtest")))),
            o.get("model_name"), o.get("model_version"),
            o.get("prob_up"), o.get("prob_down"), o.get("prob_flat"))
    with _lock, _conn() as c:
        c.execute("INSERT INTO mh_outcomes(%s) VALUES(%s) "
                  "ON CONFLICT(prediction_id) DO UPDATE SET %s "
                  "WHERE mh_outcomes.outcome_status NOT IN ('settled','delisted_final','cancelled')"
                  % (cols, ",".join(["?"] * len(vals)), upd), vals)


def list_pending_predictions(limit=200) -> list:
    """P1-06：待结算 = 无 outcome，或 outcome 处于可重试状态（非终态）。"""
    _ensure()
    limit = _clamp(limit, hi=2000)
    with _lock, _conn() as c:
        rows = c.execute(
            "SELECT p.prediction_id,p.run_id,p.symbol,p.name,p.horizon,p.base_date,p.target_date,"
            "p.expected_return,p.ret_lower,p.ret_upper,p.predicted_target_price,"
            "p.prediction_mode,p.is_strict_backtest,p.model_name,p.model_version,"
            "p.prob_up,p.prob_down,p.prob_flat "
            "FROM mh_predictions p LEFT JOIN mh_outcomes o ON p.prediction_id=o.prediction_id "
            "WHERE o.prediction_id IS NULL OR o.outcome_status NOT IN ('settled','delisted_final','cancelled') "
            "ORDER BY p.base_date LIMIT ?", (limit,)).fetchall()
    cols = ["prediction_id", "run_id", "symbol", "name", "horizon", "base_date", "target_date",
            "expected_return", "ret_lower", "ret_upper", "predicted_target_price",
            "prediction_mode", "is_strict_backtest", "model_name", "model_version",
            "prob_up", "prob_down", "prob_flat"]
    out = []
    for r in rows:
        d = dict(zip(cols, r)); d["is_strict_backtest"] = (None if d["is_strict_backtest"] is None
                                                           else bool(d["is_strict_backtest"])); out.append(d)
    return out


def list_outcomes(symbol=None, horizon=None, status=None, mode=None,
                  start_date=None, end_date=None, limit=200) -> list:
    _ensure()
    if horizon:
        horizon = str(horizon).replace(" ", "+").upper()
    limit = _clamp(limit, hi=2000)
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon))
    if status:
        where.append("outcome_status=?"); args.append(str(status))
    if mode:
        where.append("prediction_mode=?"); args.append(str(mode))
    if start_date:
        where.append("base_date>=?"); args.append(str(start_date))
    if end_date:
        where.append("base_date<=?"); args.append(str(end_date))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute(
            "SELECT prediction_id,symbol,horizon,base_date,target_date,actual_target_date,"
            "actual_close,actual_return,pred_return,pred_error,direction_correct,"
            "actual_mfe,actual_mae,outcome_status,data_source,settled_at,prediction_mode,"
            "is_strict_backtest,model_name,model_version,prob_up,prob_down,prob_flat "
            "FROM mh_outcomes" + wsql + " ORDER BY base_date DESC LIMIT ?", args + [limit]).fetchall()
    cols = ["prediction_id", "symbol", "horizon", "base_date", "target_date", "actual_target_date",
            "actual_close", "actual_return", "pred_return", "pred_error", "direction_correct",
            "actual_mfe", "actual_mae", "outcome_status", "data_source", "settled_at",
            "prediction_mode", "is_strict_backtest", "model_name", "model_version",
            "prob_up", "prob_down", "prob_flat"]
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        d["direction_correct"] = (None if d["direction_correct"] is None else bool(d["direction_correct"]))
        d["is_strict_backtest"] = (None if d["is_strict_backtest"] is None else bool(d["is_strict_backtest"]))
        out.append(d)
    return out


def save_training(rec: dict) -> None:
    _ensure()
    with _lock, _conn() as c:
        c.execute("""INSERT OR REPLACE INTO mh_training(horizon,model_name,model_version,
            training_cutoff_date,sample_count,feature_version,label_version,model_status,
            error_message,validation_metrics,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                  (rec.get("horizon"), rec.get("model_name"), rec.get("model_version"),
                   rec.get("training_cutoff_date"), rec.get("sample_count"),
                   rec.get("feature_version"), rec.get("label_version"), rec.get("model_status"),
                   rec.get("error_message"),
                   json.dumps(rec.get("validation_metrics"), ensure_ascii=False, default=str),
                   rec.get("created") or time.time()))
