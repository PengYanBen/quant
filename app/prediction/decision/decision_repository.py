"""增量13 决策快照持久化（buy_decision_snapshots）。

- 增量建表（CREATE TABLE IF NOT EXISTS），不触碰旧表/旧数据。
- 每次决策都保存快照，可追溯/可复算/可比较；公式版本可区分新旧结果。
- 历史决策不被覆盖（decision_id 主键；INSERT 冲突忽略，不 UPDATE 旧记录）。
- 增量13.1 P0-03：新增 prediction_event_id / input_data_snapshot_id / feature_snapshot_id 列，
  使决策快照可追溯到「真实模型推理事件」与「输入/特征快照」；对旧库用 ALTER TABLE 安全加列（不破坏旧数据）。
"""
from __future__ import annotations

import sqlite3
import threading
import time

from .. import config as pconfig

_lock = threading.RLock()
_inited = set()

_BUY_DEC_COLS = [
    "decision_id", "symbol", "base_time", "current_price", "prediction_snapshot_id",
    "model_version", "feature_version", "horizon", "cost_version", "trading_rule_version",
    "risk_params_json", "formula_version", "calculation_trace_json",
    "buy_range_low", "buy_range_high", "max_buy_price", "recommended_buy_price",
    "primary_sell_price", "stop_price", "take_profit_price", "breakeven_price",
    "expected_net_return_p10", "expected_net_return_p50", "expected_net_return_p90",
    "expected_net_profit_p10", "expected_net_profit_p50", "expected_net_profit_p90",
    "mae", "mfe", "risk_reward_ratio", "decision_status", "block_reasons",
    "prediction_event_id", "input_data_snapshot_id", "feature_snapshot_id", "created_at",
]

# 增量13.1 P0-03 新增列（用于旧库迁移；类型 TEXT）
_ADDED_COLS = {
    "prediction_event_id": "TEXT", "input_data_snapshot_id": "TEXT", "feature_snapshot_id": "TEXT",
}


def _db_path():
    return pconfig.PREDICTION_DB_PATH


def _conn():
    c = sqlite3.connect(_db_path(), timeout=30, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _migrate_added_columns(c):
    """安全迁移：为旧库按需 ALTER TABLE ADD COLUMN（幂等，不删改旧数据）。"""
    try:
        existing = {row[1] for row in c.execute("PRAGMA table_info(buy_decision_snapshots)").fetchall()}
    except Exception:
        return
    for col, typ in _ADDED_COLS.items():
        if col not in existing:
            try:
                c.execute("ALTER TABLE buy_decision_snapshots ADD COLUMN %s %s" % (col, typ))
            except Exception:
                pass


def init_decision_tables():
    path = _db_path()
    with _lock:
        c = _conn()
        try:
            c.execute("""CREATE TABLE IF NOT EXISTS buy_decision_snapshots(
                decision_id TEXT PRIMARY KEY, symbol TEXT, base_time TEXT, current_price REAL,
                prediction_snapshot_id TEXT, model_version TEXT, feature_version TEXT, horizon TEXT,
                cost_version TEXT, trading_rule_version TEXT, risk_params_json TEXT, formula_version TEXT,
                calculation_trace_json TEXT, buy_range_low REAL, buy_range_high REAL, max_buy_price REAL,
                recommended_buy_price REAL, primary_sell_price REAL, stop_price REAL, take_profit_price REAL,
                breakeven_price REAL, expected_net_return_p10 REAL, expected_net_return_p50 REAL,
                expected_net_return_p90 REAL, expected_net_profit_p10 REAL, expected_net_profit_p50 REAL,
                expected_net_profit_p90 REAL, mae REAL, mfe REAL, risk_reward_ratio REAL,
                decision_status TEXT, block_reasons TEXT, prediction_event_id TEXT,
                input_data_snapshot_id TEXT, feature_snapshot_id TEXT, created_at REAL)""")
            _migrate_added_columns(c)
            c.execute("CREATE INDEX IF NOT EXISTS idx_bds_sym ON buy_decision_snapshots(symbol, base_time)")
            c.commit()
        finally:
            c.close()
        _inited.add(path)


def _ensure():
    if _db_path() not in _inited:
        init_decision_tables()


def save_decision(rec: dict) -> str:
    """保存一条决策快照。decision_id 主键冲突则忽略（不覆盖历史）。返回 decision_id。

    真实 DB 错误会向上抛出（由 decision_service 记录为 PERSISTENCE_FAILED，不再静默吞掉）。
    """
    _ensure()
    did = rec.get("decision_id") or ("dec-" + str(abs(hash((rec.get("symbol"), rec.get("base_time"),
                                                            rec.get("horizon"), rec.get("formula_version"),
                                                            time.time())))))
    rec = dict(rec); rec["decision_id"] = did; rec.setdefault("created_at", time.time())
    vals = [rec.get(k) for k in _BUY_DEC_COLS]
    with _lock:
        c = _conn()
        try:
            c.execute("INSERT OR IGNORE INTO buy_decision_snapshots(%s) VALUES(%s)"
                      % (",".join(_BUY_DEC_COLS), ",".join(["?"] * len(_BUY_DEC_COLS))), tuple(vals))
            c.commit()
        finally:
            c.close()
    return did


def get_decision(decision_id: str):
    _ensure()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT %s FROM buy_decision_snapshots WHERE decision_id=?"
                          % ",".join(_BUY_DEC_COLS), (decision_id,)).fetchone()
        finally:
            c.close()
    return dict(zip(_BUY_DEC_COLS, r)) if r else None


def list_decisions(symbol=None, limit=100):
    _ensure()
    with _lock:
        c = _conn()
        try:
            if symbol:
                rows = c.execute("SELECT %s FROM buy_decision_snapshots WHERE symbol=? "
                                 "ORDER BY created_at DESC LIMIT ?" % ",".join(_BUY_DEC_COLS),
                                 (str(symbol), int(limit))).fetchall()
            else:
                rows = c.execute("SELECT %s FROM buy_decision_snapshots ORDER BY created_at DESC LIMIT ?"
                                 % ",".join(_BUY_DEC_COLS), (int(limit),)).fetchall()
        finally:
            c.close()
    return [dict(zip(_BUY_DEC_COLS, r)) for r in rows]
