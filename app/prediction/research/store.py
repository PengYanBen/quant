"""Increment 16 — 研究结果隔离存储（独立 research.db）。

与正式 prediction.db（predictions/actuals/calibration/events/OOS）**完全隔离**：
本库只存 RESEARCH / HISTORICAL_REPLAY 研究产物，带 run_id / sample_id / strategy_version /
algorithm_version / data_snapshot_id / cost_version，绝不写入 production events / STRICT_PRODUCTION /
OOS / ELIGIBLE。
"""
from __future__ import annotations

import json
import os
import sqlite3
import time

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_DB = os.path.join(_BASE, "data", "research.db")


def connect(db_path: str | None = None) -> sqlite3.Connection:
    p = db_path or DEFAULT_DB
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    return con


def init_db(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS research_runs(
            run_id TEXT PRIMARY KEY,
            created_at REAL,
            schema_version TEXT,
            strategy_version TEXT,
            algorithm_versions TEXT,
            data_snapshot_id TEXT,
            cost_version TEXT,
            universe TEXT,
            horizons TEXT,
            models TEXT,
            mc_sims INTEGER,
            status TEXT,
            summary_json TEXT
        );
        CREATE TABLE IF NOT EXISTS research_trades(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            sample_id TEXT,
            strategy TEXT,
            model TEXT,
            algorithm_version TEXT,
            strategy_version TEXT,
            cost_version TEXT,
            data_snapshot_id TEXT,
            code TEXT,
            prediction_date TEXT,
            horizon INTEGER,
            cash_scenario REAL,
            status TEXT,
            exit_reason TEXT,
            entry_date TEXT,
            entry_price REAL,
            exit_date TEXT,
            exit_price REAL,
            shares INTEGER,
            net_return REAL,
            net_pnl REAL,
            hold_days INTEGER,
            tags TEXT
        );
        """
    )
    con.commit()


def save_run(con, run_meta: dict, trades: list[dict]) -> None:
    init_db(con)
    con.execute(
        "INSERT OR REPLACE INTO research_runs(run_id,created_at,schema_version,strategy_version,"
        "algorithm_versions,data_snapshot_id,cost_version,universe,horizons,models,mc_sims,status,summary_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_meta["run_id"], time.time(), run_meta.get("schema_version"), run_meta.get("strategy_version"),
         json.dumps(run_meta.get("algorithm_versions"), ensure_ascii=False),
         run_meta.get("data_snapshot_id"), run_meta.get("cost_version"),
         json.dumps(run_meta.get("universe"), ensure_ascii=False),
         json.dumps(run_meta.get("horizons")), json.dumps(run_meta.get("models")),
         run_meta.get("mc_sims"), run_meta.get("status", "done"),
         json.dumps(run_meta.get("summary"), ensure_ascii=False)),
    )
    rows = []
    for t in trades:
        rows.append((run_meta["run_id"], t.get("sample_id"), t.get("strategy"), t.get("model"),
                     t.get("algorithm_version"), run_meta.get("strategy_version"), run_meta.get("cost_version"),
                     run_meta.get("data_snapshot_id"), t.get("code"), t.get("prediction_date"), t.get("horizon"),
                     t.get("cash_scenario"), t.get("status"), t.get("exit_reason"), t.get("entry_date"),
                     t.get("entry_price"), t.get("exit_date"), t.get("exit_price"), t.get("shares"),
                     t.get("net_return"), t.get("net_pnl"), t.get("hold_days"), t.get("tags")))
    con.executemany(
        "INSERT INTO research_trades(run_id,sample_id,strategy,model,algorithm_version,strategy_version,"
        "cost_version,data_snapshot_id,code,prediction_date,horizon,cash_scenario,status,exit_reason,"
        "entry_date,entry_price,exit_date,exit_price,shares,net_return,net_pnl,hold_days,tags)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()


def list_runs(con, limit: int = 20) -> list[dict]:
    init_db(con)
    cur = con.execute("SELECT run_id,created_at,status,universe,horizons FROM research_runs ORDER BY created_at DESC LIMIT ?", (limit,))
    return [dict(r) for r in cur.fetchall()]


def load_run(con, run_id: str) -> dict | None:
    init_db(con)
    r = con.execute("SELECT * FROM research_runs WHERE run_id=?", (run_id,)).fetchone()
    if not r:
        return None
    out = dict(r)
    out["summary"] = json.loads(out.pop("summary_json") or "{}")
    return out
