"""Phase 1 存储层：feature_snapshots / multi_horizon_labels / calendar_versions / data_snapshot_metadata。

设计要点：
- 复用同一 SQLite 库 `config.PREDICTION_DB_PATH`（与 repository / mh_repository 共库）。
- 增量、幂等建表（CREATE TABLE IF NOT EXISTS + 索引），不触碰旧表；可回滚（仅删本模块新建表，默认只删空表）。
- 唯一键保证幂等：同一 (symbol, anchor_date, feature_version, source_data_version) 只存一份快照；
  同一 (symbol, anchor_date, horizon, price_data_version, calculation_version) 只存一条标签。
- 稳定主键：由唯一键 hash 生成，重复写入不冲突、可复现。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time

from . import config

_lock = threading.RLock()
_inited = [False]

PHASE1_TABLES = (
    "feature_snapshots",
    "multi_horizon_labels",
    "calendar_versions",
    "data_snapshot_metadata",
)


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _det_id(parts) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def init_phase1_tables() -> None:
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS feature_snapshots(
            snapshot_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT,
            feature_version TEXT, feature_schema_version TEXT, source_data_version TEXT,
            source_timestamp TEXT, available_at TEXT, feature_values TEXT, feature_quality TEXT,
            missing_feature_count INTEGER, computed_at REAL, created REAL,
            UNIQUE(symbol, anchor_date, feature_version, source_data_version))""")
        c.execute("""CREATE TABLE IF NOT EXISTS multi_horizon_labels(
            label_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT, horizon TEXT,
            target_date TEXT, anchor_price REAL, target_price REAL,
            raw_return REAL, adjusted_return REAL, label_status TEXT, label_reason TEXT,
            label_available_at TEXT, trading_calendar_version TEXT, price_data_version TEXT,
            calculation_version TEXT, created_at REAL,
            UNIQUE(symbol, anchor_date, horizon, price_data_version, calculation_version))""")
        c.execute("""CREATE TABLE IF NOT EXISTS calendar_versions(
            version TEXT PRIMARY KEY, source TEXT, coverage_start TEXT, coverage_end TEXT,
            authoritative INTEGER, created REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS data_snapshot_metadata(
            snapshot_id TEXT PRIMARY KEY, symbol TEXT, source TEXT, adjust TEXT,
            data_asof TEXT, fingerprint TEXT, created REAL)""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_fs_sym_date ON feature_snapshots(symbol, anchor_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mhl_sym_date ON multi_horizon_labels(symbol, anchor_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mhl_status ON multi_horizon_labels(label_status, horizon)")
    _inited[0] = True


def _ensure():
    if not _inited[0]:
        init_phase1_tables()


# ---------------- migration ----------------
def migrate() -> dict:
    """显式执行增量迁移（幂等）。返回新建/已存在的表清单。"""
    init_phase1_tables()
    with _lock, _conn() as c:
        existing = {r[0] for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    return {"ok": True, "tables": list(PHASE1_TABLES),
            "present": [t for t in PHASE1_TABLES if t in existing]}


def rollback(confirm: bool = False, only_if_empty: bool = True) -> dict:
    """回滚：删除本模块新建的表。默认只删空表；`confirm=True` 才删有数据的表。"""
    with _lock, _conn() as c:
        dropped, skipped = [], []
        for t in PHASE1_TABLES:
            try:
                n = c.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
            except Exception:
                continue
            if only_if_empty and n > 0 and not confirm:
                skipped.append({"table": t, "rows": n})
                continue
            c.execute("DROP TABLE IF EXISTS %s" % t)
            dropped.append(t)
    _inited[0] = False
    return {"dropped": dropped, "skipped": skipped}


# ---------------- feature snapshots ----------------
def save_feature_snapshot(s: dict) -> str:
    _ensure()
    sid = s.get("snapshot_id") or _det_id(
        ["fs", s["symbol"], s["anchor_date"], s["feature_version"], s["source_data_version"]])
    with _lock, _conn() as c:
        c.execute(
            "INSERT OR IGNORE INTO feature_snapshots(snapshot_id,symbol,anchor_date,feature_version,"
            "feature_schema_version,source_data_version,source_timestamp,available_at,feature_values,"
            "feature_quality,missing_feature_count,computed_at,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, s["symbol"], s["anchor_date"], s["feature_version"],
             s.get("feature_schema_version"), s.get("source_data_version"), s.get("source_timestamp"),
             s.get("available_at"), json.dumps(s.get("feature_values"), ensure_ascii=False),
             json.dumps(s.get("feature_quality"), ensure_ascii=False),
             int(s.get("missing_feature_count", 0)), s.get("computed_at") or time.time(),
             s.get("created") or time.time()))
        row = c.execute("SELECT snapshot_id FROM feature_snapshots WHERE symbol=? AND anchor_date=? "
                        "AND feature_version=? AND source_data_version=?",
                        (s["symbol"], s["anchor_date"], s["feature_version"], s["source_data_version"])).fetchone()
    return row[0] if row else sid


def _row_to_snapshot(r):
    cols = ["snapshot_id", "symbol", "anchor_date", "feature_version", "feature_schema_version",
            "source_data_version", "source_timestamp", "available_at", "feature_values",
            "feature_quality", "missing_feature_count", "computed_at", "created"]
    d = dict(zip(cols, r))
    try:
        d["feature_values"] = json.loads(d["feature_values"]) if d["feature_values"] else {}
    except Exception:
        d["feature_values"] = {}
    try:
        d["feature_quality"] = json.loads(d["feature_quality"]) if d["feature_quality"] else {}
    except Exception:
        d["feature_quality"] = {}
    return d


def get_feature_snapshot(snapshot_id: str):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT snapshot_id,symbol,anchor_date,feature_version,feature_schema_version,"
                      "source_data_version,source_timestamp,available_at,feature_values,feature_quality,"
                      "missing_feature_count,computed_at,created FROM feature_snapshots WHERE snapshot_id=?",
                      (snapshot_id,)).fetchone()
    return _row_to_snapshot(r) if r else None


def list_feature_snapshots(symbol=None, page=1, page_size=50) -> dict:
    _ensure()
    page_size = max(1, min(200, int(page_size or 50)))
    page = max(1, int(page or 1))
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM feature_snapshots" + wsql, args).fetchone()[0]
        rows = c.execute("SELECT snapshot_id,symbol,anchor_date,feature_version,feature_schema_version,"
                         "source_data_version,source_timestamp,available_at,feature_values,feature_quality,"
                         "missing_feature_count,computed_at,created FROM feature_snapshots" + wsql +
                         " ORDER BY created DESC, symbol LIMIT ? OFFSET ?",
                         args + [page_size, (page - 1) * page_size]).fetchall()
    return {"page": page, "page_size": page_size, "total": int(total),
            "items": [_row_to_snapshot(r) for r in rows]}


# ---------------- multi-horizon labels ----------------
def save_label(l: dict) -> str:
    _ensure()
    lid = l.get("label_id") or _det_id(
        ["mhl", l["symbol"], l["anchor_date"], l["horizon"], l["price_data_version"], l["calculation_version"]])
    with _lock, _conn() as c:
        c.execute(
            "INSERT OR IGNORE INTO multi_horizon_labels(label_id,symbol,anchor_date,horizon,target_date,"
            "anchor_price,target_price,raw_return,adjusted_return,label_status,label_reason,label_available_at,"
            "trading_calendar_version,price_data_version,calculation_version,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (lid, l["symbol"], l["anchor_date"], l["horizon"], l.get("target_date"),
             l.get("anchor_price"), l.get("target_price"), l.get("raw_return"), l.get("adjusted_return"),
             l.get("label_status"), l.get("label_reason"), l.get("label_available_at"),
             l.get("trading_calendar_version"), l.get("price_data_version"), l.get("calculation_version"),
             l.get("created_at") or time.time()))
        row = c.execute("SELECT label_id FROM multi_horizon_labels WHERE symbol=? AND anchor_date=? AND horizon=? "
                        "AND price_data_version=? AND calculation_version=?",
                        (l["symbol"], l["anchor_date"], l["horizon"], l["price_data_version"],
                         l["calculation_version"])).fetchone()
    return row[0] if row else lid


def save_labels(labels) -> int:
    n = 0
    for l in labels:
        save_label(l); n += 1
    return n


_LABEL_COLS = ["label_id", "symbol", "anchor_date", "horizon", "target_date", "anchor_price",
               "target_price", "raw_return", "adjusted_return", "label_status", "label_reason",
               "label_available_at", "trading_calendar_version", "price_data_version",
               "calculation_version", "created_at"]


def get_labels(symbol, anchor_date=None, horizon=None, status=None, limit=500) -> list:
    _ensure()
    where, args = ["symbol=?"], [str(symbol)]
    if anchor_date:
        where.append("anchor_date=?"); args.append(str(anchor_date))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon).replace(" ", "+").upper())
    if status:
        where.append("label_status=?"); args.append(str(status))
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM multi_horizon_labels WHERE %s ORDER BY anchor_date DESC, horizon"
                         % (",".join(_LABEL_COLS), " AND ".join(where)), args + []).fetchall()
    return [dict(zip(_LABEL_COLS, r)) for r in rows[:int(limit)]]


def list_labels(symbol=None, horizon=None, status=None, page=1, page_size=100) -> dict:
    _ensure()
    page_size = max(1, min(500, int(page_size or 100)))
    page = max(1, int(page or 1))
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon).replace(" ", "+").upper())
    if status:
        where.append("label_status=?"); args.append(str(status))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM multi_horizon_labels" + wsql, args).fetchone()[0]
        rows = c.execute("SELECT %s FROM multi_horizon_labels%s ORDER BY anchor_date DESC, horizon LIMIT ? OFFSET ?"
                         % (",".join(_LABEL_COLS), wsql), args + [page_size, (page - 1) * page_size]).fetchall()
    return {"page": page, "page_size": page_size, "total": int(total),
            "items": [dict(zip(_LABEL_COLS, r)) for r in rows]}


def label_maturity_summary(symbol=None) -> dict:
    _ensure()
    where, args = "", []
    if symbol:
        where = " WHERE symbol=?"; args = [str(symbol)]
    with _lock, _conn() as c:
        rows = c.execute("SELECT horizon,label_status,COUNT(*) FROM multi_horizon_labels" + where +
                         " GROUP BY horizon,label_status", args).fetchall()
    out = {}
    for h, st, n in rows:
        out.setdefault(h, {})[st] = int(n)
    return {"by_horizon": out}


# ---------------- calendar / data snapshot metadata ----------------
def save_calendar_version(info: dict) -> str:
    _ensure()
    ver = str(info.get("version") or info.get("source") or "unknown")
    with _lock, _conn() as c:
        c.execute("INSERT OR REPLACE INTO calendar_versions(version,source,coverage_start,coverage_end,authoritative,created) "
                  "VALUES(?,?,?,?,?,?)",
                  (ver, info.get("source"), info.get("coverage_start"), info.get("coverage_end"),
                   int(bool(info.get("authoritative"))), time.time()))
    return ver


def save_data_snapshot_metadata(symbol, source, adjust, data_asof, fingerprint) -> str:
    _ensure()
    sid = _det_id(["dsm", symbol, source, adjust, data_asof, fingerprint])
    with _lock, _conn() as c:
        c.execute("INSERT OR IGNORE INTO data_snapshot_metadata(snapshot_id,symbol,source,adjust,data_asof,fingerprint,created) "
                  "VALUES(?,?,?,?,?,?,?)", (sid, symbol, source, adjust, data_asof, fingerprint, time.time()))
    return sid


def list_data_snapshots(symbol=None, limit=200) -> list:
    _ensure()
    where, args = "", []
    if symbol:
        where = " WHERE symbol=?"; args = [str(symbol)]
    with _lock, _conn() as c:
        rows = c.execute("SELECT snapshot_id,symbol,source,adjust,data_asof,fingerprint,created "
                         "FROM data_snapshot_metadata" + where + " ORDER BY created DESC LIMIT ?", args + [limit]).fetchall()
    cols = ["snapshot_id", "symbol", "source", "adjust", "data_asof", "fingerprint", "created"]
    return [dict(zip(cols, r)) for r in rows]
