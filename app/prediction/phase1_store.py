"""Phase 1 存储层：feature_snapshots / multi_horizon_labels / calendar_versions / data_snapshot_metadata。

审查报告修复：
- P0-2：data_snapshot_metadata 增补 content_hash / row_count / date_min / date_max /
        schema_version / fetched_at，并做增量列迁移（旧库 ALTER TABLE 补列）。
        snapshot_id 引用 content_hash，内容修订即产生新记录，不覆盖旧版本。
- P1-1：提供 calendar_versions_map()/get_calendar_version()，闭合「保存版本→Strict PIT 核验」链路。
- P2-1：save_labels() 返回 input/inserted/reused/rejected 计数，不再把「尝试写入」当「新增」。

设计要点：
- 复用同一 SQLite 库 `config.PREDICTION_DB_PATH`（与 repository / mh_repository 共库）。
- 增量、幂等建表（CREATE TABLE IF NOT EXISTS + 索引），不触碰旧表。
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
    "multitarget_labels",
    "local_capture_evidence",
)


def _conn():
    c = sqlite3.connect(config.PREDICTION_DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _det_id(parts) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def _existing_cols(c, table) -> set:
    try:
        return {r[1] for r in c.execute("PRAGMA table_info(%s)" % table).fetchall()}
    except Exception:
        return set()


def _ensure_columns(c, table, coldefs) -> None:
    """增量补列（幂等）：给旧库补上新增列。"""
    have = _existing_cols(c, table)
    for name, decl in coldefs:
        if name not in have:
            c.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, name, decl))


def init_phase1_tables() -> None:
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS feature_snapshots(
            snapshot_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT,
            feature_version TEXT, feature_schema_version TEXT, source_data_version TEXT,
            source_timestamp TEXT, available_at TEXT, feature_values TEXT, feature_quality TEXT,
            source_data_snapshot_id TEXT,
            missing_feature_count INTEGER, computed_at REAL, created REAL,
            UNIQUE(symbol, anchor_date, feature_version, source_data_version))""")
        # 增量11 P0-01：Feature Snapshot 精确绑定来源 Data Snapshot
        _ensure_columns(c, "feature_snapshots", [("source_data_snapshot_id", "TEXT")])
        c.execute("""CREATE TABLE IF NOT EXISTS multi_horizon_labels(
            label_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT, horizon TEXT,
            target_date TEXT, anchor_price REAL, target_price REAL,
            raw_return REAL, adjusted_return REAL, label_status TEXT, label_reason TEXT,
            label_available_at TEXT, trading_calendar_version TEXT, price_data_version TEXT,
            calculation_version TEXT, created_at REAL, calendar_version_id TEXT,
            UNIQUE(symbol, anchor_date, horizon, price_data_version, calculation_version))""")
        _ensure_columns(c, "multi_horizon_labels", [("calendar_version_id", "TEXT")])
        # 增量9 Task B：多目标(high/low/close)+持有期路径标签表（向后兼容，独立表，幂等建表）
        c.execute("""CREATE TABLE IF NOT EXISTS multitarget_labels(
            label_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT, horizon TEXT,
            target_date TEXT, anchor_price REAL,
            target_open REAL, target_high REAL, target_low REAL, target_close REAL, target_return REAL,
            path_max_high REAL, path_min_low REAL, path_max_date TEXT, path_min_date TEXT,
            path_max_return REAL, path_min_return REAL,
            label_status TEXT, label_reason TEXT, label_available_at TEXT,
            price_data_version TEXT, snapshot_id TEXT, adjustment_version TEXT,
            calendar_version_id TEXT, calculation_version TEXT, label_schema_version TEXT,
            provider TEXT, dataset TEXT, data_vintage_id TEXT, vendor_evidence_id TEXT, local_capture_evidence_id TEXT,
            reference_return_from_anchor_close REAL, executable_return_from_next_open REAL,
            entry_price REAL, exit_price REAL, holding_days INTEGER, transaction_cost REAL,
            executable_return REAL, stop_loss_triggered INTEGER, take_profit_triggered INTEGER,
            path_max_return_from_entry REAL, path_min_return_from_entry REAL, calculation_rule_version TEXT,
            created_at REAL,
            UNIQUE(symbol, anchor_date, horizon, price_data_version, calculation_version))""")
        # P0-04（增量10）：Vendor Vintage 证据关联列（provider/dataset/data_vintage_id/vendor_evidence_id）
        _ensure_columns(c, "multitarget_labels", [
            ("provider", "TEXT"), ("dataset", "TEXT"),
            ("data_vintage_id", "TEXT"), ("vendor_evidence_id", "TEXT"), ("local_capture_evidence_id", "TEXT"),
            ("reference_return_from_anchor_close", "REAL"), ("executable_return_from_next_open", "REAL"),
            ("entry_price", "REAL"), ("exit_price", "REAL"), ("holding_days", "INTEGER"),
            ("transaction_cost", "REAL"), ("executable_return", "REAL"),
            ("stop_loss_triggered", "INTEGER"), ("take_profit_triggered", "INTEGER"),
            ("path_max_return_from_entry", "REAL"), ("path_min_return_from_entry", "REAL"),
            ("calculation_rule_version", "TEXT"),
        ])
        c.execute("CREATE INDEX IF NOT EXISTS idx_mtl_sym ON multitarget_labels(symbol, horizon, anchor_date)")
        c.execute("""CREATE TABLE IF NOT EXISTS calendar_versions(
            version TEXT PRIMARY KEY, source TEXT, coverage_start TEXT, coverage_end TEXT,
            authoritative INTEGER, created REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS data_snapshot_metadata(
            snapshot_id TEXT PRIMARY KEY, symbol TEXT, source TEXT, adjust TEXT,
            data_asof TEXT, fingerprint TEXT, created REAL,
            content_hash TEXT, row_count INTEGER, date_min TEXT, date_max TEXT,
            schema_version TEXT, fetched_at TEXT,
            content_json TEXT, source_version TEXT, adjust_method TEXT, adjust_factor_version TEXT)""")
        # P0-2 / Gate C 增量迁移：旧库补列
        _ensure_columns(c, "data_snapshot_metadata", [
            ("content_hash", "TEXT"), ("row_count", "INTEGER"), ("date_min", "TEXT"),
            ("date_max", "TEXT"), ("schema_version", "TEXT"), ("fetched_at", "TEXT"),
            ("content_json", "TEXT"), ("source_version", "TEXT"),
            ("adjust_method", "TEXT"), ("adjust_factor_version", "TEXT"),
        ])
        # Gate C P1-05：不可变交易日历版本记录（内容 hash 为标识，INSERT OR IGNORE 不覆盖历史）
        c.execute("""CREATE TABLE IF NOT EXISTS calendar_version_records(
            calendar_version_id TEXT PRIMARY KEY, version TEXT, source TEXT, source_version TEXT,
            coverage_start TEXT, coverage_end TEXT, authoritative INTEGER, content_hash TEXT,
            days_json TEXT, fetched_at TEXT, created REAL)""")
        # 增量2 P0-02：不可变 Vendor Vintage 证据库
        c.execute("""CREATE TABLE IF NOT EXISTS vendor_vintage_evidence(
            evidence_id TEXT PRIMARY KEY, provider TEXT, dataset TEXT, symbol TEXT, data_vintage_id TEXT,
            vendor_published_at TEXT, content_hash TEXT, source TEXT, adjust_method TEXT,
            adjust_factor_version TEXT, schema_version TEXT, evidence_uri TEXT,
            verification_status TEXT, verified_at TEXT, created REAL,
            UNIQUE(provider, dataset, symbol, data_vintage_id))""")
        # 增量12.2 P0-02：本地采集证据（与 vendor vintage 明确区分；证明力仅限采集时刻之后）
        c.execute("""CREATE TABLE IF NOT EXISTS local_capture_evidence(
            evidence_id TEXT PRIMARY KEY, evidence_type TEXT DEFAULT 'local_capture',
            provider TEXT, dataset TEXT, symbol TEXT, data_snapshot_id TEXT, data_vintage_id TEXT,
            content_hash TEXT, source_version TEXT, adjust_method TEXT, adjust_factor_version TEXT,
            schema_version TEXT, captured_at TEXT, fetched_at TEXT, evidence_uri TEXT,
            verification_status TEXT, verified_at TEXT, created REAL,
            UNIQUE(symbol, data_snapshot_id, content_hash))""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_fs_sym_date ON feature_snapshots(symbol, anchor_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mhl_sym_date ON multi_horizon_labels(symbol, anchor_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_mhl_status ON multi_horizon_labels(label_status, horizon)")

        # ===== Increment 24: FORWARD_CAPTURE 独立通道 最小字段/表（向后兼容，不删旧列）=====
        _ensure_columns(c, "multitarget_labels", [
            ("label_availability_source", "TEXT"),
            ("label_matured_at", "TEXT"),
            ("prediction_event_id", "TEXT"),
        ])
        c.execute("""CREATE TABLE IF NOT EXISTS collector_activation(
            activation_id TEXT PRIMARY KEY, activation_at_utc TEXT NOT NULL, source_tz TEXT NOT NULL,
            activation_at_raw TEXT NOT NULL, process_token TEXT, host TEXT, created REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS forward_oos_audit(
            audit_id TEXT PRIMARY KEY, prediction_event_id TEXT, label_id TEXT, status TEXT,
            reasons_json TEXT, checks_json TEXT, evidence_mode TEXT, created REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS forward_verification_evidence(
            verification_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, data_snapshot_id TEXT NOT NULL,
            content_hash TEXT NOT NULL, data_version TEXT, rule_version TEXT NOT NULL,
            raw_verified INTEGER, corp_verified INTEGER, adjust_verified INTEGER, verify_status TEXT,
            verification_source TEXT, verification_at TEXT,
            detail_json TEXT, created REAL,
            UNIQUE(symbol, data_snapshot_id, content_hash, rule_version))""")
        _ensure_columns(c, "forward_verification_evidence", [
            ("verification_source", "TEXT"), ("verification_at", "TEXT")])
        c.execute("""CREATE TABLE IF NOT EXISTS forward_oos_eligible(
            prediction_event_id TEXT NOT NULL, label_id TEXT NOT NULL, verdict_json TEXT, created REAL,
            PRIMARY KEY(prediction_event_id, label_id))""")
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
            "feature_schema_version,source_data_version,source_data_snapshot_id,source_timestamp,available_at,feature_values,"
            "feature_quality,missing_feature_count,computed_at,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, s["symbol"], s["anchor_date"], s["feature_version"],
             s.get("feature_schema_version"), s.get("source_data_version"), s.get("source_data_snapshot_id"),
             s.get("source_timestamp"),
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
            "source_data_version", "source_data_snapshot_id", "source_timestamp", "available_at", "feature_values",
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
                      "source_data_version,source_data_snapshot_id,source_timestamp,available_at,feature_values,feature_quality,"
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
                         "source_data_version,source_data_snapshot_id,source_timestamp,available_at,feature_values,feature_quality,"
                         "missing_feature_count,computed_at,created FROM feature_snapshots" + wsql +
                         " ORDER BY created DESC, symbol LIMIT ? OFFSET ?",
                         args + [page_size, (page - 1) * page_size]).fetchall()
    return {"page": page, "page_size": page_size, "total": int(total),
            "items": [_row_to_snapshot(r) for r in rows]}


# ---------------- multi-horizon labels ----------------
def _insert_label_row(c, l: dict):
    """插入单条标签，返回 (label_id, inserted_bool)。INSERT OR IGNORE 的 rowcount 判定新增。"""
    lid = l.get("label_id") or _det_id(
        ["mhl", l["symbol"], l["anchor_date"], l["horizon"], l["price_data_version"], l["calculation_version"]])
    cur = c.execute(
        "INSERT OR IGNORE INTO multi_horizon_labels(label_id,symbol,anchor_date,horizon,target_date,"
        "anchor_price,target_price,raw_return,adjusted_return,label_status,label_reason,label_available_at,"
        "trading_calendar_version,price_data_version,calculation_version,created_at,calendar_version_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (lid, l["symbol"], l["anchor_date"], l["horizon"], l.get("target_date"),
         l.get("anchor_price"), l.get("target_price"), l.get("raw_return"), l.get("adjusted_return"),
         l.get("label_status"), l.get("label_reason"), l.get("label_available_at"),
         l.get("trading_calendar_version"), l.get("price_data_version"), l.get("calculation_version"),
         l.get("created_at") or time.time(), l.get("calendar_version_id")))
    inserted = (cur.rowcount == 1)
    if not inserted:
        row = c.execute("SELECT label_id FROM multi_horizon_labels WHERE symbol=? AND anchor_date=? AND horizon=? "
                        "AND price_data_version=? AND calculation_version=?",
                        (l["symbol"], l["anchor_date"], l["horizon"], l["price_data_version"],
                         l["calculation_version"])).fetchone()
        lid = row[0] if row else lid
    return lid, inserted


def save_label(l: dict) -> str:
    _ensure()
    with _lock, _conn() as c:
        lid, _ = _insert_label_row(c, l)
    return lid


def save_labels(labels) -> dict:
    """批量写入。返回 P2-1 计数：input/inserted/reused/rejected（不再把尝试数当新增）。"""
    _ensure()
    counts = {"input_count": 0, "inserted_count": 0, "reused_count": 0, "rejected_count": 0}
    with _lock, _conn() as c:
        for l in labels:
            counts["input_count"] += 1
            try:
                _, inserted = _insert_label_row(c, l)
                if inserted:
                    counts["inserted_count"] += 1
                else:
                    counts["reused_count"] += 1
            except Exception as e:
                counts["rejected_count"] += 1
                counts["errors"].append({
                    "label_id": lid,
                    "error": "%s:%s" % (type(e).__name__, str(e)[:240]),
                })
    return counts


_LABEL_COLS = ["label_id", "symbol", "anchor_date", "horizon", "target_date", "anchor_price",
               "target_price", "raw_return", "adjusted_return", "label_status", "label_reason",
               "label_available_at", "trading_calendar_version", "price_data_version",
               "calculation_version", "created_at", "calendar_version_id"]


def get_labels(symbol, anchor_date=None, horizon=None, status=None, limit=2000) -> list:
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
    """Gate C P1-05：以内容 hash 生成不可变 calendar_version_id，INSERT OR IGNORE（不覆盖历史）。"""
    _ensure()
    ver = str(info.get("version") or info.get("source") or "unknown")
    days = info.get("days")
    days_json = json.dumps(sorted(days)) if days else info.get("days_json")
    content_hash = info.get("content_hash")
    if not content_hash:
        content_hash = hashlib.sha256((str(days_json) + "|" + ver + "|" + str(info.get("source"))).encode("utf-8")).hexdigest()
    cvid = info.get("calendar_version_id") or ("cal-" + content_hash[:16])
    with _lock, _conn() as c:
        c.execute("INSERT OR IGNORE INTO calendar_version_records(calendar_version_id,version,source,source_version,"
                  "coverage_start,coverage_end,authoritative,content_hash,days_json,fetched_at,created) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                  (cvid, ver, info.get("source"), info.get("source_version") or ver,
                   info.get("coverage_start"), info.get("coverage_end"),
                   int(bool(info.get("authoritative"))), content_hash, days_json,
                   info.get("fetched_at"), time.time()))
        try:
            c.execute("INSERT OR IGNORE INTO calendar_versions(version,source,coverage_start,coverage_end,authoritative,created) "
                      "VALUES(?,?,?,?,?,?)",
                      (ver, info.get("source"), info.get("coverage_start"), info.get("coverage_end"),
                       int(bool(info.get("authoritative"))), time.time()))
        except Exception:
            pass
    return cvid


def calendar_versions_map() -> dict:
    """返回 {version: record}。优先不可变 records（按 created 升序，同 version 取最新），否则回退旧表。"""
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT calendar_version_id,version,source,source_version,coverage_start,coverage_end,"
                         "authoritative,content_hash,days_json,fetched_at,created "
                         "FROM calendar_version_records ORDER BY created").fetchall()
    if rows:
        cols = ["calendar_version_id", "version", "source", "source_version", "coverage_start",
                "coverage_end", "authoritative", "content_hash", "days_json", "fetched_at", "created"]
        out = {}
        for r in rows:
            d = dict(zip(cols, r)); d["authoritative"] = int(d.get("authoritative") or 0)
            out[str(d["version"])] = d
        return out
    with _lock, _conn() as c:
        rows = c.execute("SELECT version,source,coverage_start,coverage_end,authoritative "
                         "FROM calendar_versions").fetchall()
    return {r[0]: {"version": r[0], "source": r[1], "coverage_start": r[2], "coverage_end": r[3],
                   "authoritative": int(r[4] or 0)} for r in rows}


def get_calendar_version(version):
    return calendar_versions_map().get(str(version))


def save_data_snapshot_metadata(symbol, source, adjust, data_asof, fingerprint, *,
                                content_hash=None, row_count=None, date_min=None, date_max=None,
                                schema_version=None, fetched_at=None, content_json=None,
                                source_version=None, adjust_method=None,
                                adjust_factor_version=None) -> str:
    """落库不可变行情快照（Gate C P1-04：保存完整 OHLCV 内容 + 全精度 hash）。"""
    _ensure()
    sid = _det_id(["dsm", symbol, source, adjust, data_asof, fingerprint, content_hash])
    with _lock, _conn() as c:
        c.execute("INSERT OR IGNORE INTO data_snapshot_metadata(snapshot_id,symbol,source,adjust,data_asof,"
                  "fingerprint,created,content_hash,row_count,date_min,date_max,schema_version,fetched_at,"
                  "content_json,source_version,adjust_method,adjust_factor_version) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (sid, symbol, source, adjust, data_asof, fingerprint, time.time(),
                   content_hash, row_count, date_min, date_max, schema_version, fetched_at,
                   content_json, source_version, adjust_method, adjust_factor_version))
    return sid


def list_data_snapshots(symbol=None, limit=200) -> list:
    _ensure()
    where, args = "", []
    if symbol:
        where = " WHERE symbol=?"; args = [str(symbol)]
    with _lock, _conn() as c:
        rows = c.execute("SELECT snapshot_id,symbol,source,adjust,data_asof,fingerprint,created,"
                         "content_hash,row_count,date_min,date_max,schema_version,fetched_at,adjust_factor_version "
                         "FROM data_snapshot_metadata" + where + " ORDER BY created DESC LIMIT ?",
                         args + [limit]).fetchall()
    cols = ["snapshot_id", "symbol", "source", "adjust", "data_asof", "fingerprint", "created",
            "content_hash", "row_count", "date_min", "date_max", "schema_version", "fetched_at",
            "adjust_factor_version"]
    return [dict(zip(cols, r)) for r in rows]


# ================= Gate A（P0-01）：逐样本匹配查询 =================
# 说明：训练样本必须逐条匹配「同 symbol + 同 anchor_date + 同 source_data_version」的特征快照，
# 禁止用一条最新快照复用于多个历史 anchor。以下查询不做分页限制，避免 >200 条时遗漏历史记录。

_FS_COLS = ["snapshot_id", "symbol", "anchor_date", "feature_version", "feature_schema_version",
            "source_data_version", "source_data_snapshot_id", "source_timestamp", "available_at", "feature_values",
            "feature_quality", "missing_feature_count", "computed_at", "created"]


def list_all_feature_snapshots(symbol=None) -> list:
    """返回全部特征快照（无分页上限）。确定性排序，供训练样本逐条匹配。"""
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM feature_snapshots%s ORDER BY symbol, anchor_date, "
                         "feature_version, source_data_version, snapshot_id"
                         % (",".join(_FS_COLS), wsql), args).fetchall()
    return [_row_to_snapshot(r) for r in rows]


def find_feature_snapshots(symbol, anchor_date, source_data_version=None, feature_version=None) -> list:
    """按 (symbol, anchor_date[, source_data_version][, feature_version]) 查询匹配快照，确定性排序。"""
    _ensure()
    where = ["symbol=?", "anchor_date=?"]
    args = [str(symbol), str(anchor_date)]
    if source_data_version is not None:
        where.append("source_data_version=?"); args.append(str(source_data_version))
    if feature_version is not None:
        where.append("feature_version=?"); args.append(str(feature_version))
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM feature_snapshots WHERE %s ORDER BY snapshot_id"
                         % (",".join(_FS_COLS), " AND ".join(where)), args).fetchall()
    return [_row_to_snapshot(r) for r in rows]


def list_all_data_snapshots(symbol=None) -> list:
    """返回全部行情快照元数据（无分页上限）。"""
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT snapshot_id,symbol,source,adjust,data_asof,fingerprint,created,"
                         "content_hash,row_count,date_min,date_max,schema_version,fetched_at,adjust_factor_version "
                         "FROM data_snapshot_metadata" + wsql + " ORDER BY snapshot_id", args).fetchall()
    cols = ["snapshot_id", "symbol", "source", "adjust", "data_asof", "fingerprint", "created",
            "content_hash", "row_count", "date_min", "date_max", "schema_version", "fetched_at",
            "adjust_factor_version"]
    return [dict(zip(cols, r)) for r in rows]


def get_data_snapshot(snapshot_id):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT snapshot_id,symbol,source,adjust,data_asof,fingerprint,created,"
                      "content_hash,row_count,date_min,date_max,schema_version,fetched_at,adjust_method,adjust_factor_version,source_version "
                      "FROM data_snapshot_metadata WHERE snapshot_id=?", (snapshot_id,)).fetchone()
    if not r:
        return None
    cols = ["snapshot_id", "symbol", "source", "adjust", "data_asof", "fingerprint", "created",
            "content_hash", "row_count", "date_min", "date_max", "schema_version", "fetched_at",
            "adjust_method", "adjust_factor_version", "source_version"]
    return dict(zip(cols, r))


def find_data_snapshot_by_content(symbol, content_hash) -> dict | None:
    """按 symbol + content_hash（完整或前缀）查行情快照；多个命中时取 snapshot_id 最小者（确定性）。"""
    _ensure()
    ch = str(content_hash or "")
    if not ch:
        return None
    with _lock, _conn() as c:
        rows = c.execute("SELECT snapshot_id,symbol,source,adjust,data_asof,fingerprint,created,"
                         "content_hash,row_count,date_min,date_max,schema_version,fetched_at,adjust_factor_version "
                         "FROM data_snapshot_metadata WHERE symbol=? AND content_hash LIKE ? "
                         "ORDER BY snapshot_id", (str(symbol), ch + "%")).fetchall()
    if not rows:
        return None
    cols = ["snapshot_id", "symbol", "source", "adjust", "data_asof", "fingerprint", "created",
            "content_hash", "row_count", "date_min", "date_max", "schema_version", "fetched_at",
            "adjust_factor_version"]
    return dict(zip(cols, rows[0]))


# ================= Gate C（P1-04/P1-05）：不可变快照与日历重建 =================
def get_data_snapshot_content(snapshot_id):
    """返回行情快照完整内容与元数据（含 content_json）。"""
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT snapshot_id,symbol,content_json,content_hash,source_version,adjust_method,"
                      "adjust_factor_version,data_asof,fetched_at,schema_version FROM data_snapshot_metadata "
                      "WHERE snapshot_id=?", (snapshot_id,)).fetchone()
    if not r:
        return None
    cols = ["snapshot_id", "symbol", "content_json", "content_hash", "source_version",
            "adjust_method", "adjust_factor_version", "data_asof", "fetched_at", "schema_version"]
    return dict(zip(cols, r))


def reconstruct_snapshot_df(snapshot_id):
    """从不可变快照重建原始 OHLCV DataFrame（用于历史重建/校验）。"""
    from . import data_versioning as dv
    meta = get_data_snapshot_content(snapshot_id)
    if not meta or not meta.get("content_json"):
        return None
    return dv.df_from_content_json(meta["content_json"])


def get_calendar_version_by_id(cvid):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT calendar_version_id,version,source,source_version,coverage_start,coverage_end,"
                      "authoritative,content_hash,days_json,fetched_at,created FROM calendar_version_records "
                      "WHERE calendar_version_id=?", (cvid,)).fetchone()
    if not r:
        return None
    cols = ["calendar_version_id", "version", "source", "source_version", "coverage_start",
            "coverage_end", "authoritative", "content_hash", "days_json", "fetched_at", "created"]
    d = dict(zip(cols, r)); d["authoritative"] = int(d.get("authoritative") or 0)
    return d


def reconstruct_calendar_days(cvid):
    """按 calendar_version_id 重建交易日序列。"""
    rec = get_calendar_version_by_id(cvid)
    if not rec or not rec.get("days_json"):
        return None
    return json.loads(rec["days_json"])


def list_calendar_version_records() -> list:
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT calendar_version_id,version,source,coverage_start,coverage_end,"
                         "authoritative,content_hash,fetched_at,created FROM calendar_version_records "
                         "ORDER BY created").fetchall()
    cols = ["calendar_version_id", "version", "source", "coverage_start", "coverage_end",
            "authoritative", "content_hash", "fetched_at", "created"]
    return [dict(zip(cols, r)) for r in rows]


# ================= 第四轮 P0-02：完整标签读取（分页，无静默截断） =================
def count_labels(symbol=None, status=None) -> int:
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if status:
        where.append("label_status=?"); args.append(str(status))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        return int(c.execute("SELECT COUNT(*) FROM multi_horizon_labels" + wsql, args).fetchone()[0])


def get_labels_page(symbol=None, page=1, page_size=500, status=None) -> list:
    """稳定排序（symbol, anchor_date, horizon, label_id）的分页读取。"""
    _ensure()
    page_size = max(1, int(page_size)); page = max(1, int(page))
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if status:
        where.append("label_status=?"); args.append(str(status))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM multi_horizon_labels%s "
                         "ORDER BY symbol, anchor_date, horizon, label_id LIMIT ? OFFSET ?"
                         % (",".join(_LABEL_COLS), wsql), args + [page_size, (page - 1) * page_size]).fetchall()
    return [dict(zip(_LABEL_COLS, r)) for r in rows]


def _load_all_labels_injected(symbol, page_size, _count_fn, _page_fn) -> dict:
    """注入式全量读取（仅供故障注入测试；非正式全量分页机制）。"""
    count_fn = _count_fn or (lambda: count_labels(symbol=symbol))
    page_fn = _page_fn or (lambda page, size: get_labels_page(symbol=symbol, page=page, page_size=size))
    try:
        db_count = int(count_fn())
    except Exception as e:
        return {"labels": [], "database_label_count": None, "loaded_label_count": 0,
                "pagination_count": 0, "dataset_complete": False, "dataset_status": "count_failed",
                "truncation_detected": True, "duplicate_detected": False,
                "transaction_snapshot_status": "injected", "pagination_strategy": "injected",
                "error": "count_failed:%s" % type(e).__name__}
    labels, seen = [], set()
    page = 1; pages = 0; dup = False
    while True:
        try:
            chunk = page_fn(page, page_size)
        except Exception as e:
            return {"labels": labels, "database_label_count": db_count, "loaded_label_count": len(labels),
                    "pagination_count": pages, "dataset_complete": False,
                    "dataset_status": "page_read_failed", "truncation_detected": True,
                    "duplicate_detected": dup, "transaction_snapshot_status": "injected",
                    "pagination_strategy": "injected", "error": "page_%d_failed:%s" % (page, type(e).__name__)}
        pages += 1
        if not chunk:
            break
        for r in chunk:
            lid = r.get("label_id")
            if lid in seen:
                dup = True
            else:
                seen.add(lid); labels.append(r)
        if len(chunk) < page_size:
            break
        if pages > 200000:
            break
        page += 1
    loaded = len(labels)
    recheck_error = None
    try:
        db_count_end = int(count_fn())
    except Exception as e:
        db_count_end = None
        recheck_error = "count_recheck_failed:%s" % type(e).__name__
    if db_count_end is None:
        complete = False; status = "count_recheck_failed"
    else:
        complete = (not dup) and loaded == db_count and db_count == db_count_end
        status = "complete" if complete else "incomplete"
    return {"labels": labels, "database_label_count": db_count, "loaded_label_count": loaded,
            "pagination_count": pages, "dataset_complete": complete, "dataset_status": status,
            "truncation_detected": (not complete), "duplicate_detected": dup,
            "transaction_snapshot_status": "injected", "pagination_strategy": "injected",
            "error": recheck_error}


def _load_all_labels_txn(symbol=None, page_size=500) -> dict:
    """P0-04（增量2）：单一 SQLite Read Transaction（同一连接同一快照）+ Keyset Pagination。

    复合键 (symbol, anchor_date, horizon, label_id) 稳定排序；上一页最后一条作为 cursor。
    count / 全部分页 / 结束校验均在**同一事务快照**内完成；任何异常 fail-closed。
    """
    _ensure()
    page_size = max(1, int(page_size))
    cols = ",".join(_LABEL_COLS)
    where = ""
    args = []
    if symbol:
        where = " WHERE symbol=?"
        args = [str(symbol)]
    base = {"labels": [], "database_label_count": None, "loaded_label_count": 0,
            "pagination_count": 0, "dataset_complete": False, "dataset_status": "not_started",
            "truncation_detected": True, "duplicate_detected": False,
            "transaction_snapshot_status": "unknown", "pagination_strategy": "keyset", "error": None}
    conn = None
    try:
        conn = _conn()
        conn.isolation_level = None
        conn.execute("BEGIN")  # 单一读事务（WAL 下建立一致快照）
        db_count = int(conn.execute("SELECT COUNT(*) FROM multi_horizon_labels" + where, args).fetchone()[0])
        labels, seen = [], set()
        dup = False; pages = 0; cursor = None
        while True:
            if cursor is None:
                sql = ("SELECT %s FROM multi_horizon_labels%s "
                       "ORDER BY symbol,anchor_date,horizon,label_id LIMIT ?" % (cols, where))
                qargs = args + [page_size]
            else:
                cond = (where + " AND ") if where else " WHERE "
                sql = ("SELECT %s FROM multi_horizon_labels%s"
                       "(symbol,anchor_date,horizon,label_id) > (?,?,?,?) "
                       "ORDER BY symbol,anchor_date,horizon,label_id LIMIT ?" % (cols, cond))
                qargs = args + [cursor[0], cursor[1], cursor[2], cursor[3], page_size]
            rows = conn.execute(sql, qargs).fetchall()
            pages += 1
            if not rows:
                break
            for r in rows:
                d = dict(zip(_LABEL_COLS, r))
                lid = d.get("label_id")
                if lid in seen:
                    dup = True
                else:
                    seen.add(lid); labels.append(d)
            if len(rows) < page_size:
                break
            last = rows[-1]
            cursor = (last[1], last[2], last[3], last[0])  # symbol,anchor_date,horizon,label_id
            if pages > 200000:
                conn.execute("ROLLBACK"); conn.close()
                base.update(dataset_status="page_limit_exceeded", pagination_count=pages,
                            transaction_snapshot_status="page_limit_exceeded")
                return base
        db_count_end = int(conn.execute("SELECT COUNT(*) FROM multi_horizon_labels" + where, args).fetchone()[0])
        conn.execute("COMMIT")
        conn.close()
    except Exception as e:
        try:
            if conn is not None:
                conn.execute("ROLLBACK"); conn.close()
        except Exception:
            pass
        base.update(transaction_snapshot_status="transaction_failed",
                    dataset_status="transaction_failed", truncation_detected=True,
                    error="txn_failed:%s" % type(e).__name__)
        return base
    loaded = len(labels)
    complete = (not dup) and loaded == db_count and db_count == db_count_end
    status = "complete" if complete else "incomplete"
    return {"labels": labels, "database_label_count": db_count, "loaded_label_count": loaded,
            "pagination_count": pages, "dataset_complete": complete, "dataset_status": status,
            "truncation_detected": (not complete), "duplicate_detected": dup,
            "transaction_snapshot_status": "single_read_transaction_consistent",
            "pagination_strategy": "keyset", "error": None}


def load_all_labels(symbol=None, page_size=500, *, _count_fn=None, _page_fn=None) -> dict:
    """全量读取标签并校验完整性。

    P0-04（增量2）：正式路径使用**单一 Read Transaction + Keyset Pagination**（非 OFFSET）。
    注入 _count_fn/_page_fn 时走注入式路径（仅供故障注入测试）。
    """
    if _count_fn is not None or _page_fn is not None:
        return _load_all_labels_injected(symbol, page_size, _count_fn, _page_fn)
    return _load_all_labels_txn(symbol, page_size)


# ================= 第四轮 P1-01：按 calendar_version_id 读取不可变记录 =================
def calendar_versions_by_id() -> dict:
    _ensure()
    with _lock, _conn() as c:
        rows = c.execute("SELECT calendar_version_id,version,source,source_version,coverage_start,coverage_end,"
                         "authoritative,content_hash,days_json,fetched_at,created "
                         "FROM calendar_version_records").fetchall()
    cols = ["calendar_version_id", "version", "source", "source_version", "coverage_start", "coverage_end",
            "authoritative", "content_hash", "days_json", "fetched_at", "created"]
    out = {}
    for r in rows:
        d = dict(zip(cols, r)); d["authoritative"] = int(d.get("authoritative") or 0)
        out[str(d["calendar_version_id"])] = d
    return out


# ================= 增量2 P0-02：Vendor Vintage Evidence Repository =================
_VENDOR_COLS = ["evidence_id", "provider", "dataset", "symbol", "data_vintage_id",
                "vendor_published_at", "content_hash", "source", "adjust_method",
                "adjust_factor_version", "schema_version", "evidence_uri",
                "verification_status", "verified_at", "created"]


def save_vendor_vintage_evidence(rec) -> str:
    """写入不可变 vendor vintage 证据（增量2 P0-02）。

    重复证据（evidence_id 或唯一键 provider/dataset/symbol/data_vintage_id）内容不同 →
    抛 ValueError（冲突，不静默覆盖）；内容相同 → 幂等返回既有 id。
    """
    _ensure()
    provider = rec.get("provider")
    dataset = rec.get("dataset")
    symbol = rec.get("symbol")
    vid = rec.get("data_vintage_id")
    eid = rec.get("evidence_id") or _det_id(["vve", provider, dataset, symbol, vid, rec.get("content_hash")])
    with _lock, _conn() as c:
        row = c.execute("SELECT evidence_id,content_hash FROM vendor_vintage_evidence WHERE evidence_id=? OR "
                        "(provider=? AND dataset=? AND symbol=? AND data_vintage_id=?)",
                        (eid, provider, dataset, symbol, vid)).fetchone()
        if row is not None:
            if str(row[1]) != str(rec.get("content_hash")):
                raise ValueError("vendor_evidence_conflict: existing record differs for evidence_id=%s" % eid)
            return str(row[0])
        c.execute("INSERT INTO vendor_vintage_evidence(%s) VALUES(%s)" % (
            ",".join(_VENDOR_COLS), ",".join(["?"] * len(_VENDOR_COLS))),
            (eid, provider, dataset, symbol, vid, rec.get("vendor_published_at"),
             rec.get("content_hash"), rec.get("source"), rec.get("adjust_method"),
             rec.get("adjust_factor_version"), rec.get("schema_version"), rec.get("evidence_uri"),
             rec.get("verification_status"), rec.get("verified_at"), time.time()))
    return eid


def get_vendor_vintage_evidence(provider, dataset, symbol, data_vintage_id):
    _ensure()
    try:
        with _lock, _conn() as c:
            row = c.execute("SELECT %s FROM vendor_vintage_evidence WHERE provider=? AND dataset=? "
                            "AND symbol=? AND data_vintage_id=?" % ",".join(_VENDOR_COLS),
                            (provider, dataset, symbol, data_vintage_id)).fetchone()
    except Exception:
        return None
    return dict(zip(_VENDOR_COLS, row)) if row else None


# ================= 增量9 Task B：多目标标签存取（独立表 multitarget_labels，向后兼容） =================
MTL_COLS = ["label_id", "symbol", "anchor_date", "horizon", "target_date", "anchor_price",
            "target_open", "target_high", "target_low", "target_close", "target_return",
            "path_max_high", "path_min_low", "path_max_date", "path_min_date", "path_max_return", "path_min_return",
            "label_status", "label_reason", "label_available_at", "price_data_version", "snapshot_id",
            "adjustment_version", "calendar_version_id", "calculation_version", "label_schema_version", "created_at",
            "provider", "dataset", "data_vintage_id", "vendor_evidence_id", "local_capture_evidence_id",
            "reference_return_from_anchor_close", "executable_return_from_next_open",
            "entry_price", "exit_price", "holding_days", "transaction_cost",
            "executable_return", "stop_loss_triggered", "take_profit_triggered",
            "path_max_return_from_entry", "path_min_return_from_entry", "calculation_rule_version",
            "label_availability_source", "label_matured_at", "prediction_event_id"]


def save_multitarget_labels(labels) -> dict:
    """幂等写入多目标标签（独立表，不覆盖旧 close-only 标签）。

    Pending -> mature 是唯一允许的原地状态迁移：沿用原 label_id / created_at /
    prediction_event_id / calendar_version_id，并写入包含目标日行情的新快照与采集证据。
    已成熟/已失效标签不可被后续重算覆盖。返回计数。
    """
    _ensure()
    counts = {"input_count": 0, "inserted_count": 0, "reused_count": 0,
              "matured_count": 0, "rejected_count": 0, "errors": []}
    cols_sql = ",".join(MTL_COLS)
    ph = ",".join(["?"] * len(MTL_COLS))
    mature_cols = [
        "target_date", "anchor_price", "target_open", "target_high", "target_low", "target_close",
        "target_return", "path_max_high", "path_min_low", "path_max_date", "path_min_date",
        "path_max_return", "path_min_return", "label_status", "label_reason", "label_available_at",
        "price_data_version", "snapshot_id", "adjustment_version", "calculation_version",
        "label_schema_version",
        "provider", "dataset", "data_vintage_id", "vendor_evidence_id", "local_capture_evidence_id",
        "reference_return_from_anchor_close", "executable_return_from_next_open",
        "entry_price", "exit_price", "holding_days", "transaction_cost", "executable_return",
        "stop_loss_triggered", "take_profit_triggered", "path_max_return_from_entry",
        "path_min_return_from_entry", "calculation_rule_version",
    ]
    with _lock, _conn() as c:
        for l in labels:
            counts["input_count"] += 1
            lid = None
            try:
                lid = l.get("label_id") or _det_id(
                    ["mtl", l["symbol"], l["anchor_date"], l["horizon"],
                     l.get("price_data_version") or "", l.get("calculation_version") or ""])
                cur = c.execute(
                    "INSERT OR IGNORE INTO multitarget_labels(%s) VALUES(%s)" % (cols_sql, ph),
                    (lid, l.get("symbol"), l.get("anchor_date"), l.get("horizon"), l.get("target_date"),
                     l.get("anchor_price"), l.get("target_open"), l.get("target_high"), l.get("target_low"),
                     l.get("target_close"), l.get("target_return"), l.get("path_max_high"), l.get("path_min_low"),
                     l.get("path_max_date"), l.get("path_min_date"), l.get("path_max_return"), l.get("path_min_return"),
                     l.get("label_status"), l.get("label_reason"), l.get("label_available_at"),
                     l.get("price_data_version"), l.get("snapshot_id"), l.get("adjustment_version"),
                     l.get("calendar_version_id"), l.get("calculation_version"), l.get("label_schema_version"),
                     l.get("created_at") or time.time(),
                     l.get("provider"), l.get("dataset"), l.get("data_vintage_id"), l.get("vendor_evidence_id"),
                     l.get("local_capture_evidence_id"),
                     l.get("reference_return_from_anchor_close"), l.get("executable_return_from_next_open"),
                     l.get("entry_price"), l.get("exit_price"), l.get("holding_days"), l.get("transaction_cost"),
                     l.get("executable_return"),
                     (None if l.get("stop_loss_triggered") is None else int(bool(l.get("stop_loss_triggered")))),
                     (None if l.get("take_profit_triggered") is None else int(bool(l.get("take_profit_triggered")))),
                     l.get("path_max_return_from_entry"), l.get("path_min_return_from_entry"),
                     l.get("calculation_rule_version"),
                     l.get("label_availability_source"), l.get("label_matured_at"), l.get("prediction_event_id")))
                if cur.rowcount == 1:
                    counts["inserted_count"] += 1
                else:
                    old = c.execute(
                        "SELECT symbol,anchor_date,horizon,target_date,label_status,calendar_version_id "
                        "FROM multitarget_labels WHERE label_id=?", (lid,)).fetchone()
                    if (old and str(old[4]) == "pending" and str(l.get("label_status")) == "mature"):
                        for idx, col in enumerate(("symbol", "anchor_date", "horizon")):
                            if str(old[idx] or "") != str(l.get(col) or ""):
                                raise ValueError("pending_label_%s_mismatch:%s" % (col, lid))
                        if str(old[3] or "") != str(l.get("target_date") or ""):
                            raise ValueError("pending_label_target_mismatch:%s" % lid)
                        old_cvid = str(old[5] or "")
                        new_cvid = str(l.get("calendar_version_id") or "")
                        if old_cvid and new_cvid and old_cvid != new_cvid:
                            raise ValueError("pending_label_calendar_mismatch:%s" % lid)
                        vals = []
                        for col in mature_cols:
                            value = l.get(col)
                            if col in ("stop_loss_triggered", "take_profit_triggered") and value is not None:
                                value = int(bool(value))
                            vals.append(value)
                        cur2 = c.execute(
                            "UPDATE multitarget_labels SET %s WHERE label_id=? AND label_status='pending'"
                            % ",".join("%s=?" % col for col in mature_cols),
                            tuple(vals) + (lid,))
                        if cur2.rowcount == 1:
                            counts["matured_count"] += 1
                    counts["reused_count"] += 1
            except Exception:
                counts["rejected_count"] += 1
    return counts


def list_multitarget_labels(symbol=None, horizon=None, status=None, limit=200000) -> list:
    _ensure()
    where, args = [], []
    if symbol:
        where.append("symbol=?"); args.append(str(symbol))
    if horizon:
        where.append("horizon=?"); args.append(str(horizon).replace(" ", "+").upper())
    if status:
        where.append("label_status=?"); args.append(str(status))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM multitarget_labels%s ORDER BY symbol, anchor_date, horizon"
                         % (",".join(MTL_COLS), wsql), args).fetchall()
    return [dict(zip(MTL_COLS, r)) for r in rows[:int(limit)]]


def get_multitarget_label(label_id):
    _ensure()
    with _lock, _conn() as c:
        r = c.execute("SELECT %s FROM multitarget_labels WHERE label_id=?" % ",".join(MTL_COLS),
                      (label_id,)).fetchone()
    return dict(zip(MTL_COLS, r)) if r else None


# ================= 增量11 P0-01：Feature Snapshot 严格关联查询（禁宽泛回退/首条猜测） =================
def find_feature_snapshot_strict(symbol, anchor_date, source_data_snapshot_id,
                                 source_data_version, feature_schema_version) -> dict:
    """严格按 (symbol, anchor_date, source_data_snapshot_id, source_data_version, feature_schema_version)
    唯一匹配特征快照。返回 {"ok","snapshot","reason","match_count"}。绝不回退、绝不取首条猜测。
    """
    _ensure()
    if not source_data_snapshot_id:
        return {"ok": False, "snapshot": None, "reason": "missing_source_data_snapshot_id", "match_count": 0}
    if not source_data_version:
        return {"ok": False, "snapshot": None, "reason": "missing_source_data_version", "match_count": 0}
    if not feature_schema_version:
        return {"ok": False, "snapshot": None, "reason": "missing_feature_schema_version", "match_count": 0}
    where = ["symbol=?", "anchor_date=?", "source_data_snapshot_id=?", "source_data_version=?", "feature_schema_version=?"]
    args = [str(symbol), str(anchor_date), str(source_data_snapshot_id), str(source_data_version), str(feature_schema_version)]
    with _lock, _conn() as c:
        rows = c.execute("SELECT %s FROM feature_snapshots WHERE %s ORDER BY snapshot_id"
                         % (",".join(_FS_COLS), " AND ".join(where)), args).fetchall()
    snaps = [_row_to_snapshot(r) for r in rows]
    if len(snaps) == 0:
        return {"ok": False, "snapshot": None, "reason": "feature_snapshot_missing", "match_count": 0}
    if len(snaps) > 1:
        return {"ok": False, "snapshot": None, "reason": "feature_snapshot_ambiguous", "match_count": len(snaps)}
    return {"ok": True, "snapshot": snaps[0], "reason": None, "match_count": 1}


# ================= 增量12.2 P0-02：Local Capture Evidence Repository =================
_LOCAL_CAP_COLS = ["evidence_id", "evidence_type", "provider", "dataset", "symbol", "data_snapshot_id",
                   "data_vintage_id", "content_hash", "source_version", "adjust_method",
                   "adjust_factor_version", "schema_version", "captured_at", "fetched_at",
                   "evidence_uri", "verification_status", "verified_at", "created"]


def save_local_capture_evidence(rec) -> str:
    """写入本地采集证据（不可变；幂等；冲突抛 ValueError）。

    写入本身**不**自动 verified —— 必须经 verify_local_capture_evidence() 重新计算内容哈希通过。
    """
    _ensure()
    provider = rec.get("provider"); dataset = rec.get("dataset"); symbol = rec.get("symbol")
    dsid = rec.get("data_snapshot_id"); ch = rec.get("content_hash")
    eid = rec.get("evidence_id") or _det_id(["lce", symbol, dsid, ch])
    with _lock, _conn() as c:
        row = c.execute("SELECT %s FROM local_capture_evidence WHERE evidence_id=? OR "
                        "(symbol=? AND data_snapshot_id=? AND content_hash=?)" % ",".join(_LOCAL_CAP_COLS),
                        (eid, symbol, dsid, ch)).fetchone()
        if row is not None:
            existing = dict(zip(_LOCAL_CAP_COLS, row))
            # 增量13 P0-03：重复证据必须比较全部关键身份字段，不能只比 content_hash
            _key_fields = ("provider", "dataset", "symbol", "data_snapshot_id", "data_vintage_id",
                           "content_hash", "source_version", "adjust_method", "adjust_factor_version",
                           "schema_version", "captured_at", "fetched_at")
            _diffs = [k for k in _key_fields if str(existing.get(k)) != str(rec.get(k))]
            if _diffs:
                raise ValueError("local_capture_evidence_conflict: 关键字段不一致 %s (evidence_id=%s)" % (_diffs, eid))
            return str(existing["evidence_id"])
        c.execute("INSERT INTO local_capture_evidence(%s) VALUES(%s)" % (
            ",".join(_LOCAL_CAP_COLS), ",".join(["?"] * len(_LOCAL_CAP_COLS))),
            (eid, rec.get("evidence_type") or "local_capture", provider, dataset, symbol, dsid,
             rec.get("data_vintage_id"), ch, rec.get("source_version"), rec.get("adjust_method"),
             rec.get("adjust_factor_version"), rec.get("schema_version"), rec.get("captured_at"),
             rec.get("fetched_at"), rec.get("evidence_uri"), rec.get("verification_status") or "pending",
             rec.get("verified_at"), time.time()))
    return eid


def get_local_capture_evidence(evidence_id=None, symbol=None, data_snapshot_id=None):
    _ensure()
    with _lock, _conn() as c:
        if evidence_id:
            row = c.execute("SELECT %s FROM local_capture_evidence WHERE evidence_id=?" % ",".join(_LOCAL_CAP_COLS),
                            (evidence_id,)).fetchone()
        else:
            row = c.execute("SELECT %s FROM local_capture_evidence WHERE symbol=? AND data_snapshot_id=? "
                            "ORDER BY created DESC LIMIT 1" % ",".join(_LOCAL_CAP_COLS),
                            (symbol, data_snapshot_id)).fetchone()
    return dict(zip(_LOCAL_CAP_COLS, row)) if row else None


def list_local_capture_evidence(symbol=None):
    _ensure()
    with _lock, _conn() as c:
        if symbol:
            rows = c.execute("SELECT %s FROM local_capture_evidence WHERE symbol=? ORDER BY created"
                             % ",".join(_LOCAL_CAP_COLS), (str(symbol),)).fetchall()
        else:
            rows = c.execute("SELECT %s FROM local_capture_evidence ORDER BY created"
                             % ",".join(_LOCAL_CAP_COLS)).fetchall()
    return [dict(zip(_LOCAL_CAP_COLS, r)) for r in rows]


def verify_local_capture_evidence(evidence_id) -> dict:
    """校验本地采集证据：重算 Data Snapshot 内容哈希，与证据 content_hash / schema / adjust 比对。

    仅 hash 一致 + 关键字段齐全 → verification_status='verified'（回写）；否则 'failed'。
    **不能凭创建一条记录就自动 verified。**
    """
    _ensure()
    from . import timeutil as _tu
    ev = get_local_capture_evidence(evidence_id=evidence_id)
    if not ev:
        return {"ok": False, "reasons": ["evidence_not_found"], "verification_status": "missing"}
    reasons = []
    # 增量13 P0-03：必需身份字段缺失即不通过（不能只比 content_hash）
    for _f in ("evidence_type", "provider", "dataset", "symbol", "data_snapshot_id",
               "content_hash", "captured_at", "schema_version", "adjust_factor_version"):
        if not str(ev.get(_f) or "").strip():
            reasons.append("identity_%s_missing" % _f)
    if str(ev.get("evidence_type") or "") != "local_capture":
        reasons.append("evidence_type_not_local_capture")
    ds = get_data_snapshot_content(ev.get("data_snapshot_id"))
    if not ds:
        reasons.append("data_snapshot_missing")
    elif ds.get("symbol") and str(ds.get("symbol")) != str(ev.get("symbol")):
        reasons.append("symbol_snapshot_mismatch")
    elif ev.get("content_hash") and ds.get("content_hash") and str(ev.get("content_hash")) != str(ds.get("content_hash")):
        reasons.append("content_hash_snapshot_mismatch")
    if not ev.get("content_hash"):
        reasons.append("content_hash_missing")
    if not ev.get("captured_at"):
        reasons.append("captured_at_missing")
    if not ev.get("schema_version"):
        reasons.append("schema_version_missing")
    if not ev.get("adjust_factor_version"):
        reasons.append("adjust_factor_version_missing")
    if ds:
        for f in ("source", "adjust"):
            if ev.get(f) and ds.get(f) and str(ev.get(f)) != str(ds.get(f)):
                reasons.append("%s_mismatch" % f)
        cj = ds.get("content_json")
        if not cj:
            reasons.append("data_content_missing")
        else:
            try:
                from . import data_versioning as _dv
                rec_df = _dv.df_from_content_json(cj)
                if _dv.content_hash(rec_df) != ev.get("content_hash"):
                    reasons.append("content_hash_mismatch")
            except Exception as e:  # noqa
                reasons.append("content_hash_verify_failed:%s" % type(e).__name__)
    ok = len(reasons) == 0
    status = "verified" if ok else "failed"
    with _lock, _conn() as c:
        c.execute("UPDATE local_capture_evidence SET verification_status=?, verified_at=? WHERE evidence_id=?",
                  (status, (_tu.now_iso() if ok else None), evidence_id))
    return {"ok": ok, "reasons": reasons, "verification_status": status}


# ================= Increment 24: FORWARD_CAPTURE 支撑（append-only 审计 + 激活时间 + 标签证据） =================
def record_collector_activation(source_tz="Asia/Shanghai", process_token=None, host=None) -> dict:
    """幂等记录 Collector 首次启用时间（machine-level 一次写入，不覆盖历史）。"""
    _ensure()
    from . import timeutil as _tu
    import datetime as _dt
    with _lock, _conn() as c:
        row = c.execute("SELECT activation_at_utc, activation_at_raw, source_tz FROM collector_activation "
                        "ORDER BY created ASC LIMIT 1").fetchone()
        if row:
            return {"activation_at_utc": row[0], "activation_at_raw": row[1], "source_tz": row[2], "created_now": False}
        now = _tu.now()
        raw = now.isoformat()
        utc = now.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        aid = "ca-" + _det_id(["collector_activation", utc, host or "", process_token or ""])
        c.execute("INSERT OR IGNORE INTO collector_activation(activation_id,activation_at_utc,source_tz,"
                  "activation_at_raw,process_token,host,created) VALUES(?,?,?,?,?,?,?)",
                  (aid, utc, source_tz, raw, process_token, host, time.time()))
    return {"activation_at_utc": utc, "activation_at_raw": raw, "source_tz": source_tz, "created_now": True}


def get_collector_activation():
    """返回最早一次 collector 激活记录（dict）或 None。"""
    _ensure()
    with _lock, _conn() as c:
        row = c.execute("SELECT activation_id,activation_at_utc,source_tz,activation_at_raw,created "
                        "FROM collector_activation ORDER BY created ASC LIMIT 1").fetchone()
    if not row:
        return None
    return dict(zip(["activation_id", "activation_at_utc", "source_tz", "activation_at_raw", "created"], row))


def save_forward_oos_audit(rec: dict) -> str:
    """append-only 审计（每次判定追加一行，绝不覆盖历史）。"""
    _ensure()
    import uuid as _uuid
    audit_id = rec.get("audit_id") or ("fa-" + _uuid.uuid4().hex[:16])
    with _lock, _conn() as c:
        c.execute("INSERT INTO forward_oos_audit(audit_id,prediction_event_id,label_id,status,"
                  "reasons_json,checks_json,evidence_mode,created) VALUES(?,?,?,?,?,?,?,?)",
                  (audit_id, rec.get("prediction_event_id"), rec.get("label_id"), rec.get("status"),
                   json.dumps(rec.get("reasons") or [], ensure_ascii=False, default=str),
                   json.dumps(rec.get("checks") or {}, ensure_ascii=False, default=str),
                   rec.get("evidence_mode"), time.time()))
    return audit_id


def list_forward_oos_audit(prediction_event_id=None, label_id=None, limit=200) -> list:
    _ensure()
    where, args = [], []
    if prediction_event_id:
        where.append("prediction_event_id=?"); args.append(prediction_event_id)
    if label_id:
        where.append("label_id=?"); args.append(label_id)
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT audit_id,prediction_event_id,label_id,status,reasons_json,checks_json,"
                         "evidence_mode,created FROM forward_oos_audit" + wsql +
                         " ORDER BY created DESC LIMIT ?", args + [int(limit)]).fetchall()
    cols = ["audit_id", "prediction_event_id", "label_id", "status", "reasons_json", "checks_json", "evidence_mode", "created"]
    return [dict(zip(cols, r)) for r in rows]


def set_label_forward_evidence(label_id, *, label_availability_source, label_matured_at,
                               local_capture_evidence_id=None, prediction_event_id=None,
                               snapshot_id=None) -> bool:
    """为已存在的前向标签补写采集证据字段（只改这几列）。

    已存在的 prediction_event_id 不允许改绑；matured_at 只保留首次真实成熟时间。
    显式传入新的 snapshot/evidence 时必须替换旧值：Pending 初建时可能错误地沿用了
    预测输入快照/证据，成熟时必须换成真正包含目标日行情的新采集。
    """
    _ensure()
    with _lock, _conn() as c:
        row = c.execute("SELECT prediction_event_id FROM multitarget_labels WHERE label_id=?",
                        (label_id,)).fetchone()
        if row is None:
            return False
        old_event = str(row[0] or "")
        new_event = str(prediction_event_id or "")
        if old_event and new_event and old_event != new_event:
            raise ValueError("label_prediction_event_binding_mismatch:%s" % label_id)
        cur = c.execute(
            "UPDATE multitarget_labels SET label_availability_source=?, "
            "label_matured_at=CASE WHEN label_status='pending' THEN ? "
            "ELSE COALESCE(label_matured_at, ?) END, "
            "local_capture_evidence_id=CASE WHEN ? IS NULL THEN local_capture_evidence_id ELSE ? END, "
            "snapshot_id=CASE WHEN ? IS NULL THEN snapshot_id ELSE ? END, "
            "prediction_event_id=COALESCE(prediction_event_id, ?) WHERE label_id=?",
            (label_availability_source, label_matured_at, label_matured_at,
             local_capture_evidence_id, local_capture_evidence_id,
             snapshot_id, snapshot_id, prediction_event_id, label_id))
        return cur.rowcount > 0


# ================= Increment 24.1/24.2: FORWARD 资格真实性（可信验证写入 + 原子资格声明 + 审计一致性）=================
FORWARD_VERIFY_RULE_VERSION = "forward_capture_verify_v1"
TRUSTED_VERIFICATION_SOURCE = "trusted_verifier_run"


def _now_iso_utc():
    from . import timeutil as _tu
    try:
        return _tu.now_iso()
    except Exception:
        import datetime as _dt
        return _dt.datetime.now(_dt.timezone.utc).isoformat()


def save_forward_verification_evidence(rec) -> str:
    """公开存储入口：**只能写 UNVERIFIED**——无视调用者传入的任何 verification_source / 布尔 / verify_status。
    VERIFIED 只能由 run_and_record_forward_verification 内部在真实验证全部通过后写入；
    模块不再暴露任何 capability 或内部写入函数，普通存储接口/模块属性均无法伪造 VERIFIED。"""
    _ensure()
    import uuid as _uuid
    vid = rec.get("verification_id") or ("fv-" + _uuid.uuid4().hex[:16])
    with _lock, _conn() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO forward_verification_evidence(verification_id,symbol,data_snapshot_id,"
            "content_hash,data_version,rule_version,raw_verified,corp_verified,adjust_verified,verify_status,"
            "verification_source,verification_at,detail_json,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (vid, rec.get("symbol"), rec.get("data_snapshot_id"), rec.get("content_hash"),
             rec.get("data_version"), rec.get("rule_version"),
             0, 0, 0, "UNVERIFIED", "untrusted_caller",
             rec.get("verification_at") or _now_iso_utc(),
             json.dumps(rec.get("detail") or {}, ensure_ascii=False, default=str), time.time()))
        if cur.rowcount == 1:
            return vid
        r = c.execute("SELECT verification_id FROM forward_verification_evidence WHERE symbol=? AND "
                      "data_snapshot_id=? AND content_hash=? AND rule_version=?",
                      (rec.get("symbol"), rec.get("data_snapshot_id"), rec.get("content_hash"),
                       rec.get("rule_version"))).fetchone()
    return r[0] if r else vid


def run_and_record_forward_verification(symbol, data_snapshot_id, *, raw_df, qfq_df, hfq_df, af_df,
                                        div_df, cal_df, start, end, rule_version=None,
                                        coverage_min=0.98) -> dict:
    """唯一可信验证写入入口：实际执行 raw/公司行为/复权 验证；全通过且数据版本一致才写 VERIFIED。
    布尔值一律由验证函数结果派生，绝不接受调用者声明。"""
    _ensure()
    from . import data_versioning as _dv
    from .research import baostock_verify as _bv
    ds = get_data_snapshot(data_snapshot_id)
    if not ds:
        return {"ok": False, "reason": "data_snapshot_missing", "verification_id": None}
    try:
        hash_match = (_dv.content_hash(qfq_df) == ds.get("content_hash"))
    except Exception:
        hash_match = False
    adjust = _bv.verify_adjust_relation(raw_df, qfq_df, hfq_df, af_df)
    corp = _bv.verify_corp_actions(af_df, div_df, window=(start, end))
    prov = {"source": "baostock", "adjustflag": "3", "code": str(symbol),
            "fetched_at": time.time(), "baostock_version": None}
    rawres = _bv.verify_raw_baostock(raw_df, str(symbol), cal_df, start, end,
                                     coverage_min=coverage_min,
                                     corp_ok=(corp.get("status") == _bv.VERIFIED), provenance=prov)
    adjust_ok = (adjust.get("status") == _bv.VERIFIED)
    corp_ok = (corp.get("status") == _bv.VERIFIED)
    raw_ok = (rawres.get("status") == _bv.VERIFIED_RAW)
    all_ok = bool(adjust_ok and corp_ok and raw_ok and hash_match)
    rec = {"symbol": str(symbol), "data_snapshot_id": data_snapshot_id,
           "content_hash": ds.get("content_hash"), "data_version": ds.get("source_version"),
           "rule_version": rule_version or FORWARD_VERIFY_RULE_VERSION,
           "raw_verified": raw_ok, "corp_verified": corp_ok, "adjust_verified": adjust_ok,
           "verify_status": ("VERIFIED" if all_ok else "UNVERIFIED"),
           "verification_source": TRUSTED_VERIFICATION_SOURCE, "verification_at": _now_iso_utc(),
           "detail": {"hash_match": hash_match, "adjust": adjust, "corp": corp, "raw": rawres}}
    import uuid as _uuid
    vid = rec.get("verification_id") or ("fv-" + _uuid.uuid4().hex[:16])
    with _lock, _conn() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO forward_verification_evidence(verification_id,symbol,data_snapshot_id,"
            "content_hash,data_version,rule_version,raw_verified,corp_verified,adjust_verified,verify_status,"
            "verification_source,verification_at,detail_json,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (vid, rec.get("symbol"), rec.get("data_snapshot_id"), rec.get("content_hash"),
             rec.get("data_version"), rec.get("rule_version"),
             int(rec.get("raw_verified")), int(rec.get("corp_verified")), int(rec.get("adjust_verified")),
             rec.get("verify_status"), rec.get("verification_source"),
             rec.get("verification_at") or _now_iso_utc(),
             json.dumps(rec.get("detail") or {}, ensure_ascii=False, default=str), time.time()))
        if cur.rowcount != 1:
            _rr = c.execute("SELECT verification_id FROM forward_verification_evidence WHERE symbol=? AND "
                            "data_snapshot_id=? AND content_hash=? AND rule_version=?",
                            (rec.get("symbol"), rec.get("data_snapshot_id"), rec.get("content_hash"),
                             rec.get("rule_version"))).fetchone()
            vid = _rr[0] if _rr else vid
    return {"ok": all_ok, "verification_id": vid, "verify_status": rec["verify_status"],
            "raw_verified": raw_ok, "corp_verified": corp_ok, "adjust_verified": adjust_ok,
            "hash_match": hash_match}


def get_forward_verification_evidence(symbol=None, data_snapshot_id=None, content_hash=None, rule_version=None):
    _ensure()
    where, args = [], []
    if symbol: where.append("symbol=?"); args.append(str(symbol))
    if data_snapshot_id: where.append("data_snapshot_id=?"); args.append(str(data_snapshot_id))
    if content_hash: where.append("content_hash=?"); args.append(str(content_hash))
    if rule_version: where.append("rule_version=?"); args.append(str(rule_version))
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        row = c.execute("SELECT verification_id,symbol,data_snapshot_id,content_hash,data_version,"
                        "rule_version,raw_verified,corp_verified,adjust_verified,verify_status,"
                        "verification_source,verification_at,detail_json,created "
                        "FROM forward_verification_evidence" + wsql + " ORDER BY created DESC LIMIT 1", args).fetchone()
    if not row:
        return None
    cols = ["verification_id", "symbol", "data_snapshot_id", "content_hash", "data_version", "rule_version",
            "raw_verified", "corp_verified", "adjust_verified", "verify_status", "verification_source",
            "verification_at", "detail_json", "created"]
    d = dict(zip(cols, row))
    for k in ("raw_verified", "corp_verified", "adjust_verified"):
        d[k] = bool(d[k])
    return d


def _insert_audit_row(c, rec):
    import uuid as _uuid
    c.execute("INSERT INTO forward_oos_audit(audit_id,prediction_event_id,label_id,status,reasons_json,"
              "checks_json,evidence_mode,created) VALUES(?,?,?,?,?,?,?,?)",
              (rec.get("audit_id") or ("fa-" + _uuid.uuid4().hex[:16]),
               rec.get("prediction_event_id"), rec.get("label_id"), rec.get("status"),
               json.dumps(rec.get("reasons") or [], ensure_ascii=False, default=str),
               json.dumps(rec.get("checks") or {}, ensure_ascii=False, default=str),
               rec.get("evidence_mode"), time.time()))


def claim_and_audit_forward_oos(prediction_event_id, label_id, *, verdict_json=None, checks=None,
                                evidence_mode="FORWARD_CAPTURE") -> dict:
    """P1-02：同一 SQLite 事务内完成唯一资格声明 + 审计写入；任一失败整体回滚（异常上抛，不伪装 DUPLICATE）。"""
    _ensure()
    with _lock, _conn() as c:
        cur = c.execute("INSERT OR IGNORE INTO forward_oos_eligible(prediction_event_id,label_id,verdict_json,created) "
                        "VALUES(?,?,?,?)",
                        (prediction_event_id, label_id,
                         json.dumps(verdict_json or {}, ensure_ascii=False, default=str), time.time()))
        claimed = (cur.rowcount == 1)
        if claimed:
            status, reasons = "FORWARD_OOS_ELIGIBLE", []
        else:
            status = "BLOCKED"
            reasons = [{"code": "DUPLICATE_SAMPLE", "detail": "another valid eligibility already claimed"}]
        _insert_audit_row(c, {"prediction_event_id": prediction_event_id, "label_id": label_id,
                              "status": status, "reasons": reasons, "checks": checks,
                              "evidence_mode": evidence_mode})
    return {"claimed": claimed, "status": status, "reasons": reasons}


def claim_forward_oos_eligible(prediction_event_id, label_id, verdict_json=None) -> bool:
    """（兼容保留）单声明；主路径改用 claim_and_audit_forward_oos。"""
    _ensure()
    with _lock, _conn() as c:
        cur = c.execute("INSERT OR IGNORE INTO forward_oos_eligible(prediction_event_id,label_id,verdict_json,created) "
                        "VALUES(?,?,?,?)",
                        (prediction_event_id, label_id,
                         json.dumps(verdict_json or {}, ensure_ascii=False, default=str), time.time()))
        return cur.rowcount == 1


def get_forward_oos_eligible(prediction_event_id=None, label_id=None):
    _ensure()
    where, args = [], []
    if prediction_event_id: where.append("prediction_event_id=?"); args.append(prediction_event_id)
    if label_id: where.append("label_id=?"); args.append(label_id)
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    with _lock, _conn() as c:
        rows = c.execute("SELECT prediction_event_id,label_id,created FROM forward_oos_eligible" + wsql +
                         " ORDER BY created DESC", args).fetchall()
    return [dict(zip(["prediction_event_id", "label_id", "created"], r)) for r in rows]


def count_forward_oos_eligible():
    _ensure()
    with _lock, _conn() as c:
        return int(c.execute("SELECT COUNT(*) FROM forward_oos_eligible").fetchone()[0])
