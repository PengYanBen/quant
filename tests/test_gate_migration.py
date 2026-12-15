"""Gate A–C · 数据库迁移与兼容测试（§5）。

覆盖：空数据库初始化、重复初始化幂等、旧库（缺列）升级补列、重复 migrate 幂等。
"""
import os
import sys
import sqlite3

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _cols(db_path, table):
    c = sqlite3.connect(db_path)
    try:
        return {r[1] for r in c.execute("PRAGMA table_info(%s)" % table).fetchall()}
    finally:
        c.close()


def test_empty_db_init(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    dbp = str(tmp_path / "empty.db")
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", dbp)
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    import sqlite3 as sq
    c = sq.connect(dbp)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    c.close()
    for t in ["feature_snapshots", "multi_horizon_labels", "calendar_versions",
              "data_snapshot_metadata", "calendar_version_records"]:
        assert t in tables, "missing table %s" % t
    phase1_store._inited[0] = False


def test_repeat_init_idempotent(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    dbp = str(tmp_path / "repeat.db")
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", dbp)
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    phase1_store.init_phase1_tables()  # 第二次不应报错
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()  # 第三次（_inited 复位后）
    # 表仍存在且唯一
    import sqlite3 as sq
    c = sq.connect(dbp)
    n = c.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='feature_snapshots'").fetchone()[0]
    c.close()
    assert n == 1
    phase1_store._inited[0] = False


def test_legacy_data_snapshot_metadata_upgrade(tmp_path, monkeypatch):
    """旧库 data_snapshot_metadata 缺新列 → init 时 ALTER 补列，且不丢历史行。"""
    from app.prediction import config as pcfg, phase1_store
    dbp = str(tmp_path / "legacy.db")
    # 手工创建「旧版」data_snapshot_metadata（无 content_json 等新列）并写一行
    c = sqlite3.connect(dbp)
    c.execute("""CREATE TABLE data_snapshot_metadata(
        snapshot_id TEXT PRIMARY KEY, symbol TEXT, source TEXT, adjust TEXT,
        data_asof TEXT, fingerprint TEXT, created REAL,
        content_hash TEXT, row_count INTEGER, date_min TEXT, date_max TEXT,
        schema_version TEXT, fetched_at TEXT)""")
    c.execute("INSERT INTO data_snapshot_metadata(snapshot_id,symbol,source,adjust,data_asof,fingerprint,created) "
              "VALUES('old1','600519','test','qfq','2026-12-01','fp',0.0)")
    c.commit(); c.close()
    before = _cols(dbp, "data_snapshot_metadata")
    assert "content_json" not in before            # 升级前无新列
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", dbp)
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()              # 触发 _ensure_columns 补列
    after = _cols(dbp, "data_snapshot_metadata")
    for col in ["content_json", "source_version", "adjust_method", "adjust_factor_version"]:
        assert col in after, "missing upgraded column %s" % col
    # 历史行仍在（未被删/未被伪装成新格式）
    c = sqlite3.connect(dbp)
    row = c.execute("SELECT symbol,content_json FROM data_snapshot_metadata WHERE snapshot_id='old1'").fetchone()
    c.close()
    assert row[0] == "600519" and row[1] is None   # 旧行保留，新列为 NULL（明确标记缺失）
    phase1_store._inited[0] = False


def test_repeat_migrate_idempotent(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    dbp = str(tmp_path / "mig.db")
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", dbp)
    phase1_store._inited[0] = False
    r1 = phase1_store.migrate()
    r2 = phase1_store.migrate()
    assert r1["ok"] and r2["ok"]
    assert set(r1["present"]) == set(r2["present"])
    phase1_store._inited[0] = False
