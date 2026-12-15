"""Phase 1 · DB 迁移 / 回滚 / SQLite 事务 测试。

覆盖：增量建表、幂等、回滚（默认仅删空表，confirm 才删有数据表）、SQLite 事务回滚边界。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    phase1_store._inited[0] = False
    yield
    phase1_store._inited[0] = False


def test_migrate_creates_all_tables(db):
    from app.prediction import phase1_store
    r = phase1_store.migrate()
    assert r["ok"] is True
    assert set(phase1_store.PHASE1_TABLES) <= set(r["present"])


def test_migrate_idempotent(db):
    from app.prediction import phase1_store
    phase1_store.migrate()
    r2 = phase1_store.migrate()  # 再跑一次不报错
    assert r2["ok"] is True and set(phase1_store.PHASE1_TABLES) <= set(r2["present"])


def test_rollback_empty_then_respect_nonempty(db):
    from app.prediction import phase1_store
    phase1_store.init_phase1_tables()
    rb = phase1_store.rollback(only_if_empty=True)
    assert set(phase1_store.PHASE1_TABLES) <= set(rb["dropped"])  # 空表可删
    # 重建并写入一行日历版本
    phase1_store.init_phase1_tables()
    phase1_store.save_calendar_version({"version": "vX", "source": "test", "authoritative": True})
    rb2 = phase1_store.rollback(only_if_empty=True)
    assert any(s["table"] == "calendar_versions" for s in rb2["skipped"])  # 有数据→跳过
    rb3 = phase1_store.rollback(confirm=True)
    assert "calendar_versions" in rb3["dropped"]


def test_sqlite_transaction_rollback(db):
    """SQLite 事务：异常时回滚，未提交的插入不落盘。"""
    from app.prediction import phase1_store
    phase1_store.init_phase1_tables()
    try:
        with phase1_store._conn() as c:
            c.execute("INSERT INTO calendar_versions(version,source,coverage_start,coverage_end,authoritative,created) "
                      "VALUES('tx-boom','test',NULL,NULL,1,0)")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    with phase1_store._conn() as c:
        n = c.execute("SELECT COUNT(*) FROM calendar_versions WHERE version='tx-boom'").fetchone()[0]
    assert n == 0  # 已回滚
