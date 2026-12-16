"""增量12.1 P1-02 回归测试：多目标标签三字段持久化 + 旧库迁移 + entry 缺失 NULL + 规则版本不可静默覆盖。

覆盖任务书 §6 数据库 4 项（#17-#20）。
"""
import os
import sys
import sqlite3

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import phase1_store as ps
from app.prediction import config as pconfig
from app.prediction import label_engine as le


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    db = str(tmp_path / "p.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    ps.init_phase1_tables()
    yield tmp_path
    ps._inited[0] = False


def _base_rec(**over):
    rec = {"label_id": "lblP", "symbol": "600000", "anchor_date": "2026-12-07", "horizon": "T+1",
           "target_date": "2026-12-08", "anchor_price": 10.0, "target_close": 11.0,
           "label_status": "mature", "price_data_version": "v1",
           "calculation_version": "mtl1", "label_schema_version": "multitarget_label_v2"}
    rec.update(over)
    return rec


def test_17_three_fields_roundtrip(fresh_db):
    rec = _base_rec(entry_price=10.0, path_max_return_from_entry=0.2,
                    path_min_return_from_entry=-0.1, calculation_rule_version="exec_entry_v2")
    ps.save_multitarget_labels([rec])
    row = [x for x in ps.list_multitarget_labels("600000") if x["label_id"] == "lblP"][0]
    assert row["path_max_return_from_entry"] == 0.2
    assert row["path_min_return_from_entry"] == -0.1
    assert row["calculation_rule_version"] == "exec_entry_v2"
    # 单条读取接口一致
    g = ps.get_multitarget_label("lblP")
    assert g["path_max_return_from_entry"] == 0.2 and g["calculation_rule_version"] == "exec_entry_v2"


def test_18_old_db_migration_adds_columns(fresh_db):
    # 模拟旧库：手工建一个缺三字段的 multitarget_labels，再 init 触发 ALTER 迁移
    db = pconfig.PREDICTION_DB_PATH
    c = sqlite3.connect(db)
    c.execute("DROP TABLE IF EXISTS multitarget_labels")
    c.execute("CREATE TABLE multitarget_labels(label_id TEXT PRIMARY KEY, symbol TEXT, anchor_date TEXT, "
              "horizon TEXT, target_date TEXT, anchor_price REAL, label_status TEXT)")
    c.execute("INSERT INTO multitarget_labels(label_id,symbol,anchor_date,horizon,target_date,anchor_price,label_status) "
              "VALUES('old1','600000','2026-12-07','T+1','2026-12-08',10.0,'mature')")
    c.commit()
    c.close()
    ps._inited[0] = False
    ps.init_phase1_tables()                          # 应 ALTER 补三列
    c = sqlite3.connect(db)
    cols = {r[1] for r in c.execute("PRAGMA table_info(multitarget_labels)").fetchall()}
    cnt = c.execute("SELECT COUNT(*) FROM multitarget_labels").fetchone()[0]
    c.close()
    assert {"path_max_return_from_entry", "path_min_return_from_entry", "calculation_rule_version"} <= cols
    assert cnt == 1                                  # 旧数据保留（迁移不丢数据）


def test_19_missing_entry_relative_null(fresh_db):
    # entry 缺失 → 依赖 entry 的路径收益字段为 NULL（不用 anchor 收盘冒充）；规则版本仍记录
    f = le.derive_strategy_fields(None, 11.0, 12.0, 9.0, 3)
    assert f["entry_price"] is None
    rec = _base_rec(entry_price=f["entry_price"],
                    path_max_return_from_entry=f["path_max_return_from_entry"],
                    path_min_return_from_entry=f["path_min_return_from_entry"],
                    calculation_rule_version=f["calculation_rule_version"])
    ps.save_multitarget_labels([rec])
    row = [x for x in ps.list_multitarget_labels("600000") if x["label_id"] == "lblP"][0]
    assert row["path_max_return_from_entry"] is None
    assert row["path_min_return_from_entry"] is None
    assert row["calculation_rule_version"] == "exec_entry_v2"


def test_20_rule_version_change_not_silently_overwritten(fresh_db):
    rec1 = _base_rec(path_max_return_from_entry=0.3, path_min_return_from_entry=-0.2,
                     calculation_rule_version="exec_entry_v2")
    ps.save_multitarget_labels([rec1])
    # 同 label_id + 同唯一键再次写入，但规则版本不同 → 应保留旧标签（不静默覆盖）
    rec2 = _base_rec(path_max_return_from_entry=0.9, path_min_return_from_entry=-0.9,
                     calculation_rule_version="exec_entry_v9")
    counts = ps.save_multitarget_labels([rec2])
    assert counts["inserted_count"] == 0 and counts["reused_count"] == 1
    row = [x for x in ps.list_multitarget_labels("600000") if x["label_id"] == "lblP"][0]
    assert row["calculation_rule_version"] == "exec_entry_v2"    # 旧标签未被静默覆盖
    assert row["path_max_return_from_entry"] == 0.3
