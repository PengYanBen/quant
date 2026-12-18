"""增量15.5 · P0-01 源证据指纹【重算】核对 —— 真实 SQLite 集成测试。

要求：重新读取原始数据库证据，按原始 Evaluation 指纹规则重算 source evidence fingerprint，并与库中
原值比较；不一致 / 缺失 / 读取失败一律 BLOCKED。覆盖：
- 正常链路：重算与存储一致 → 放行。
- 原始 Prediction Event 被修改后 → 重算不一致 → BLOCKED。
- Label 被替换(content_hash 改动)后 → 重算不一致 → BLOCKED。
- 存储指纹被人为写错 → 重算不一致 → BLOCKED。
"""
from __future__ import annotations

import sqlite3

import pytest

import app.prediction.config as pconfig
from app.prediction import prediction_events as pe
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import repository as oosrepo
from app.prediction.decision import decision_backtest as bt
from test_increment15_4_p0_01_server_event import _build_chain


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests()
    if hasattr(pe, "_inited"):
        pe._inited.clear()
    try:
        ps._inited[0] = False
    except Exception:
        pass
    try:
        pe.init_prediction_event_tables()
    except Exception:
        pass
    ps.init_phase1_tables()
    oosrepo.init_oos_tables()
    yield


def _tamper_event_dist(eid):
    conn = sqlite3.connect(pconfig.PREDICTION_DB_PATH)
    try:
        conn.execute("UPDATE prediction_events SET pred_distribution_json=? WHERE prediction_event_id=?",
                     ('{"high":{"p50":200.0},"low":{"p50":50.0},"close":{"p50":150.0}}', eid))
        conn.commit()
    finally:
        conn.close()


def _tamper_label_hash(label_id="lb-1"):
    conn = sqlite3.connect(pconfig.PREDICTION_DB_PATH)
    try:
        conn.execute("UPDATE multitarget_labels SET content_hash=? WHERE label_id=?",
                     ("TAMPERED_HASH", label_id))
        conn.commit()
    finally:
        conn.close()


def test_recompute_positive_resolves(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    # 正常链路：重算一致 → 解析出 1 个样本（未被 recompute mismatch 拦掉）
    assert out.get("used_evidence") and len(out["used_evidence"]) == 1, out.get("excluded_reasons")


def test_event_tampered_after_eval_blocks(env):
    eid = _build_chain()
    _tamper_event_dist(eid)
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "source_evidence_fingerprint_recompute_mismatch" in str(out.get("excluded_reasons"))


def test_label_tampered_after_eval_blocks(env):
    eid = _build_chain()
    _tamper_label_hash("lb-1")
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "source_evidence_fingerprint_recompute_mismatch" in str(out.get("excluded_reasons"))


def test_stored_fp_wrong_blocks(env):
    # 存储指纹被人为写错（等价：证据被换后原指纹失效）
    eid = _build_chain(eval_over={"evidence_fingerprint": "fp-WRONG-XXXX"})
    out = bt.run_decision_backtest([eid])
    assert out["status"] == "BLOCKED"
    assert "source_evidence_fingerprint_recompute_mismatch" in str(out.get("excluded_reasons"))
