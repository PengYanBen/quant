"""增量15.5 · P0-04 source_evidence_verified 生产路径 —— 真实 SQLite 集成测试。

P0-01 重算落地后：生产入口 run_decision_backtest 的每个事件都必须先通过 _resolve_server_event 的
【重读 + 指纹重算比对 + OHLC 再核验】才会进入回测，因此 source_evidence_verified 应为 True；
而 isolated/fixture 路径未经服务端重算 → 恒 False（见 test_increment15_5_p0_04_fingerprint_split）。
"""
from __future__ import annotations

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


def test_production_path_source_verified_true(env):
    eid = _build_chain()
    out = bt.run_decision_backtest([eid])
    assert out.get("used_evidence"), out.get("excluded_reasons")
    # 生产路径事件均通过重算+OHLC再核验 → source_evidence_verified=True
    assert out["source_evidence_verified"] is True
    # 两个独立指标：B 运行指纹已生成且等于 evidence_fingerprint；长度校验独立
    assert out["backtest_input_fingerprint"] == out["evidence_fingerprint"]
    assert out["evidence_fingerprint_length_valid"] is True
