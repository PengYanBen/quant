"""第五轮增量4A · 训练链门禁闭合测试（tests/test_training_chain_gate.py）。

验证：所有正式训练入口拒绝原始 DataFrame（必须经 Strict PIT Gate 的训练矩阵）；
预测路径禁止用原始 df 训练（fail-closed）；service.train_models 在无 Strict 数据时 fail-closed，
绝不退回原始 DataFrame 训练。
"""
import os
import sys
import types

import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.models.machine_learning import gbdt
from app.prediction import strict_pit_gate as G
from app.prediction import service


def _raw_df():
    return pd.DataFrame({"date": ["2020-06-01", "2020-06-02"], "open": [10, 11], "high": [10.5, 11.5],
                         "low": [9.5, 10.5], "close": [10, 11], "volume": [1e6, 1e6],
                         "amount": [1e7, 1e7], "pct_chg": [0.0, 0.0]})


def test_train_and_persist_rejects_raw_df():
    with pytest.raises(G.StrictPITGateError):
        gbdt.train_and_persist(_raw_df(), "600519")


def test_fit_models_rejects_raw_df():
    with pytest.raises(G.StrictPITGateError):
        gbdt.fit_models(_raw_df(), "lightgbm")


def test_run_lightgbm_refuses_raw_df_training():
    r = gbdt.run_lightgbm(_raw_df(), code="600519")
    assert r.get("available") is False


def test_run_xgboost_refuses_raw_df_training():
    r = gbdt.run_xgboost(_raw_df(), code="600519")
    assert r.get("available") is False


def test_service_train_models_fail_closed(monkeypatch):
    fake_q = types.SimpleNamespace(ok=True, reason=None)
    monkeypatch.setattr(service.data_adapter, "load_history", lambda code, days=None: (_raw_df(), fake_q))
    out = service.train_models(["600519"])
    # 无 Strict 数据 → fail-closed，绝不退回原始 DataFrame 训练
    assert out["trained"]["600519"]["ok"] is False
