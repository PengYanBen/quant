"""增量33 回归测试：逐模型生产状态矩阵（P1，只读、诚实）。

空库/无真实证据时的诚实性：所有目标模型必须出现；无生产制品标 NO_PRODUCTION_ARTIFACT，
无真实前向事件 forward_pit=NONE、real_events=0，绝不虚构事件/样本/制品。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

import pytest

from app.prediction import config as pconfig
from app.prediction.production import status as prod_status

_TARGET = {"statistical_mc", "lightgbm", "xgboost", "arima", "garch", "hmm", "ensemble"}


@pytest.fixture
def fresh_pred_db(tmp_path, monkeypatch):
    db = str(tmp_path / "pred.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    yield db


def test_multi_model_status_empty_db_honest(fresh_pred_db):
    res = prod_status.multi_model_status()
    assert _TARGET.issubset(set(res["models"].keys()))
    for m, d in res["models"].items():
        assert d["verdict"] in ("NO_PRODUCTION_ARTIFACT", "BLOCKED", "INSUFFICIENT", "PRODUCTION_ELIGIBLE")
        assert isinstance(d["real_events"], int)
        assert d["real_events"] == 0                 # 空库无真实前向事件
        assert d["forward_pit"] == "NONE"
        assert d["can_load_artifact"] is False       # 空库无生产制品
        assert d["verdict"] in ("NO_PRODUCTION_ARTIFACT", "BLOCKED")
    # statistical_mc 研究已实现、依赖可用
    assert res["models"]["statistical_mc"]["research_implemented"] is True
    assert res["models"]["statistical_mc"]["dependency_available"] is True


def test_multi_model_status_schema_and_fields(fresh_pred_db):
    res = prod_status.multi_model_status()
    assert res["_schema"] == "increment33_multi_model_status_v1"
    required = ("research_implemented", "dependency_available", "training_pipeline",
                "production_artifact_status", "can_load_artifact", "real_events",
                "forward_pit", "mature_labels", "oos_eligible", "calibration",
                "horizons", "verdict")
    for d in res["models"].values():
        for k in required:
            assert k in d, "missing field %s" % k
