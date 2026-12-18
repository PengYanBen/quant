"""增量15 · P0-01 模型产物登记完整性 + 第四阶段 聚合分组修复 —— 测试（隔离临时 SQLite）。"""
from __future__ import annotations

import inspect
import json

import pytest

import app.prediction.config as pconfig
import app.prediction.model_artifact_registry as mar
from app.prediction.models import runner as R
from app.prediction.oos_evaluation import aggregation_service


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    mar.reset_for_tests()
    yield
    mar.reset_for_tests()


# ---------------- P0-01：四类模型产物登记完整性 ----------------
def test_p0_01_all_four_models_roundtrip(db):
    ctx = {"feature_version": "fv1"}
    # statistical：deps + algorithm_version
    a = R._register_model_artifact("statistical_mc", {}, "v1", ctx)
    assert a["model_type"] == "STATISTICAL" and a["model_family"] == "STATISTICAL"
    assert a["dependency_versions_json"]  # 别名映射生效

    # ml：真实训练元数据必须落库（来自持久化产物 manifest）
    m = {"training_cutoff": "2026-05-30T15:00:00+08:00",
         "training_dataset_fingerprint": "fp1",
         "training_data_available_at": "2026-05-30T14:00:00+08:00"}
    b = R._register_model_artifact("lightgbm", m, "v1", ctx)
    assert b["model_type"] == "ML"
    assert b["training_cutoff"] == "2026-05-30T15:00:00+08:00"
    assert b["training_dataset_fingerprint"] == "fp1"
    assert b["training_data_available_at"] == "2026-05-30T14:00:00+08:00"

    # xgboost
    x = R._register_model_artifact("xgboost", m, "v1", ctx)
    assert x["training_dataset_fingerprint"] == "fp1"

    # ensemble：3 个真实组件 -> component_artifact_ids_json 正确映射
    comps = {"lightgbm": b["model_artifact_id"], "xgboost": x["model_artifact_id"],
             "statistical_mc": a["model_artifact_id"]}
    e = R._register_model_artifact("ensemble", {"weights": {"a": 1}}, "v1", ctx, component_ids=comps)
    assert e["component_artifact_ids_json"]
    parsed = json.loads(e["component_artifact_ids_json"])
    assert set(parsed.keys()) == {"lightgbm", "xgboost", "statistical_mc"}
    # 登记后从数据库重读一致
    again = mar.get_artifact(e["model_artifact_id"])
    assert again["component_artifact_ids_json"] == e["component_artifact_ids_json"]

    # ensemble 组件不足 3 -> 不生成看似有效的产物
    assert R._register_model_artifact("ensemble", {}, "v1", ctx, component_ids={"lightgbm": "x"}) is None


def test_p0_01_ml_without_training_meta_stays_null(db):
    # 无真实训练记录时不得用默认值伪造 -> 保持 None（正式 OOS 将被阻断，诚实）
    b = R._register_model_artifact("lightgbm", {}, "v1", {"feature_version": "fv1"})
    assert b["training_cutoff"] is None
    assert b["training_dataset_fingerprint"] is None


def test_p0_01_dependency_versions_alias_persisted(db):
    r = mar.register_artifact(model_name="xgboost", model_version="v1", model_type="ML",
                              artifact_purpose="production", dependency_versions={"xgboost": "3.2.0"},
                              parameters_hash="h")
    assert r["dependency_versions_json"]
    assert json.loads(r["dependency_versions_json"])["xgboost"] == "3.2.0"


# ---------------- 第四阶段：分组默认维度 ----------------
def test_stage4_grouped_default_includes_symbol_and_calibration():
    sig = inspect.signature(aggregation_service.aggregate_grouped)
    gb = sig.parameters["group_by"].default
    assert "symbol" in gb, gb
    assert "calibration_version" in gb, gb
