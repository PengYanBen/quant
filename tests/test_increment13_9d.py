"""Increment 13.9d 验收测试：校准身份安全 + 多模型交易决策闭环。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import app.prediction.config as pconfig
import app.em_client as em
from app.prediction import trading_rules
from app.prediction.calibration import store as cal_store
from app.prediction.decision import estimate_service as es
from app.prediction.models import artifact_registry as ar
from app.prediction.oos_evaluation import repository as oosrepo

FV = "fv1"
METHOD = "split_conformal_time_split"
MVER = "v2"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()


def _full_id(symbol="600000", mn="lightgbm", mv="v1", aid="A1", fv=FV, hz="T+1", cv="cv1",
             method=METHOD, mver=MVER):
    return {"symbol": symbol, "horizon": hz, "model_name": mn, "model_version": mv,
            "artifact_id": aid, "feature_version": fv, "calibration_version": cv,
            "method": method, "method_version": mver}


# ============================================================
# P0-01：校准身份缺失 fail-closed + 跨方法/特征版本隔离
# ============================================================
def test_calibration_partial_identity_fail_closed(db):
    cal_store.register_evidence({**_full_id(), "status": "validated",
                                 "calibrated_coverage": 0.85, "validation_sample_count": 25})
    # 缺 method_version → fail-closed None
    assert cal_store.get_calibration_evidence(
        symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1",
        artifact_id="A1", feature_version=FV, calibration_version="cv1", method=METHOD) is None
    # 缺 feature_version → fail-closed None
    assert cal_store.get_calibration_evidence(
        symbol="600000", horizon="T+1", model_name="lightgbm", model_version="v1",
        artifact_id="A1", calibration_version="cv1", method=METHOD, method_version=MVER) is None
    # 完整身份 → validated
    assert cal_store.get_calibration_evidence(**_full_id())["validated"] is True


def test_calibration_cross_identity_isolation(db):
    cal_store.register_evidence({**_full_id(), "status": "validated",
                                 "calibrated_coverage": 0.85, "validation_sample_count": 25})
    for kw in ({"symbol": "000001"}, {"mv": "v9"}, {"aid": "A9"},
               {"fv": "fv9"}, {"method": "other_method"}, {"mver": "v9"}):
        assert cal_store.get_calibration_evidence(**_full_id(**kw)) is None


# ============================================================
# P0-02：多制品无法唯一匹配 → AMBIGUOUS_ARTIFACT
# ============================================================
def test_artifact_ambiguous(db):
    base = {"model_name": "lightgbm", "model_version": "v1", "feature_version": FV,
            "artifact_purpose": "production", "training_cutoff": "2026-01-01T15:00:00+08:00",
            "training_dataset_fingerprint": "fp1"}
    ar.register_artifact({**base, "artifact_id": "A1"})
    ar.register_artifact({**base, "artifact_id": "A2"})
    res = ar.resolve_artifact_identity("lightgbm", "v1", purpose="production", feature_version=FV)
    assert res["status"] == "AMBIGUOUS_ARTIFACT" and res["artifact_id"] is None
    assert ar.find_artifact_by_model("lightgbm", "v1", purpose="production", feature_version=FV) is None


def test_artifact_not_found_and_ok(db):
    assert ar.resolve_artifact_identity("nomodel", "v1")["status"] == "NOT_FOUND"
    ar.register_artifact({"artifact_id": "B1", "model_name": "xgboost", "model_version": "v1",
                          "feature_version": "fvx", "artifact_purpose": "production"})
    assert ar.resolve_artifact_identity("xgboost", "v1", feature_version="fvx")["status"] == "OK"


# ============================================================
# P1-02：事件有效性选择
# ============================================================
def test_select_valid_event(monkeypatch):
    import app.prediction.prediction_events as pe
    def dist(p10=98.0):
        return json.dumps({"close": {"p10": p10, "p25": 99.0, "p50": 100.0, "p75": 101.0, "p90": 102.0}})
    failed = {"prediction_event_id": "e1", "prediction_status": "failed", "data_as_of": "2026-06-01",
              "prediction_cutoff": "2026-06-01", "pred_distribution_json": dist()}
    future = {"prediction_event_id": "e2", "prediction_status": "ok", "data_as_of": "2026-06-05",
              "prediction_cutoff": "2026-06-01", "pred_distribution_json": dist()}
    ok = {"prediction_event_id": "e3", "prediction_status": "ok", "data_as_of": "2026-06-01",
          "prediction_cutoff": "2026-06-01", "pred_distribution_json": dist()}
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))
    assert es._select_valid_event([failed, future, ok], "2026-06-01", aid=None)["prediction_event_id"] == "e3"
    assert es._select_valid_event([failed], "2026-06-01") is None
    assert es._select_valid_event([future], "2026-06-01") is None


# ============================================================
# P1-03：不可行买入不显示 OK
# ============================================================
def test_event_model_status_by_feasible(db, monkeypatch):
    import app.prediction.prediction_events as pe
    rule = trading_rules.get_rule("600000", reference_price=10.0)
    cfg = es._cost_cfg()
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    # 无事件 → NO_PREDICTION
    b0 = es._event_model_block("lightgbm", "v1", {}, "600000", 10.0, 10.1, "main", False,
                               cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    assert b0["status"] == "NO_PREDICTION"
    # 有事件但无 OOS MAE → INSUFFICIENT（不可行/证据不足，不得 OK）
    ev = {"prediction_event_id": "e9", "prediction_status": "ok", "data_as_of": "2026-06-01",
          "prediction_cutoff": "2026-06-01", "pit_status": "strict_pit_pass", "feature_version": FV,
          "pred_distribution_json": json.dumps({"close": {"p10": 9.8, "p25": 9.9, "p50": 10.0,
                                                          "p75": 10.1, "p90": 10.2}})}
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: json.loads(e["pred_distribution_json"]))
    b = es._event_model_block("lightgbm", "v1", {"T+1": [ev]}, "600000", 10.0, 10.1, "main", False,
                              cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    assert b["status"] in ("INSUFFICIENT", "NO_PREDICTION")
    assert b["status"] != "OK"


# ============================================================
# P1-04：校准证据 qhat 外扩 + 一致性
# ============================================================
def test_apply_qhat_widens_and_consistent():
    rule = trading_rules.get_rule("600000", reference_price=100.0)
    t = {"high": {"p10": 101.0, "p25": 102.0, "p50": 103.0, "p75": 104.0, "p90": 105.0},
         "low": {"p10": 95.0, "p25": 96.0, "p50": 97.0, "p75": 98.0, "p90": 99.0},
         "close": {"p10": 98.0, "p25": 99.0, "p50": 100.0, "p75": 101.0, "p90": 102.0}}
    out = es._apply_qhat(t, {"close": 2.0}, 100.0, rule)
    assert out["close"]["p10"] < 98.0 and out["close"]["p90"] > 102.0
    for k in ("p10", "p25", "p50", "p75", "p90"):
        assert out["low"][k] <= out["close"][k] <= out["high"][k]


# ============================================================
# P1-05：intraday 与 close 路径语义分离
# ============================================================
def test_path_intraday_vs_close():
    n = 120
    close = 100.0 * (1.03 ** np.arange(n))
    df_ohlc = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n).astype(str),
                            "open": close, "high": close * 1.005, "low": close * 0.995,
                            "close": close, "volume": 1e6})
    rule = trading_rules.get_rule("600000", reference_price=float(close[-1]))
    _, _, _, _, meta = es._simulate_path_dist(df_ohlc, float(close[-1]), 3, rule)
    assert meta["intraday_available"] is True
    assert meta["intraday_path_high_p50"] >= meta["close_path_high_p50"] - 1e-6
    df_close = df_ohlc.drop(columns=["high", "low"])
    _, _, _, _, meta2 = es._simulate_path_dist(df_close, float(close[-1]), 3, rule)
    assert meta2["intraday_available"] is False
    assert meta2["mae_mfe_label"] == "close_path_only"


# ============================================================
# P1-01：0 事件时不冒充真实模型结论
# ============================================================
def test_overview_basis_not_real_model_when_no_events(db, monkeypatch):
    import app.prediction.prediction_events as pe
    n = 120
    close = 100.0 * (1.005 ** np.arange(n))
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n).astype(str),
                       "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 1e6, "amount": 1e8, "pct_chg": [0.5] * n,
                       "code": ["600000"] * n, "name": ["X"] * n})
    monkeypatch.setattr(em, "kline", lambda *a, **k: df)
    monkeypatch.setattr(em, "spot_by_code", lambda: {"600000": {"price": 100.0, "pre_close": 100.0, "name": "X"}})
    monkeypatch.setattr(em, "secid", lambda c: "1.600000")
    monkeypatch.setattr(em, "_get_json", lambda u, p: {"data": {}})
    monkeypatch.setattr(pe, "list_prediction_events", lambda **k: [])
    p = es.build_center_payload("600000", 30000)
    assert p["overview"]["decision_basis"] != "real_model"
    assert p["overview"]["adopted_model"] is None or p["overview"]["adopted_model"]["model_name"] == "statistical_mc"
    assert any(m["model_name"] == "statistical_mc" and m["source"] == "computed_estimate_on_real_kline"
               for m in p["models"])
