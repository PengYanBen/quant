"""Increment 13.9c 验收测试（13.9d 更新：校准身份完整、event_model_block 新签名）。"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

import app.prediction.config as pconfig
import app.em_client as em
from app.prediction import trading_rules
from app.prediction.oos_evaluation import repository as oosrepo, schemas, pipeline
from app.prediction.calibration import store as cal_store
from app.prediction.decision import estimate_service as es
from app.prediction.models import artifact_registry as ar

FV = "fv1"
METHOD = "split_conformal_time_split"
MVER = "v2"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()
    yield
    oosrepo.reset_for_tests(); ar.reset_for_tests(); cal_store.reset_for_tests()


def _dist(base=100.0):
    return {t: {"p10": base - 2, "p25": base - 1, "p50": base, "p75": base + 1, "p90": base + 2}
            for t in ("high", "low", "close")}


def _artifact(mn="lightgbm", mv="v1", aid="A1"):
    ar.register_artifact({"artifact_id": aid, "model_name": mn, "model_version": mv,
                          "algorithm_version": "reg:quantileerror",
                          "training_cutoff": "2026-01-01T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "feature_version": FV, "artifact_purpose": "production",
                          "training_sample_count": 100})


def _add_elig_dated(symbol, horizon, mn, mv, i, date_str):
    rec = schemas.empty_record()
    rec.update({
        "prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i,
        "symbol": symbol, "horizon": horizon, "model_name": mn, "model_version": mv,
        "feature_version": FV, "calibration_version": "cv1", "model_artifact_id": "A1",
        "prediction_distribution_json": json.dumps(_dist()),
        "actual_ohlc_json": json.dumps({"high": 100.5, "low": 99.5, "close": 100.0}),
        "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
        "oos_status": schemas.OOS_VALID, "sample_date": date_str,
        "calculation_version": "oos_calculation_v1", "is_test_fixture": 0,
    })
    return oosrepo.save_evaluation(rec)


def _full_id(symbol="600000", mn="lightgbm", mv="v1", aid="A1", fv=FV, hz="T+1", cv="cv1",
             method=METHOD, mver=MVER):
    return {"symbol": symbol, "horizon": hz, "model_name": mn, "model_version": mv,
            "artifact_id": aid, "feature_version": fv, "calibration_version": cv,
            "method": method, "method_version": mver}


def test_cost_cfg_is_server_managed_default_not_user_confirmed():
    c = es._cost_cfg()
    assert c.cost_status == "server_managed_default"
    assert c.cost_status != "user_confirmed"
    m = es._cost_meta(c)
    assert m["source"] and m["confirmed_at"] is None
    src = open("scripts/real_closed_loop.py", encoding="utf-8").read()
    assert 'cost_status="server_managed_default"' in src
    assert 'cost_status="user_confirmed"' not in src


def test_calibration_time_split_disjoint_and_ordered(db):
    _artifact()
    base = dt.date(2026, 1, 1)
    for i in range(45):
        _add_elig_dated("600000", "T+1", "lightgbm", "v1", i, (base + dt.timedelta(days=i)).isoformat())
    res = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1",
                                     feature_version=FV, calibration_version="cv1")
    assert res["status"] == "OK"
    ev = res["evidence"]
    cids = set(json.loads(ev["calibration_sample_ids"]))
    vids = set(json.loads(ev["validation_sample_ids"]))
    assert cids and vids and cids.isdisjoint(vids)
    assert ev["calibration_period"].split("~")[-1] < ev["validation_period"].split("~")[0]


def test_calibration_evidence_identity_isolation(db):
    cal_store.register_evidence({**_full_id(), "status": "validated", "calibrated_coverage": 0.85,
                                 "validation_sample_count": 40})
    assert cal_store.get_calibration_evidence(**_full_id())["validated"] is True
    assert cal_store.get_calibration_evidence(**_full_id(symbol="000001")) is None
    assert cal_store.get_calibration_evidence(**_full_id(aid="A2")) is None
    assert cal_store.get_calibration_evidence(**_full_id(fv="fv2")) is None
    assert cal_store.get_calibration_evidence(**_full_id(method="other_method")) is None


def test_path_simulation_not_clipped_to_single_day_band():
    n = 120
    close = 100.0 * (1.03 ** np.arange(n))
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n).astype(str),
                       "open": close, "high": close * 1.005, "low": close * 0.995,
                       "close": close, "volume": 1e6})
    cur = float(close[-1])
    rule = trading_rules.get_rule("600000", reference_price=cur)
    targets, mae, mfe, probs, meta = es._simulate_path_dist(df, cur, 5, rule)
    assert meta["method"] == "daily_path_simulation"
    assert targets["close"]["p50"] > cur * 1.10
    assert targets["high"]["p50"] >= targets["close"]["p50"] - 1e-6


def test_real_quote_time_from_source(monkeypatch):
    monkeypatch.setattr(em, "_get_json", lambda url, params: {"data": {"f86": 1700000000}})
    qt = es._real_quote_time("600000", "1.600000")
    assert qt is not None and qt.startswith("2023")
    monkeypatch.setattr(em, "_get_json", lambda url, params: {"data": {}})
    assert es._real_quote_time("600000", "1.600000") is None


def test_event_model_no_prediction(db):
    cfg = es._cost_cfg()
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    rule = trading_rules.get_rule("600000", reference_price=10.0)
    block = es._event_model_block("lightgbm", "v1", {}, "600000", 10.0, 10.1, "main", False,
                                  cfg, rp, 30000, "2026-06-01", "2026-06-01T15:00:00", rule)
    assert block["status"] == "NO_PREDICTION"
    for l in ("T+1", "T+3", "T+5"):
        assert block["horizons"][l]["status"] == "NO_PREDICTION"
