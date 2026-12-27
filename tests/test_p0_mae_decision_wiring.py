"""Real OOS aggregation to MAE risk-quantile buy-decision wiring tests."""
from __future__ import annotations

import pandas as pd
import pytest

from app.prediction import config as pconfig
from app.prediction import prediction_events as pe
from app.prediction.decision import estimate_service as ES
from app.prediction.decision.schemas import DECISION_INSUFFICIENT
from app.prediction.oos_evaluation import aggregation_service as agg
from app.prediction.oos_evaluation import repository as repo
from app.prediction.oos_evaluation import schemas

SYMBOL = "600000"
HORIZON = "T+1"
MODEL = "lightgbm"
VERSION = "v1"
FEATURE = "fv1"
ARTIFACT = "art-v1"
CALC = "path-mae-calc-v1"


@pytest.fixture()
def oos_db(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "oos_decision.db"))
    repo.reset_for_tests()
    pe._inited.clear()
    yield
    repo.reset_for_tests()
    pe._inited.clear()


def _seed(n=24, *, horizon=HORIZON, artifact=ARTIFACT, model_version=VERSION,
          feature=FEATURE, calculation_version=CALC, values=None, start_index=0,
          with_sample_dates=True):
    if values is None:
        values = [round(0.020 + 0.002 * i, 6) for i in range(n)]
    ids = []
    for i, mae in enumerate(values):
        j = start_index + i
        event_id = "ev-oos-%s-%s-%d" % (horizon.replace("+", ""), artifact, j)
        label_id = "lbl-oos-%s-%s-%d" % (horizon.replace("+", ""), artifact, j)
        rec = {
            "prediction_event_id": event_id, "label_id": label_id,
            "symbol": SYMBOL, "horizon": horizon,
            "model_name": MODEL, "model_version": model_version,
            "model_artifact_id": artifact, "feature_version": feature,
            "calibration_version": None,
            "eligibility_status": schemas.ELIGIBLE,
            "evaluation_status": "DONE", "oos_status": "VALID",
            "label_maturity_status": "mature", "label_status": "mature",
            "pit_status": "STRICT_PIT", "path_mae": mae, "path_mfe": 0.12,
            "calculation_version": calculation_version,
            "evaluator_version": "test-evaluator-v1",
            "is_test_fixture": 0,
            "sample_date": ((pd.Timestamp("2026-01-01") + pd.Timedelta(days=j)).strftime("%Y-%m-%d")
                            if with_sample_dates else None),
        }
        saved = repo.save_evaluation(rec)
        ids.append(saved["evaluation_id"])
    return ids


def _aggregate(**overrides):
    kw = dict(symbol=SYMBOL, horizon=HORIZON, model_name=MODEL, model_version=VERSION,
              feature_version=FEATURE, calibration_version=None, model_artifact_id=ARTIFACT,
              include_fixtures=False)
    kw.update(overrides)
    return agg.aggregate(**kw)


def _decision(quantile, oos, *, horizon=HORIZON):
    targets = {"close": {"p10": 9.60, "p25": 10.00, "p50": 10.45,
                         "p75": 10.80, "p90": 11.20}}
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.0, "min_stop_dist": 0.005, "volatility": 0.01,
          "max_acceptable_loss_ratio": 0.08, "mae_quantile": quantile}
    return ES._horizon_decision(
        horizon, 1, targets, 10.0, 10.0, "main", False, ES._cost_cfg(), rp,
        100000.0, "2026-12-25", oos.get("mae"), 0.12, MODEL, VERSION, {},
        "2026-12-24T15:10:00+08:00", mae_source="oos",
        pit_status="strict_pit", path_meta={"intraday_available": False}, oos=oos,
        feature_version=FEATURE, calibration_version=None, artifact_id=ARTIFACT,
        prediction_event_id="ev-current")


def test_real_aggregate_identity_and_p75_p90_p95_reach_buy_solver(oos_db):
    ids = _seed()
    res = _aggregate()
    assert res["status"] == "OK", res
    risk_stats = res["metrics"]["path_mae_risk"]
    assert risk_stats["sample_count"] == 24
    assert risk_stats["sample_period"] == "2026-01-01~2026-01-24"
    assert risk_stats["calculation_version"] == CALC
    assert risk_stats["quantile_reliable"] is True
    assert risk_stats["identity"]["artifact_id"] == ARTIFACT
    assert len(set(ids)) == 24

    outputs = {}
    for q in ("p75", "p90", "p95"):
        oos = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                            calibration_version=None, artifact_id=ARTIFACT)
        assert oos["status"] == "OK", oos
        hd = _decision(q, oos)
        risk = hd["risk"]
        assert risk["mae_quantile_used"] == q
        assert risk["mae_is_risk_quantile"] is True
        assert risk["mae"] == risk_stats[q]
        assert risk["mae_sample_count"] == 24
        assert risk["mae_sample_period"] == risk_stats["sample_period"]
        assert risk["mae_calculation_version"] == CALC
        assert risk["risk_reward_ratio"] is not None
        assert oos["identity"]["model_artifact_id"] == ARTIFACT
        assert oos["evaluation_ids"]
        buy = hd["buy"]
        assert buy["buy_high"] is not None, (q, buy)
        assert buy["stop_ref"] is not None
        outputs[q] = {"buy_high": buy["buy_high"], "stop": buy["stop_ref"],
                      "rr": risk["risk_reward_ratio"]}

    assert outputs["p75"]["stop"] > outputs["p90"]["stop"] > outputs["p95"]["stop"]
    assert len({v["buy_high"] for v in outputs.values()}) >= 2, outputs


def test_horizon_isolation_from_real_aggregate(oos_db):
    _seed(horizon="T+1", values=[0.02] * 24)
    _seed(horizon="T+3", values=[0.20] * 24)
    t1 = ES._model_oos(SYMBOL, "T+1", MODEL, VERSION, feature_version=FEATURE,
                       artifact_id=ARTIFACT)
    t3 = ES._model_oos(SYMBOL, "T+3", MODEL, VERSION, feature_version=FEATURE,
                       artifact_id=ARTIFACT)
    assert t1["mae_risk_stats"]["p75"] == 0.02
    assert t3["mae_risk_stats"]["p75"] == 0.20
    assert t1["identity"]["horizon"] == "T+1"
    assert t3["identity"]["horizon"] == "T+3"


def test_artifact_isolation_and_mixed_artifact_blocks(oos_db):
    _seed(artifact=ARTIFACT, values=[0.02] * 24)
    _seed(artifact="art-v2", start_index=100, values=[0.20] * 24)
    one = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                        artifact_id=ARTIFACT)
    assert one["mae_risk_stats"]["p75"] == 0.02
    assert one["identity"]["model_artifact_id"] == ARTIFACT

    mixed = _aggregate(model_artifact_id=None)
    assert mixed["identity_consistent"] is False
    blocked = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                            artifact_id=None)
    assert blocked["status"] == "INSUFFICIENT"
    assert blocked["reason"] == "mae_identity_or_artifact_inconsistent"


def test_missing_calculation_version_blocks(oos_db):
    _seed(calculation_version=None)
    oos = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                         artifact_id=ARTIFACT)
    assert oos["status"] == "INSUFFICIENT"
    assert oos["reason"] == "mae_calculation_version_missing_or_inconsistent"
    assert oos["mae_risk_stats"]["p90"] is None


def test_insufficient_mae_samples_block_selected_quantile(oos_db):
    values = [0.02 + 0.001 * i for i in range(19)] + [None]
    _seed(n=20, values=values)
    oos = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                        artifact_id=ARTIFACT)
    assert oos["status"] == "OK"
    assert oos["mae_risk_stats"]["sample_count"] == 19
    assert oos["mae_risk_stats"]["p90"] is None
    hd = _decision("p90", oos)
    assert hd["status"] == DECISION_INSUFFICIENT
    assert hd["buy"]["buy_high"] is None
    assert "mae_quantile_insufficient_samples" in (hd["risk"]["reasons"] or [])


def test_public_center_payload_uses_real_aggregate_quantile(oos_db, monkeypatch):
    _seed()
    pe.init_prediction_event_tables()
    from app.prediction.models import artifact_registry as ar
    monkeypatch.setattr(ar, "resolve_and_validate_event_artifact",
                        lambda ev, **kw: {"status": "OK", "artifact_id": ARTIFACT})
    dist = {"close": {"p10": 10.4, "p25": 10.6, "p50": 10.8, "p75": 10.9, "p90": 11.0},
            "high": {"p10": 10.5, "p50": 11.0, "p90": 11.2},
            "low": {"p10": 10.0, "p50": 10.4, "p90": 10.6}}
    pe.create_prediction_event(
        symbol=SYMBOL, horizon=HORIZON,
        prediction_started_at="2026-12-24T15:06:30+08:00",
        prediction_completed_at="2026-12-24T15:10:00+08:00",
        feature_available_at="2026-12-24T15:06:00+08:00",
        input_data_snapshot_id="ds-test-input", feature_snapshot_id="fs-test-input",
        model_name=MODEL, model_version=VERSION, feature_version=FEATURE,
        prediction_cutoff="2026-12-24T15:10:00+08:00", prediction_status="produced",
        data_fetched_at="2026-12-24T15:05:00+08:00", first_observed_at="2026-12-24T15:05:00+08:00",
        data_as_of="2026-12-24", source_record_id="ev-test-input",
        local_hash_verified=True, pred_distribution=dist,
        algo_metadata={"algorithm_version": "lgbm-v1"})

    dates = pd.bdate_range(end="2026-12-24", periods=80)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2, "low": 9.8,
                       "close": 10.0, "name": "????"})
    monkeypatch.setattr(ES.em_client, "kline", lambda *a, **k: df)
    monkeypatch.setattr(ES.em_client, "spot_by_code",
                        lambda *a, **k: {SYMBOL: {"price": 10.0, "pre_close": 10.0, "name": "????"}})
    monkeypatch.setattr(ES, "_real_quote_time", lambda *a, **k: "2026-12-25T15:00:00+08:00")
    monkeypatch.setattr(ES, "_build_rule", lambda *a, **k: ({}, False))
    monkeypatch.setattr(ES, "_statistical_block", lambda *a, **k: {
        "model_name": "statistical_mc", "model_version": "test", "artifact_id": None,
        "source": "computed_estimate_on_real_kline", "status": "ESTIMATE",
        "horizons": {label: {"target_date": None, "quantiles": None, "status": "BLOCKED",
                              "buy": None, "sell": None, "risk": None}
                     for label, _ in ES.HORIZONS},
        "oos": {"status": "BLOCKED", "sample_count": 0},
        "calibration": {"status": "nominal_uncalibrated"}, "decision_basis": "statistical_baseline"})

    payload = ES.build_center_payload(symbol=SYMBOL, capital=100000, mae_quantile="p90")
    model = next(m for m in payload["models"] if m["model_name"] == MODEL)
    hd = model["horizons"][HORIZON]
    assert hd.get("risk") is not None, hd
    assert hd["risk"]["mae_quantile_used"] == "p90"
    assert hd["risk"]["mae"] == pytest.approx(
        _aggregate()["metrics"]["path_mae_risk"]["p90"])
    assert hd["oos_provenance"]["status"] == "OK"
    assert hd["oos_provenance"]["mae_risk_stats"]["calculation_version"] == CALC



def test_missing_sample_dates_make_quantile_unreliable(oos_db):
    _seed(with_sample_dates=False)
    oos = ES._model_oos(SYMBOL, HORIZON, MODEL, VERSION, feature_version=FEATURE,
                        artifact_id=ARTIFACT)
    assert oos["status"] == "OK"
    assert oos["mae_risk_stats"]["sample_period"] is None
    assert oos["mae_risk_stats"]["sample_period_complete"] is False
    assert oos["mae_risk_stats"]["p90"] is None
    hd = _decision("p90", oos)
    assert hd["status"] == DECISION_INSUFFICIENT
    assert "mae_quantile_insufficient_samples" in (hd["risk"]["reasons"] or [])
