"""§三（本轮）：风险偏好 mae_quantile 端到端——风险分位被真正采用并进入 solve_buy_range；均值如实标注。"""
from __future__ import annotations

from app.prediction.decision import risk_analyzer as RA
from app.prediction.decision import decision_builder as db
from app.prediction.decision import formulas as F

_HPRED = {
    "horizon": "T+1",
    "expected_mae": 0.05, "expected_mfe": 0.08,
    "p10": 9.5, "p50": 10.0, "p90": 10.5,
    "mae_source": "oos", "oos_status": "valid", "mae_sample_count": 30,
    "mae_sample_period": "2026-01~2026-06", "mae_calculation_version": "calc_v1",
    "mae_horizon": "T+1", "label_maturity_status": "mature", "mae_pit_qualification": "strict_pit",
    "mae_risk_stats": {"p75": 0.065, "p90": 0.09, "p95": 0.12,
                       "version_consistent": True, "quantile_reliable": True,
                       "sample_count": 30, "calculation_version": "calc_v1",
                       "sample_period": "2026-01~2026-06"},
}


def test_quantile_used_when_requested_and_versions_match():
    r = RA.analyze(_HPRED, {"mae_quantile": "p90"}, require_provenance=True)
    assert r["mae"] == 0.09
    assert r["mae_is_risk_quantile"] is True
    assert r["mae_quantile_used"] == "p90"
    assert r["mae_calculation_version"] == "calc_v1"
    assert not r["reasons"], r["reasons"]


def test_mean_used_and_flagged_when_no_quantile():
    r = RA.analyze(_HPRED, {}, require_provenance=True)
    assert r["mae_is_risk_quantile"] is False
    assert r["mae"] == 0.05


def test_quantile_requested_but_stats_missing_is_insufficient():
    h = {k: v for k, v in _HPRED.items() if k != "mae_risk_stats"}
    r = RA.analyze(h, {"mae_quantile": "p90"})
    assert r["mae"] is None
    assert r["mae_is_risk_quantile"] is False
    assert "mae_risk_quantile_unavailable" in r["reasons"]


def test_p90_actually_reaches_solve_buy_range(monkeypatch):
    captured = {}
    orig = F.solve_buy_range

    def _cap(*a, **kw):
        captured["mae_pctl"] = kw.get("mae_pctl")
        return {"feasible": False, "reason": "captured_only"}

    monkeypatch.setattr(F, "solve_buy_range", _cap)
    risk = {"mae": 0.09, "mfe": 0.08, "volatility": 0.03, "status": "OK", "reasons": []}
    rp = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
          "gap_ratio": 0.0, "min_stop_dist": 0.03, "max_acceptable_loss_ratio": 0.08}
    hpred = {"p50": 10.0, "p10": 9.5, "p25": 9.8, "p75": 10.2, "p90": 10.5,
             "horizon_days": 1, "target_date": "2026-12-27"}
    db.build_buy(10.0, hpred, risk, rp, F.TradingCostConfig(), None, None, capital=100000)
    assert captured.get("mae_pctl") == 0.09, captured
