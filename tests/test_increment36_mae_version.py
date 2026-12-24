"""增量36 回归测试：MAE 风险分位不得用默认计算版本冒充真实版本（P0）。

覆盖任务书 §三 验收：全部同版本→分位正常；全部缺版本→BLOCKED/INSUFFICIENT；混合版本→BLOCKED；
分位版本与来源版本不一致→拒绝使用；不再出现默认版本冒充；P75/P90 确实影响止损；
正式调用链明确显示实际用的是均值还是风险分位。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction.oos_evaluation import aggregation_service as agg
from app.prediction.decision import risk_analyzer, formulas as F
from app.prediction.decision.schemas import DECISION_OK, DECISION_INSUFFICIENT


def _recs(n, version="v1"):
    return [{"path_mae": round(0.001 * (i + 1), 6),
             "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": version} for i in range(n)]


def test_stats_all_same_version_ok():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    s = agg._mae_risk_stats(_recs(n, "v1"))
    assert s["version_consistent"] is True and s["quantile_reliable"] is True
    assert s["p75"] is not None and s["p90"] is not None and s["calculation_version"] == "v1"


def test_stats_all_missing_version_blocked():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": 0.001 * (i + 1),
             "sample_date": "2026-01-%02d" % ((i % 28) + 1)} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["version_consistent"] is False and s["quantile_reliable"] is False
    assert s["p75"] is None and s["p90"] is None and s["p95"] is None
    assert s["calculation_version"] is None     # 不用默认版本冒充


def test_stats_mixed_version_blocked():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": 0.001 * (i + 1),
             "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": ("v1" if i % 2 == 0 else "v2")} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["version_consistent"] is False and s["p75"] is None and s["p90"] is None


def test_stats_partial_missing_version_blocked():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": 0.001 * (i + 1),
             "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": ("v1" if i % 3 else None)} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["version_consistent"] is False and s["p90"] is None


def test_loader_no_default_version(monkeypatch):
    from app.prediction.decision import decision_service as ds
    from app.prediction.oos_evaluation import aggregation_service as A

    def fake(**kw):
        return {"status": "OK", "sample_count": 40, "sample_period": "p",
                "model_versions": ["m1"], "feature_versions": ["f1"], "evaluation_ids": ["e1"],
                "metrics": {"path_mae": 0.03, "path_mfe": 0.05,
                            "calculation_version": "oos_calculation_v1",
                            "path_mae_risk": {"p75": None, "p90": None, "mean": 0.03,
                                              "sample_count": 40, "version_consistent": False,
                                              "quantile_reliable": False, "calculation_version": None}}}
    monkeypatch.setattr(A, "aggregate", fake)
    res = ds._load_mae_mfe_provenance_from_oos("600000", "T+1", model_name="m1", model_version="m1")
    # 外层有 calculation_version，但 path_mae_risk 无真实版本 → 不得用外层/默认字符串冒充
    assert res.get("mae_calculation_version") is None
    assert res.get("calculation_version") is None


def _hpred(p75, p90, rv="v1", prov="v1"):
    return {
        "horizon": "T+1", "horizon_days": 1,
        "p10": 9.0, "p25": 9.5, "p50": 10.0, "p75": 10.5, "p90": 11.0,
        "expected_mae": 0.03, "expected_mfe": 0.05,
        "mae_horizon": "T+1", "mae_source": "out_of_sample",
        "sample_count": 40, "sample_period": "2026-01-01~2026-03-01",
        "mae_oos_status": "valid", "oos_status": "valid", "label_maturity_status": "mature",
        "mae_pit_qualification": "strict_pit", "pit_qualification": "strict_pit",
        "mae_calculation_version": prov, "calculation_version": prov,
        "mae_risk_stats": {"mean": 0.03, "p75": p75, "p90": p90, "p95": p90 + 0.01,
                           "sample_count": 40, "sample_period": "2026-01-01~2026-03-01",
                           "calculation_version": rv, "version_consistent": True,
                           "quantile_reliable": True, "min_samples_for_quantile": 20},
    }


def test_analyze_quantile_ok_when_versions_match():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08, rv="v1", prov="v1"), {"mae_quantile": "p90"})
    assert r["status"] == DECISION_OK and r["mae"] == 0.08 and r["mae_is_risk_quantile"] is True


def test_analyze_version_mismatch_insufficient():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08, rv="v2", prov="v1"), {"mae_quantile": "p90"})
    assert r["status"] == DECISION_INSUFFICIENT and r["mae"] is None
    assert any("version_mismatch" in x for x in r["reasons"])


def test_analyze_no_quantile_is_mean_flagged():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08), {})
    assert r["mae"] == 0.03 and r["mae_is_risk_quantile"] is False and r["mae_quantile_used"] is None


def test_p75_p90_affect_stop():
    cfg = F.TradingCostConfig()
    s75 = F.feasible_stop_order(1000, 10.0, 1000.0, 0.01, mae_pctl=0.04, cfg=cfg)
    s90 = F.feasible_stop_order(1000, 10.0, 1000.0, 0.01, mae_pctl=0.08, cfg=cfg)
    assert s75["feasible"] and s90["feasible"] and s75["stop_ref"] > s90["stop_ref"]
