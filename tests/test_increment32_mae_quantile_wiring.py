"""增量32 回归测试：MAE 风险分位（P75/P90/P95）真正接入买入/止损（P0）。

诚实声明：使用**合成 hpred/记录**验证代码逻辑（单元/合成级），不冒充真实 OOS；
真实 OOS 样本不足/跨版本时相应字段为 null 或 INSUFFICIENT。

覆盖任务书 §四 验收：
- P75 与 P90 分别传入 → 止损 stop_ref 确实不同（feasible_stop_order 与 risk_analyzer 两级）。
- 样本不足 → 不使用风险分位（analyze → INSUFFICIENT，mae=None）。
- 跨计算版本 → _mae_risk_stats 拒绝合并（分位为 None）。
- 不同模型/周期不互相借用（_load_mae_mfe_provenance_from_oos 按 symbol/horizon/model 过滤聚合）。
- 未指定 mae_quantile → 沿用平均 MAE（向后兼容，mae_is_risk_quantile=False）。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction.decision import risk_analyzer, formulas as F
from app.prediction.decision.schemas import DECISION_OK, DECISION_INSUFFICIENT
from app.prediction.oos_evaluation import aggregation_service as agg


def _hpred(p75, p90, reliable=True, consistent=True, n=40, mean=0.03):
    return {
        "horizon": "T+1", "horizon_days": 1,
        "p10": 9.0, "p25": 9.5, "p50": 10.0, "p75": 10.5, "p90": 11.0,
        "expected_mae": mean, "expected_mfe": 0.05,
        "mae_horizon": "T+1", "mae_source": "out_of_sample",
        "sample_count": n, "sample_period": "2026-01-01~2026-03-01",
        "mae_oos_status": "valid", "oos_status": "valid",
        "label_maturity_status": "mature",
        "mae_pit_qualification": "strict_pit", "pit_qualification": "strict_pit",
        "mae_calculation_version": "v1", "calculation_version": "v1",
        "mae_risk_stats": {
            "mean": mean, "p75": p75, "p90": p90, "p95": p90 + 0.01,
            "sample_count": n, "sample_period": "2026-01-01~2026-03-01",
            "calculation_version": "v1", "version_consistent": consistent,
            "quantile_reliable": reliable, "min_samples_for_quantile": 20,
        },
    }


def test_p75_vs_p90_changes_risk_mae():
    r75 = risk_analyzer.analyze(_hpred(0.04, 0.08), {"mae_quantile": "p75"})
    r90 = risk_analyzer.analyze(_hpred(0.04, 0.08), {"mae_quantile": "p90"})
    assert r75["status"] == DECISION_OK and r90["status"] == DECISION_OK
    assert r75["mae"] == 0.04 and r90["mae"] == 0.08
    assert r75["mae_is_risk_quantile"] is True and r90["mae_is_risk_quantile"] is True
    assert r75["mae_quantile_used"] == "p75" and r90["mae_quantile_used"] == "p90"


def test_p75_vs_p90_changes_stop_ref_direct():
    cfg = F.TradingCostConfig()
    kw = dict(shares=1000, buy_price=10.0, user_max_loss_amt=1000.0, vol_h=0.01,
              alpha=1.5, gap_ratio=0.0, min_stop_dist=0.0, cfg=cfg)
    s75 = F.feasible_stop_order(mae_pctl=0.04, **kw)
    s90 = F.feasible_stop_order(mae_pctl=0.08, **kw)
    assert s75["feasible"] and s90["feasible"]
    # 更大 MAE 分位 → 止损距离更大 → stop_ref 更低
    assert s75["stop_ref"] > s90["stop_ref"]


def test_insufficient_samples_no_quantile():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08, reliable=False), {"mae_quantile": "p90"})
    assert r["status"] == DECISION_INSUFFICIENT
    assert r["mae"] is None
    assert r["mae_is_risk_quantile"] is False
    assert any("insufficient" in x for x in r["reasons"])


def test_version_inconsistent_rejected_by_stats():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": 0.001 * (i + 1), "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": ("v1" if i % 2 == 0 else "v2")} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["version_consistent"] is False
    assert s["quantile_reliable"] is False
    assert s["p75"] is None and s["p90"] is None and s["p95"] is None


def test_version_consistent_single_passes():
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": 0.001 * (i + 1), "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": "v1"} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["version_consistent"] is True and s["quantile_reliable"] is True
    assert s["p75"] is not None and s["p90"] is not None


def test_version_inconsistent_through_analyze_is_insufficient():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08, consistent=False), {"mae_quantile": "p90"})
    assert r["status"] == DECISION_INSUFFICIENT and r["mae"] is None


def test_no_quantile_uses_mean_backward_compatible():
    r = risk_analyzer.analyze(_hpred(0.04, 0.08), {})   # 未指定 mae_quantile
    assert r["mae"] == 0.03                              # 沿用平均 MAE
    assert r["mae_is_risk_quantile"] is False and r["mae_quantile_used"] is None


def test_different_model_horizon_not_borrowed(monkeypatch):
    from app.prediction.decision import decision_service as ds
    from app.prediction.oos_evaluation import aggregation_service as A
    captured = {}

    def fake_aggregate(**kw):
        captured.update(kw)
        return {"status": "OK", "sample_count": 40, "sample_period": "p",
                "model_versions": ["m1"], "feature_versions": ["f1"], "evaluation_ids": ["e1"],
                "metrics": {"path_mae": 0.03, "path_mfe": 0.05, "calculation_version": "v1",
                            "path_mae_risk": {"p75": 0.04, "p90": 0.08, "sample_count": 40,
                                              "quantile_reliable": True, "version_consistent": True,
                                              "calculation_version": "v1"}}}
    monkeypatch.setattr(A, "aggregate", fake_aggregate)
    res = ds._load_mae_mfe_provenance_from_oos("600000", "T+1", model_name="m1", model_version="m1")
    # 聚合必须严格按 symbol/horizon/model 过滤，绝不跨模型/周期借用
    assert captured["symbol"] == "600000" and captured["horizon"] == "T+1"
    assert captured["model_name"] == "m1" and captured["model_version"] == "m1"
    assert res.get("mae_risk_stats", {}).get("p90") == 0.08
