"""§四 MAE 风险分位回归测试（P0-01/P0-02 任务的必要配套）。

诚实声明：使用合成记录验证「分位统计/样本不足不提供分位」的代码逻辑（单元级），
不冒充真实 OOS；真实 OOS 样本不足时相应字段为 null。仅消费真实 evaluation 记录的 path_mae。
"""
import os
os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction.oos_evaluation import aggregation_service as agg


def test_percentile_linear():
    # 线性插值（等价 numpy percentile linear）
    assert agg._percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert agg._percentile([0, 100], 75) == 75.0
    assert agg._percentile([5], 90) == 5.0
    assert agg._percentile([], 50) is None


def test_mae_risk_stats_insufficient_no_quantile():
    # 5 < MIN_SAMPLES_FOR_RISK_QUANTILE → 不提供分位（不得小样本冒充风险分位），仅平均
    recs = [{"path_mae": 0.01 * i, "sample_date": "2026-01-0%d" % (i + 1)} for i in range(1, 6)]
    s = agg._mae_risk_stats(recs)
    assert s["sample_count"] == 5
    assert s["quantile_reliable"] is False
    assert s["p75"] is None and s["p90"] is None and s["p95"] is None
    assert s["mean"] is not None
    assert s["source"] == "real_oos_eligible_path_mae"


def test_mae_risk_stats_reliable_provides_ordered_quantiles():
    # >= MIN → 提供 P75/P90/P95，且有序；带 样本量/时间范围/计算版本
    n = agg.MIN_SAMPLES_FOR_RISK_QUANTILE
    recs = [{"path_mae": round(0.001 * (i + 1), 6), "sample_date": "2026-01-%02d" % ((i % 28) + 1),
             "calculation_version": "v1"} for i in range(n)]
    s = agg._mae_risk_stats(recs)
    assert s["sample_count"] == n
    assert s["quantile_reliable"] is True
    assert s["p75"] is not None and s["p90"] is not None and s["p95"] is not None
    assert s["p75"] <= s["p90"] <= s["p95"]
    assert s["calculation_version"] == "v1"
    assert s["sample_period"] is not None


def test_summarize_includes_path_mae_risk():
    recs = [{"path_mae": 0.02, "sample_date": "2026-01-01"},
            {"path_mae": 0.03, "sample_date": "2026-01-02"}]
    m = agg._summarize(recs)
    assert "path_mae_risk" in m
    assert m["path_mae_risk"]["sample_count"] == 2
    # 保留平均 MAE（与既有字段一致）
    assert m["path_mae"] is not None
