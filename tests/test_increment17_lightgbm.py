"""Increment 17 — LightGBM Quantile 严格 Walk-forward 研究测试（离线，合成数据）。

覆盖规范 §十 与本轮核心不变量：
  - 训练窗口截止日期检查：training_window_end_index <= t - horizon（标签必须已成熟）；
  - 未来数据不改变过去预测（特征/训练/标签严格因果，无未来泄漏）；
  - 分位 P10<=P25<=P50<=P75<=P90 且 low<=close<=high；
  - 不同周期独立生成标签（label_date 随 horizon 变化）；
  - 与 Naive/core 使用相同评价样本集合（同一 prediction_date,horizon 集合）；
  - 无数据 → 返回空（INSUFFICIENT_DATA 语义，不伪造）；
  - 研究 artifact 与 production 隔离 + 结果与算法版本绑定；
  - 扩展窗口：训练样本数随时间不减少。
"""
import numpy as np
import pandas as pd
import pytest

from app.prediction.research import lgbm_research as L, core


def _synth(n=320, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.02, n)
    close = 10 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    openp = close * (1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2022-01-03", periods=n),
        "open": openp,
        "high": np.maximum.reduce([high, openp, close]),
        "low": np.minimum.reduce([low, openp, close]),
        "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    })


def _gen(df, **kw):
    kw.setdefault("horizons", (1, 3, 5))
    kw.setdefault("refit_interval", 10)
    kw.setdefault("min_train", 120)
    kw.setdefault("n_estimators", 25)
    return L.generate_lightgbm_samples(df, "TEST", "run1", **kw)


def test_no_leakage_training_end_before_t():
    df = _synth()
    s = _gen(df, pred_start=200, pred_end=300)
    assert s
    for x in s:
        assert x["training_window_end_index"] <= x["t_index"] - x["horizon"], \
            "训练标签必须早于预测日充足成熟（i+h<=t）"


def test_future_rows_do_not_change_past_prediction():
    """改变预测日之后的行情，不得改变该预测日的预测结果（严格因果/无未来泄漏）。"""
    df = _synth(320)
    s1 = _gen(df, horizons=(3,), pred_start=250, pred_end=290)
    df2 = df.copy()
    df2.loc[291:, ["open", "high", "low", "close"]] = (
        df2.loc[291:, ["open", "high", "low", "close"]] * 2.0)
    s2 = _gen(df2, horizons=(3,), pred_start=250, pred_end=290)
    a = next(x for x in s1 if x["t_index"] == 250)
    b = next(x for x in s2 if x["t_index"] == 250)
    assert a["pred_targets"] == b["pred_targets"]
    assert a["actual"] == b["actual"]  # t=250 的标签(t+3)也远在改变区之前


def test_quantiles_monotone_and_consistent():
    df = _synth()
    for x in _gen(df, pred_start=200, pred_end=300):
        for tgt in ("high", "low", "close"):
            q = x["pred_targets"][tgt]
            vals = [q[k] for k in ("p10", "p25", "p50", "p75", "p90")]
            assert all(vals[i] <= vals[i + 1] + 1e-6 for i in range(4)), f"{tgt} 分位非单调"
        lo, cl, hi = (x["pred_targets"]["low"]["p50"], x["pred_targets"]["close"]["p50"],
                      x["pred_targets"]["high"]["p50"])
        assert lo - 1e-6 <= cl <= hi + 1e-6


def test_horizons_independent_labels():
    df = _synth()
    s = _gen(df, pred_start=200, pred_end=300)
    assert {x["horizon"] for x in s} == {1, 3, 5}
    t0 = 250
    ld = {x["horizon"]: x["label_date"] for x in s if x["t_index"] == t0}
    assert len(ld) == 3 and len(set(ld.values())) == 3, "不同周期的标签日应不同"


def test_same_eval_set_as_naive():
    df = _synth(340)
    n = len(df)
    ps, pe = 250, n - 6
    lg = _gen(df, pred_start=ps, pred_end=pe)
    nv = core.generate_samples(df, "TEST", "run1", horizons=(1, 3, 5),
                               models=("naive",), pred_start=ps, pred_end=pe)
    lg_set = {(x["prediction_date"], x["horizon"]) for x in lg}
    nv_set = {(x["prediction_date"], x["horizon"]) for x in nv}
    assert lg_set and lg_set == nv_set, "LightGBM 与 Naive 必须使用相同评价样本集合"


def test_insufficient_data_returns_empty():
    df = _synth(150)
    s = _gen(df, horizons=(1,), pred_start=100, pred_end=140, min_train=120, n_estimators=15)
    assert s == []  # 成熟训练样本不足 → 不伪造预测


def test_research_isolation_and_version_binding():
    df = _synth()
    for x in _gen(df, pred_start=200, pred_end=260):
        assert x["model"] == "lightgbm" and x["model_family"] == "gbdt_quantile"
        assert "RESEARCH" in x["tags"] and "HISTORICAL_REPLAY" in x["tags"]
        assert x["algorithm_version"] == L.ALGORITHM_VERSION
        assert x["artifact_id"].startswith("lgbfp_")
        assert x["feature_version"] and x["strategy_version"] == L.STRATEGY_VERSION
        assert x["training_sample_count"] > 0


def test_expanding_window_training_count_non_decreasing():
    df = _synth()
    s = [x for x in _gen(df, horizons=(1,), pred_start=200, pred_end=310) if x["horizon"] == 1]
    by_t = sorted(s, key=lambda x: x["t_index"])
    # 取两次重训点的样本，后者的训练样本数应 >= 前者
    counts = [x["training_sample_count"] for x in by_t]
    assert counts[-1] >= counts[0]
