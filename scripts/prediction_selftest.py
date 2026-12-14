"""Stage2 预测模块 · 离线自检（合成数据，不依赖东财/AKShare 网络）。

覆盖：数据校验、特征、MonteCarlo、分位/价格一致性、涨跌停、回测、共形、
以及「PREDICTION_ENABLED=0 时主系统不受影响」。输出 PASS/FAIL 计数并以退出码反映。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PASS = 0
_FAIL = 0
_FAILS = []


def check(name, cond, detail=""):
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print("PASS  %s" % name)
    else:
        _FAIL += 1
        _FAILS.append(name)
        print("FAIL  %s  %s" % (name, detail))


def synth(n=400, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.018, n)
    close = 50.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.007, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.007, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range("2019-01-01", periods=n)
    return pd.DataFrame({
        "date": dates, "open": open_, "high": high, "low": low, "close": close,
        "volume": vol, "amount": vol * close,
        "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100,
    })


def main():
    from app.prediction import feature_engineering as fe
    from app.prediction.models.statistical.baseline import predict_statistical, price_limit
    from app.prediction import data_adapter
    from app.prediction.calibration.conformal import conformal_quantile
    from app.prediction import config as pconfig

    df = synth()

    # 1) 特征工程
    X = fe.build_features(df)
    check("特征列齐全", list(X.columns) == fe.FEATURE_COLUMNS)
    check("特征行数对齐", len(X) == len(df))
    tail = X.iloc[-80:]
    check("近期特征无大面积NaN(<=1列全NaN)", int(tail.isna().all().sum()) <= 1)

    # 2) 标签（无泄漏：最后一行NaN）
    Y = fe.build_labels(df)
    check("标签列齐全", list(Y.columns) == ["y_high", "y_low", "y_close"])
    check("最后一行标签为NaN(无次日)", bool(pd.isna(Y.iloc[-1]).all()))

    # 3) MonteCarlo 预测 + 不变量
    r = predict_statistical(df, "600519", mc_sims=3000)
    cur = float(df["close"].iloc[-1])
    check("预测含 high/low/close", set(r["targets"].keys()) == {"high", "low", "close"})
    check("current_close正确", abs(r["current_close"] - cur) < 0.01)
    ok_mono = True
    for tgt in ("high", "low", "close"):
        q = r["targets"][tgt]
        if not (q["p10"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p90"]):
            ok_mono = False
    check("分位数单调", ok_mono)
    ok_consist = True
    for lvl in ("p10", "p50", "p90"):
        if not (r["targets"]["low"][lvl] <= r["targets"]["close"][lvl] <= r["targets"]["high"][lvl]):
            ok_consist = False
    check("LOW<=CLOSE<=HIGH(一致性)", ok_consist)
    pr = r["probabilities"]
    check("概率和≈1", abs(pr["up"] + pr["down"] + pr["flat"] - 1.0) < 1e-6, str(pr))
    lim = price_limit("600519")
    lo_b, hi_b = cur * (1 - lim), cur * (1 + lim)
    in_band = all(lo_b - 1e-6 <= r["targets"][tgt][lvl] <= hi_b + 1e-6
                  for tgt in ("high", "low", "close") for lvl in ("p10", "p50", "p90"))
    check("预测价在涨跌停内", in_band)
    check("含ATR/naive基线", "atr_baseline" in r["baselines"] and "naive" in r["baselines"])

    # 4) 数据适配器（monkeypatch 行情）
    import app.prediction.data_adapter as da_mod
    import app.services as services_mod
    orig = services_mod.get_kline
    services_mod.get_kline = lambda *a, **k: synth(n=500, seed=3)
    try:
        df2, q = data_adapter.load_history("000001")
        check("数据校验ok", bool(q.ok), q.reason or "")
        check("数据天数记录", q.n_days == 500, str(q.n_days))
        check("数据来源/复权记录", q.source == "eastmoney" and q.adjust == "qfq")

        # 5) Walk-Forward 回测（小规模）
        from app.prediction.backtest.walk_forward import run_backtest
        bt = run_backtest("000001", days=12, mc_sims=400)
        check("回测完成", bt["status"] == "done", str(bt.get("metrics", {}).get("error")))
        m = bt["metrics"].get("statistical_mc", {})
        check("回测含statistical_MAE", m.get("close", {}).get("mae") is not None)
    finally:
        services_mod.get_kline = orig

    # 6) 共形
    cq = conformal_quantile(np.random.default_rng(1).normal(0, 1, 200), 0.2)
    check("共形分位为正数", isinstance(cq, float) and cq > 0)

    # 7) 关闭时主系统不受影响：导入 app.main（PREDICTION_ENABLED 默认 0）
    if os.environ.get("PREDICTION_ENABLED") not in ("1", "true", "on", "yes"):
        import app.main as main_mod
        paths = {getattr(rt, "path", "") for rt in main_mod.app.routes}
        check("关闭时未挂载 /api/prediction", not any(p.startswith("/api/prediction") for p in paths))
        check("关闭时主系统路由存在(/api/analyze)", "/api/analyze" in paths)
        check("关闭时主系统路由存在(/api/kline)", "/api/kline" in paths)

    # 8) api 路由前缀正确（显式导入）
    from app.prediction import api as pred_api
    check("prediction router 前缀", pred_api.router.prefix == "/api/prediction")

    # 9) 迭代2：多模型 + 融合（合成数据）
    from app.prediction.models.runner import run_all_models
    mout = run_all_models(df, "600519", mc_sims=800)
    check("多模型 statistical_mc 可用", mout.get("statistical_mc", {}).get("available") is True)
    check("多模型 arima 可用", mout.get("arima", {}).get("available") is True, str(mout.get("arima", {}).get("error", "")))
    check("多模型 garch 可用", mout.get("garch", {}).get("available") is True)
    check("多模型 hmm 可用", mout.get("hmm", {}).get("available") is True)
    check("多模型 lightgbm 可用", mout.get("lightgbm", {}).get("available") is True, str(mout.get("lightgbm", {}).get("error", "")))
    check("多模型 xgboost 可用", mout.get("xgboost", {}).get("available") is True, str(mout.get("xgboost", {}).get("error", "")))
    ens = mout.get("ensemble", {})
    check("融合可用", ens.get("available") is True)
    for mk in ("statistical_mc", "lightgbm", "xgboost", "ensemble"):
        tgt = (mout.get(mk, {}) or {}).get("targets")
        if tgt:
            ok = all(tgt["low"][l] <= tgt["close"][l] <= tgt["high"][l] for l in ("p10", "p25", "p50", "p75", "p90"))
            check("一致性 %s" % mk, ok)

    # 10) 回测扩展指标(pinball/coverage/nmae)
    services_mod.get_kline = lambda *a, **k: synth(n=320, seed=5)
    try:
        from app.prediction.backtest.walk_forward import run_backtest as _rb2
        bt2 = _rb2("000002", days=10, mc_sims=400)
        mc2 = bt2["metrics"].get("statistical_mc", {})
        check("回测含 pinball", mc2.get("close", {}).get("pinball") is not None)
        check("回测含 coverage80", mc2.get("close", {}).get("coverage80") is not None)
        check("回测含 nmae", mc2.get("close", {}).get("nmae") is not None)
    finally:
        services_mod.get_kline = orig

    # 11) actuals 回填支持
    from app.prediction import repository as _repo
    check("repository.list_predictions_full 存在", hasattr(_repo, "list_predictions_full"))

    # 12) 迭代3：多模型样本外对比(compare) + 数据裁定融合
    services_mod.get_kline = lambda *a, **k: synth(n=320, seed=9)
    try:
        from app.prediction.backtest.compare import run_compare
        cmp = run_compare("000333", days=4, mc_sims=200)
        check("compare 完成", cmp["status"] == "done", str(cmp.get("metrics", {}).get("error")))
        vv = cmp["metrics"].get("_verdict", {})
        check("compare 含 close verdict", isinstance(vv.get("close", {}).get("conclusion"), str), str(vv.get("close")))
        check("compare 含 lightgbm 指标", cmp["metrics"].get("lightgbm", {}).get("close", {}).get("mae") is not None)
        check("compare 含 ensemble 指标", cmp["metrics"].get("ensemble", {}).get("close", {}).get("mae") is not None)
    finally:
        services_mod.get_kline = orig

    print("\n==== 结果: PASS=%d FAIL=%d ====" % (_PASS, _FAIL))
    if _FAILS:
        print("失败项:", ", ".join(_FAILS))
    sys.exit(1 if _FAIL else 0)


if __name__ == "__main__":
    main()
