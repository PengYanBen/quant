"""Stage2 预测模块 · 离线自检（合成数据，不依赖东财/AKShare 网络）。

分两组：
  - core（必过）：只依赖主 requirements（numpy/pandas/fastapi）。缺可选模型依赖不影响本组。
  - optional（跳过而非失败）：ARIMA/GARCH/HMM/LightGBM/XGBoost/融合；对应依赖缺失则 SKIP。
并新增针对代码审查 P1 问题的回归用例（数据门禁/复权/陈旧/分位交叉/概率同源/回测透明化/涨跌停统一）。

输出 PASS/FAIL/SKIP 计数；仅当存在 FAIL 时以非零退出码反映。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PASS = 0
_FAIL = 0
_SKIP = 0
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


def skip(name, why=""):
    global _SKIP
    _SKIP += 1
    print("SKIP  %s  (%s)" % (name, why))


def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def synth(n=400, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.018, n)
    close = 50.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.007, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.007, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({
        "date": dates, "open": open_, "high": high, "low": low, "close": close,
        "volume": vol, "amount": vol * close,
        "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100,
    })


def attach(df, source="eastmoney", adjust="qfq", is_fallback=False, data_asof=None):
    df = df.copy()
    if data_asof is None:
        try:
            data_asof = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
        except Exception:
            data_asof = None
    df.attrs.update({"source": source, "adjust": adjust,
                     "is_fallback": is_fallback, "data_asof": data_asof})
    return df


def run():
    from app.prediction import feature_engineering as fe
    from app.prediction.models.statistical.baseline import predict_statistical, price_limit
    from app.prediction import data_adapter
    from app.prediction.calibration.conformal import conformal_quantile
    import app.prediction.data_adapter as da_mod
    import app.services as services_mod
    from app.prediction.models._common import build_price_targets, QuantileCrossError

    orig = services_mod.get_kline
    df = synth()

    # ================= core：特征/标签/统计基准 =================
    X = fe.build_features(df)
    check("特征列齐全", list(X.columns) == fe.FEATURE_COLUMNS)
    check("特征行数对齐", len(X) == len(df))
    check("近期特征无大面积NaN", int(X.iloc[-80:].isna().all().sum()) <= 1)

    Y = fe.build_labels(df)
    check("标签列齐全", list(Y.columns) == ["y_high", "y_low", "y_close"])
    check("最后一行标签为NaN(无次日)", bool(pd.isna(Y.iloc[-1]).all()))

    r = predict_statistical(df, "600519", mc_sims=3000)
    cur = float(df["close"].iloc[-1])
    check("预测含 high/low/close", set(r["targets"].keys()) == {"high", "low", "close"})
    check("current_close正确", abs(r["current_close"] - cur) < 0.01)
    ok_mono = all(r["targets"][t]["p10"] <= r["targets"][t]["p25"] <= r["targets"][t]["p50"]
                  <= r["targets"][t]["p75"] <= r["targets"][t]["p90"] for t in ("high", "low", "close"))
    check("分位数单调", ok_mono)
    ok_consist = all(r["targets"]["low"][l] <= r["targets"]["close"][l] <= r["targets"]["high"][l]
                     for l in ("p10", "p25", "p50", "p75", "p90"))
    check("LOW<=CLOSE<=HIGH(一致性)", ok_consist)
    pr = r["probabilities"]
    check("概率和≈1", abs(pr["up"] + pr["down"] + pr["flat"] - 1.0) < 1e-6, str(pr))
    check("P1-04 概率来自受约束样本", r["consistency"].get("probabilities_from_constrained_sample") is True)
    lim = price_limit("600519")
    lo_b, hi_b = cur * (1 - lim), cur * (1 + lim)
    in_band = all(lo_b - 1e-6 <= r["targets"][t][l] <= hi_b + 1e-6
                  for t in ("high", "low", "close") for l in ("p10", "p50", "p90"))
    check("预测价在涨跌停内", in_band)
    check("含ATR/naive基线", "atr_baseline" in r["baselines"] and "naive" in r["baselines"])

    # ================= core：trading_rules =================
    from app.prediction import trading_rules as tr
    check("涨跌停:主板10%", tr.board_limit("600519")[0] == 0.10)
    check("涨跌停:创业板20%", tr.board_limit("300750")[0] == 0.20)
    check("涨跌停:科创板20%", tr.board_limit("688981")[0] == 0.20)
    check("涨跌停:北交所30%", tr.board_limit("830799")[0] == 0.30)
    check("涨跌停:ST主板5%", tr.get_rule("600519", is_st=True).limit_up_pct == 0.05)
    check("涨跌停:IPO无限制", tr.get_rule("300750", is_ipo=True).applies_limit is False)

    # ================= core：数据适配器（正常数据，qfq 元数据）=================
    services_mod.get_kline = lambda *a, **k: attach(synth(n=500, seed=3))
    try:
        d2, q = data_adapter.load_history("000001", check_fresh=False)
        check("数据校验ok", bool(q.ok), q.reason or "")
        check("数据天数记录", q.n_days == 500, str(q.n_days))
        check("P1-02 来源/复权记录", q.source == "eastmoney" and q.adjust == "qfq")
        check("P1-02 data_asof 记录", bool(q.data_asof))
    finally:
        services_mod.get_kline = orig

    # ================= P1-01/02 回归：坏数据必须拒绝 =================
    def expect_reject(label, df_bad, check_fresh=False):
        services_mod.get_kline = lambda *a, **k: df_bad
        try:
            _d, qq = data_adapter.load_history("600000", check_fresh=check_fresh)
            check(label, (not qq.ok), "未被拒绝; reason=%s" % (qq.reason or ""))
        finally:
            services_mod.get_kline = orig

    base = synth(n=300, seed=21)
    b1 = base.copy(); b1.loc[150, "high"] = b1.loc[150, ["open", "close"]].max() * 0.9
    expect_reject("T01 high<max(o,c) 拒绝", attach(b1))
    b2 = base.copy(); b2.loc[150, "low"] = b2.loc[150, ["open", "close"]].min() * 1.1
    expect_reject("T02 low>min(o,c) 拒绝", attach(b2))
    b3 = base.copy(); b3.loc[150, "close"] = 0.0
    expect_reject("T03a 零价格 拒绝", attach(b3))
    b4 = base.copy(); b4.loc[150, "volume"] = -1.0
    expect_reject("T03b 负成交量 拒绝", attach(b4))
    b5 = base.copy(); b5.loc[150, "high"] = np.inf
    expect_reject("T03c inf 拒绝", attach(b5))
    b6 = base.copy(); b6.loc[150, "close"] = np.nan
    expect_reject("T03d NaN 拒绝", attach(b6))
    expect_reject("T04 非前复权(none) 拒绝", attach(base, source="sina", adjust="none"))
    expect_reject("T05 数据陈旧 拒绝", attach(base, data_asof="2020-01-01"), check_fresh=True)

    # ================= P1-05 回归：分位交叉超阈值 -> 抛错 =================
    cross_preds = {"close": {0.10: 0.5, 0.25: 0.3, 0.50: 0.0, 0.75: -0.3, 0.90: -0.5},
                   "high": {0.10: 0.0, 0.25: 0.1, 0.50: 0.2, 0.75: 0.3, 0.90: 0.4},
                   "low": {0.10: -0.4, 0.25: -0.3, 0.50: -0.2, 0.75: -0.1, 0.90: 0.0}}
    try:
        build_price_targets(cross_preds, 100.0, cross_tol=0.05)
        check("T07 分位交叉超阈值应抛错", False, "未抛 QuantileCrossError")
    except QuantileCrossError:
        check("T07 分位交叉超阈值应抛错", True)

    # ================= core：Walk-Forward（透明化）=================
    services_mod.get_kline = lambda *a, **k: attach(synth(n=320, seed=5))
    try:
        from app.prediction.backtest.walk_forward import run_backtest
        bt = run_backtest("000001", days=12, mc_sims=400)
        check("回测完成", bt["status"] == "done", str(bt.get("metrics", {}).get("error")))
        m = bt["metrics"].get("statistical_mc", {})
        check("回测含statistical_MAE", m.get("close", {}).get("mae") is not None)
        meta = bt["metrics"].get("_meta", {})
        check("P1-06 回测记录 planned/valid", meta.get("planned_days") is not None and meta.get("valid_days") is not None,
              str(meta))
        check("P1-06 valid_days<=planned_days", (meta.get("valid_days", 0) <= meta.get("planned_days", 0)))
        check("回测含 pinball/coverage/nmae",
              m.get("close", {}).get("pinball") is not None and m.get("close", {}).get("coverage80") is not None
              and m.get("close", {}).get("nmae") is not None)
    finally:
        services_mod.get_kline = orig

    # ================= core：共形 =================
    cq = conformal_quantile(np.random.default_rng(1).normal(0, 1, 200), 0.2)
    check("共形分位为正数", isinstance(cq, float) and cq > 0)

    # ================= core：关闭时主系统不受影响 =================
    if os.environ.get("PREDICTION_ENABLED") not in ("1", "true", "on", "yes"):
        import app.main as main_mod
        paths = {getattr(rt, "path", "") for rt in main_mod.app.routes}
        check("关闭时未挂载 /api/prediction", not any(p.startswith("/api/prediction") for p in paths))
        check("关闭时主系统路由存在(/api/analyze)", "/api/analyze" in paths)
        check("关闭时主系统路由存在(/api/kline)", "/api/kline" in paths)

    from app.prediction import api as pred_api
    check("prediction router 前缀", pred_api.router.prefix == "/api/prediction")

    # ================= core：repository actuals =================
    from app.prediction import repository as _repo
    check("repository.list_predictions_full 存在", hasattr(_repo, "list_predictions_full"))
    check("repository.upsert_actual/list_actuals 存在",
          hasattr(_repo, "upsert_actual") and hasattr(_repo, "list_actuals"))

    # ================= core：涨跌停统一作用于所有模型（runner finalize）=================
    services_mod.get_kline = orig
    from app.prediction.models.runner import run_all_models
    mout = run_all_models(synth(n=400, seed=8), "600519", mc_sims=400)
    check("runner 记录交易规则", isinstance(mout.get("_rule"), dict) and mout["_rule"].get("rule_id"))
    band_ok = True
    cu = float(synth(n=1, seed=8)["close"].iloc[0])  # 仅占位; 用真实 cur
    dd = synth(n=400, seed=8); cu = float(dd["close"].iloc[-1]); lb = cu * 0.9; hb = cu * 1.1
    for mk in ("statistical_mc", "lightgbm", "xgboost", "ensemble"):
        tgt = (mout.get(mk) or {}).get("targets")
        if tgt:
            for t in ("high", "low", "close"):
                for l in ("p10", "p50", "p90"):
                    if not (lb - 1e-6 <= tgt[t][l] <= hb + 1e-6):
                        band_ok = False
    check("P1-03 各模型均在涨跌停带内", band_ok)

    # ================= optional：进阶统计/ML（缺依赖则 SKIP）=================
    def opt(name):
        return _has(name)

    has_all = opt("statsmodels") and opt("arch") and opt("hmmlearn") and opt("lightgbm") and opt("xgboost")
    if opt("statsmodels"):
        check("optional arima 可用", (mout.get("arima") or {}).get("available") is True,
              str((mout.get("arima") or {}).get("error", "")))
    else:
        skip("optional arima", "statsmodels 未安装")
    if opt("arch"):
        check("optional garch 可用", (mout.get("garch") or {}).get("available") is True)
        check("optional egarch 可用", (mout.get("egarch") or {}).get("available") is True)
    else:
        skip("optional garch/egarch", "arch 未安装")
    if opt("hmmlearn"):
        check("optional hmm 可用", (mout.get("hmm") or {}).get("available") is True)
    else:
        skip("optional hmm", "hmmlearn 未安装")
    def _ml_primitive_ok(kind):
        # P0-01/CI：用底层训练器(_fit->—_predict_targets)验证可选 ML 依赖真实可用，
        # 不依赖 run_all_models(原始 DataFrame)（生产已 fail-closed，避免绕过 Strict PIT Gate）。
        from app.prediction.models.machine_learning import gbdt as _gbdt
        _m, _cc, _xp, _nt = _gbdt._fit(synth(n=400, seed=8), kind)
        _tg, _qm = _gbdt._predict_targets(_m, _xp, _cc)
        return (bool(_tg) and set(_tg.keys()) >= {"high", "low", "close"}
                and all(("p10" in _tg[t] and "p90" in _tg[t]) for t in ("high", "low", "close")))
    if opt("lightgbm"):
        try:
            check("optional lightgbm 可用", _ml_primitive_ok("lightgbm"))
        except Exception as _e:
            check("optional lightgbm 可用", False, "%s: %s" % (type(_e).__name__, _e))
    else:
        skip("optional lightgbm", "lightgbm 未安装")
    if opt("xgboost"):
        try:
            check("optional xgboost 可用", _ml_primitive_ok("xgboost"))
        except Exception as _e:
            check("optional xgboost 可用", False, "%s: %s" % (type(_e).__name__, _e))
    else:
        skip("optional xgboost", "xgboost 未安装")
    if has_all:
        ens = mout.get("ensemble", {})
        check("optional 融合可用", ens.get("available") is True)
        for mk in ("statistical_mc", "lightgbm", "xgboost", "ensemble"):
            tgt = (mout.get(mk) or {}).get("targets")
            if tgt:
                ok = all(tgt["low"][l] <= tgt["close"][l] <= tgt["high"][l]
                         for l in ("p10", "p25", "p50", "p75", "p90"))
                check("optional 一致性 %s" % mk, ok)
    else:
        skip("optional 融合/一致性", "部分可选依赖缺失")

    # ================= optional：compare（多模型对比 + 预指定参照裁定）=================
    if has_all:
        services_mod.get_kline = lambda *a, **k: attach(synth(n=320, seed=9))
        try:
            from app.prediction.backtest.compare import run_compare
            cmp = run_compare("000333", days=6, mc_sims=200)
            check("optional compare 完成", cmp["status"] == "done", str(cmp.get("metrics", {}).get("error")))
            vv = cmp["metrics"].get("_verdict", {}).get("close", {})
            check("optional compare close verdict", isinstance(vv.get("conclusion"), str))
            check("P1-08 verdict 用预指定参照", vv.get("reference_independent") == "statistical_mc")
        finally:
            services_mod.get_kline = orig
    else:
        skip("optional compare", "部分可选依赖缺失")

    # ================= P1 回归（本轮整改新增）=================
    # P1-01：_kline_meta 必须保存数据「真实」复权方式，不得用请求参数覆盖
    _d = synth(n=10, seed=1); _d.attrs.update({"source": "sina", "adjust": "none", "is_fallback": True})
    _meta = services_mod._kline_meta("600000", "daily", "qfq", _d)
    check("P1-01 _kline_meta 保留真实复权(none,非请求qfq)",
          _meta.get("adjust") == "none" and _meta.get("source") == "sina")

    def _reject2(label, df_bad, cf=False):
        services_mod.get_kline = lambda *a, **k: df_bad
        try:
            _dd, _qq = data_adapter.load_history("600000", check_fresh=cf)
            check(label, (not _qq.ok), "未被拒绝: %s" % (_qq.reason or ""))
        finally:
            services_mod.get_kline = orig
    _base = synth(n=300, seed=22)
    _reject2("P1-01 非白名单回退源(sina)拒绝", attach(_base, source="sina", adjust="qfq", is_fallback=True))
    _reject2("P1-01 未知来源(source=unknown) 拒绝", attach(_base, source="unknown", adjust="unknown"))

    # P1-02：get_rule 按交易日选择历史制度版本 + 状态标志
    check("P1-02 创业板 2019-06=10%", tr.get_rule("300750", trade_date="2019-06-03").limit_up_pct == 0.10)
    check("P1-02 创业板 2021-06=20%", tr.get_rule("300750", trade_date="2021-06-01").limit_up_pct == 0.20)
    check("P1-02 创业板ST=20%", tr.get_rule("300750", is_st=True).limit_up_pct == 0.20)

    # P1-03：任意外来模型分位越界 -> finalize 统一裁剪（ML/融合与统计走同一路径）
    from app.prediction.models import runner as _runner
    _dd2 = synth(n=400, seed=8); _cu = float(_dd2["close"].iloc[-1])
    _rule = tr.get_rule("600519", reference_price=_cu)
    _fake = {"available": True, "targets": {t: {k: _cu * 2.0 for k in ("p10", "p25", "p50", "p75", "p90")} for t in ("high", "low", "close")}}
    _runner._finalize_model(_fake, _cu, _rule)
    check("P1-03 越界分位经 finalize 裁剪到涨跌停带内",
          all(_fake["targets"][t]["p50"] <= _cu * 1.1 + 1e-6 for t in ("high", "low", "close")))

    # ================= P2 回归（第三批 P2-01/02/08/09）=================
    from app.prediction.calibration import conformal as _conf
    _q = _conf.conformal_qhat([(100 + (i % 5) * 2, 98, 102) for i in range(40)], alpha=0.2)
    check("P2-09 conformal_qhat 返回非负数", _q is not None and _q >= 0)
    # R5-P1-03：widen_targets 现为 fail-closed，需 rule+current_close+完整三目标；扩张后仍须满足涨跌停/一致性
    from app.prediction import trading_rules as _trw
    _cw = 100.0
    _rulew = _trw.get_rule("600519", reference_price=_cw)
    _full = {
        "high": {"p10": 100, "p25": 101, "p50": 102, "p75": 103, "p90": 104},
        "close": {"p10": 98, "p25": 99, "p50": 100, "p75": 101, "p90": 102},
        "low": {"p10": 96, "p25": 97, "p50": 98, "p75": 99, "p90": 100},
    }
    _wig = _conf.widen_targets(_full, {"close": {"80": 2.0}}, current_close=_cw, rule=_rulew)
    check("P2-09 widen_targets 外扩区间",
          _wig["close"]["p10"] == 96 and _wig["close"]["p90"] == 104 and _wig["close"]["interval_80"] == [96, 104])
    _band_ok_cal = all(90 - 1e-6 <= _wig[t][k] <= 110 + 1e-6
                       for t in ("high", "low", "close") for k in ("p10", "p25", "p50", "p75", "p90"))
    check("R5-P1-03 校准后仍在涨跌停带内且 LOW<=CLOSE<=HIGH",
          _band_ok_cal and all(_wig["low"][k] <= _wig["close"][k] <= _wig["high"][k]
                               for k in ("p10", "p25", "p50", "p75", "p90")))
    try:
        _conf.widen_targets(_full, {"close": {"80": 2.0}})  # 缺 rule/current_close 必须拒绝
        check("R5-P1-03 缺规则必须拒绝校准", False, "未抛 CalibrationError")
    except _conf.CalibrationError:
        check("R5-P1-03 缺规则必须拒绝校准", True)

    from app.prediction.models.ensemble.ensemble import build_ensemble as _be
    _s = {"available": True,
          "targets": {t: {"p10": 98, "p25": 99, "p50": 100, "p75": 101, "p90": 102} for t in ("high", "low", "close")},
          "samples": {t: list(np.random.default_rng(1).normal(100, 2, 500)) for t in ("high", "low", "close")}}
    _ml = {"available": True,
           "targets": {t: {"p10": 99, "p25": 99.5, "p50": 100.5, "p75": 101, "p90": 102} for t in ("high", "low", "close")}}
    _ens = _be({"statistical_mc": _s, "lightgbm": _ml})
    check("P2-02 样本级分布混合", _ens.get("method") == "distribution_mixture_samples")

    from app.prediction.models import persistence as _pers
    _fv = _pers.feature_version()
    check("P2-08 feature_version 稳定", _fv == _pers.feature_version() and len(_fv) > 0)
    _saved = _pers.save_bundle("TEST08", "lightgbm", _fv, "2026-01-01", {"dummy": [1, 2, 3]})
    _loaded = _pers.load_bundle("TEST08", "lightgbm", _fv, "2026-01-01")
    check("P2-08 产物 save/load round-trip", _saved is not None and _loaded == {"dummy": [1, 2, 3]})
    try:
        import shutil as _sh, os as _os3
        _sh.rmtree(_os3.path.join(_pers.config.PREDICTION_MODEL_DIR, "TEST08"), ignore_errors=True)
    except Exception:
        pass

    from app.prediction import feature_engineering as _fe2
    check("P2-01 feature_columns 含数学列",
          len(_fe2.feature_columns(include_math=True)) > len(_fe2.feature_columns()))
    if _has("statsmodels") and _has("arch") and _has("hmmlearn"):
        from app.prediction.models import math_features as _mfx
        _mfdf = _mfx.build_math_features(synth(n=170, seed=4), step=60, window=120)
        check("P2-01 数学特征末行非全 NaN", bool(_mfdf.iloc[-1].notna().any()))
    else:
        skip("P2-01 数学特征计算", "统计依赖缺失")

    # P1-01 扩展：可信前复权回退源(tencent qfq) 应放行（不再一律拒绝 fallback）
    services_mod.get_kline = lambda *a, **k: attach(_base, source="tencent", adjust="qfq", is_fallback=True)
    try:
        _dt, _qt = data_adapter.load_history("600000", check_fresh=False)
        check("P1-01 可信前复权回退源(tencent qfq) 放行", bool(_qt.ok), _qt.reason or "")
    finally:
        services_mod.get_kline = orig

    # ================= P1 回归（第三轮 P1-01/02/03）=================
    import app.em_client as _emc

    class _Resp:
        def __init__(self, js): self._js = js
        def raise_for_status(self): pass
        def json(self): return self._js
    _orig_get = _emc._session.get
    try:
        _emc._session.get = lambda *a, **k: _Resp({"data": {"sh600000": {"qfqday": [["2026-12-01", "10.0", "10.2", "10.3", "9.9", "1000"]]}}})
        _d = _emc._tencent_kline_qfq("600000")
        check("P1-01(round3) tencent qfqday 解析为 qfq",
              len(_d) == 1 and _d.attrs.get("adjust") == "qfq" and _d.attrs.get("source") == "tencent")
        _emc._session.get = lambda *a, **k: _Resp({"data": {"sh600000": {"day": [["2026-12-01", "10.0", "10.2", "10.3", "9.9", "1000"]]}}})
        _d2 = _emc._tencent_kline_qfq("600000")
        check("P1-01(round3) 仅 day 无 qfqday 不冒充qfq(空)", len(_d2) == 0)
    finally:
        _emc._session.get = _orig_get

    from app.prediction.models import runner as _rn
    from app.prediction import trading_rules as _tr3
    _cu = 10.0
    _rule = _tr3.get_rule("600519", reference_price=_cu)
    _bad = {"available": True, "targets": {"close": {"p10": float("nan"), "p25": 1, "p50": 2, "p75": 3, "p90": 4},
                                          "high": {"p10": 1, "p25": 2, "p50": 3, "p75": 4, "p90": 5},
                                          "low": {"p10": 1, "p25": 1, "p50": 1, "p75": 2, "p90": 2}}}
    _rb = _rn._finalize_model(dict(_bad), _cu, _rule)
    check("P1-03(round3) finalizer异常 fail-closed", _rb.get("available") is False and "targets" not in _rb)
    _good = {"available": True, "targets": {"close": {"p10": 9.5, "p25": 9.8, "p50": 10.0, "p75": 10.2, "p90": 10.4},
                                           "high": {"p10": 9.6, "p25": 9.9, "p50": 10.1, "p75": 10.3, "p90": 10.5},
                                           "low": {"p10": 9.4, "p25": 9.7, "p50": 9.9, "p75": 10.1, "p90": 10.3}}}
    _rg = _rn._finalize_model(dict(_good), _cu, _rule)
    check("P1-03(round3) 合法targets保持可用", _rg.get("available") is True and "targets" in _rg)

    from app.prediction import security_status as _ss3
    _ru = _tr3.get_rule("600519", trade_date="2024-06-03", status=_ss3.get_status("600519"))
    check("P1-02(round3) 历史状态未知->规则不确定", getattr(_ru, "status_uncertain", False) is True)
    check("P1-02(round3) 显式状态(无status)->不确定=False",
          getattr(_tr3.get_rule("600519", is_st=True), "status_uncertain", False) is False)

    services_mod.get_kline = lambda *a, **k: attach(synth(n=320, seed=5))
    try:
        from app.prediction.backtest.walk_forward import run_backtest as _rbt
        _bt = _rbt("000001", days=8, mc_sims=300)
        _mt = _bt["metrics"].get("_meta", {})
        check("P1-02(round3) 回测_meta含rule_status",
              ("rule_status_uncertain_days" in _mt) and (_mt.get("rule_status_incomplete") is True))
    finally:
        services_mod.get_kline = orig

    print("\n==== 结果: PASS=%d FAIL=%d SKIP=%d ====" % (_PASS, _FAIL, _SKIP))
    if _FAILS:
        print("失败项:", ", ".join(_FAILS))
    sys.exit(1 if _FAIL else 0)


if __name__ == "__main__":
    run()
