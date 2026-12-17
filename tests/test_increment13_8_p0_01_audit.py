"""增量13.8 · P0-01 审计语义回归测试（A/B/C/D）。

覆盖规格 P0-01-D 的 8 项：
1. 改 t+1 及以后 OHLC 不影响 t 预测输入/结果
2. 改 t+1 的 ST 状态不改变 t 规则
3. run_backtest 实际预测只用 t 及以前数据
4. run_compare 实际预测只用 t 及以前数据
5. 对 trading_rules.get_rule 的调用独立审计（必须 as-of 预测时点）
6. 训练截止日期不得晚于预测截止时间（compare 追溯元数据）
7. label_available_at 缺失时不能生成有效 OOS 样本
8. 未来标签允许出现在评估记录，但不能进入预测输入
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd

from app.prediction.backtest import walk_forward, compare
from app.prediction import security_status, trading_rules


def _frame(n=120, seed=1):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, n)
    close = 20.0 * np.exp(np.cumsum(ret))
    dates = pd.bdate_range(start="2022-01-03", periods=n).strftime("%Y-%m-%d").tolist()
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(n, 1e6), "amount": close * 1e6,
    })


def _stub_predict(sub, code, mc_sims=2000, flat_th=None, rule=None):
    q = {"p10": 1.0, "p25": 1.0, "p50": 1.0, "p75": 1.0, "p90": 1.0}
    return {"error": None, "targets": {t: dict(q) for t in ("high", "low", "close")},
            "probabilities": {"up": 0.5, "down": 0.3, "flat": 0.2},
            "baselines": {"atr_baseline": {"high": 1.0, "low": 1.0, "close": 1.0},
                          "naive": {"high": 1.0, "low": 1.0, "close": 1.0}},
            "_nrows": int(len(sub)), "_last_close": float(sub["close"].iloc[-1]),
            "_rule_id": getattr(rule, "rule_id", None)}


def _qok():
    return types.SimpleNamespace(ok=True, to_dict=lambda: {"ok": True})


def _install_status_recorder(monkeypatch):
    seen = []
    real = security_status.get_status

    def rec(code, trade_date=None, name=None):
        seen.append(str(trade_date)[:10] if trade_date else None)
        return real(code, trade_date=trade_date, name=name)

    monkeypatch.setattr(security_status, "get_status", rec)
    return seen


def test_1_future_ohlc_does_not_affect_prediction(monkeypatch):
    df = _frame()
    t = 100
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    r1, _ = walk_forward._predict_day(df, t, "600000", mc_sims=100)
    df2 = df.copy()
    df2.loc[t + 1:, ["open", "high", "low", "close"]] *= 5.0
    r2, _ = walk_forward._predict_day(df2, t, "600000", mc_sims=100)
    assert r1["_last_close"] == r2["_last_close"]
    assert r1["_nrows"] == t + 1


def test_2_future_st_does_not_change_rule(monkeypatch):
    df = _frame()
    t = 100
    future_date = str(df["date"].iloc[t + 1])
    asof = str(df["date"].iloc[t])

    def fake_status(code, trade_date=None, name=None):
        d10 = str(trade_date)[:10] if trade_date else None
        return {"board": "main", "is_st": (d10 == future_date), "is_st_known": True,
                "is_ipo": False, "is_ipo_known": True, "is_delisting": False, "is_delisting_known": True,
                "reference_price": None, "trade_date": d10, "status_source": "fake", "note": "fake"}

    monkeypatch.setattr(security_status, "get_status", fake_status)
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    r, audit = walk_forward._predict_day(df, t, "600000", mc_sims=100)
    assert audit["rule_trade_date"] == asof
    assert r["_rule_id"] == "board_main_10"  # t+1 的未来 ST 不得污染 t 规则


def test_3_run_backtest_uses_only_le_t(monkeypatch):
    df = _frame(seed=2)
    monkeypatch.setattr(walk_forward.data_adapter, "load_history", lambda code, days=None, **kw: (df, _qok()))
    monkeypatch.setattr(walk_forward.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    seen = _install_status_recorder(monkeypatch)
    days = 30
    walk_forward.run_backtest("600000", days=days, mc_sims=50)
    n = len(df)
    start = max(80, n - days - 1)
    assert seen == [str(df["date"].iloc[t]) for t in range(start, n - 1)]


def test_4_run_compare_uses_only_le_t(monkeypatch):
    df = _frame(seed=3)
    monkeypatch.setattr(compare.data_adapter, "load_history", lambda code, days=None, **kw: (df, _qok()))
    monkeypatch.setattr(compare.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(compare.runner, "predict_equity_bundle",
                        lambda sub, code, **kw: ({}, float(sub["close"].iloc[-1])))
    from app.prediction.models.machine_learning import gbdt
    monkeypatch.setattr(gbdt, "fit_models", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no-ml")))
    seen = _install_status_recorder(monkeypatch)
    days = 30
    compare.run_compare("600000", days=days, mc_sims=50, refit_interval=1)
    n = len(df)
    start = max(80, n - days - 1)
    assert seen == [str(df["date"].iloc[t]) for t in range(start, n - 1)]


def test_5_get_rule_called_as_of_prediction_time(monkeypatch):
    df = _frame(seed=4)
    monkeypatch.setattr(walk_forward.data_adapter, "load_history", lambda code, days=None, **kw: (df, _qok()))
    monkeypatch.setattr(walk_forward.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    seen = []
    real = trading_rules.get_rule

    def rec(code, trade_date=None, **kw):
        seen.append(str(trade_date)[:10] if trade_date else None)
        return real(code, trade_date=trade_date, **kw)

    monkeypatch.setattr(trading_rules, "get_rule", rec)
    days = 30
    walk_forward.run_backtest("600000", days=days, mc_sims=50)
    n = len(df)
    start = max(80, n - days - 1)
    assert seen == [str(df["date"].iloc[t]) for t in range(start, n - 1)]


def test_6_training_cutoff_not_after_prediction(monkeypatch):
    df = _frame(seed=5)
    monkeypatch.setattr(compare.data_adapter, "load_history", lambda code, days=None, **kw: (df, _qok()))
    monkeypatch.setattr(compare.repository, "save_backtest", lambda *a, **k: None)
    monkeypatch.setattr(compare.runner, "predict_equity_bundle",
                        lambda sub, code, **kw: ({}, float(sub["close"].iloc[-1])))
    from app.prediction.models.machine_learning import gbdt
    monkeypatch.setattr(gbdt, "fit_models", lambda sub, kind: object())  # 返回非空模型 → success 路径
    days = 30
    out = compare.run_compare("600000", days=days, mc_sims=50, refit_interval=1)
    n = len(df)
    last_pred = str(df["date"].iloc[n - 2])
    last_exec = str(df["date"].iloc[n - 1])
    states = out["metrics"]["_window"]["model_train_state"]
    checked = 0
    for kind, st in states.items():
        if st.get("train_status") == "success":
            checked += 1
            assert st.get("training_cutoff") == last_pred, "训练截止必须=预测时点，不得写成 t+1"
            assert st.get("training_cutoff") != last_exec
    assert checked >= 1, "应至少有一个模型走 success 路径以核验训练截止"


def test_7_label_available_missing_no_valid_oos(tmp_path, monkeypatch):
    import app.prediction.config as pconfig
    from app.prediction.oos_evaluation import repository as oosrepo, validator
    import app.prediction.prediction_events as pe
    import app.prediction.phase1_store as ps
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    oosrepo.reset_for_tests()

    ev = {"prediction_event_id": "pe-t", "symbol": "600000", "horizon": "T+1", "prediction_status": "ok",
          "prediction_cutoff": "2026-06-01T15:00:00+08:00", "input_data_snapshot_id": "ds1",
          "feature_snapshot_id": "fs1", "prediction_started_at": "2026-06-01T15:01:00+08:00",
          "prediction_completed_at": "2026-06-01T15:02:00+08:00", "feature_version": "fv1",
          "calibration_version": "cv1", "pred_distribution_json": "{}"}
    lb = {"label_id": "lb-t", "symbol": "600000", "horizon": "T+1", "anchor_date": "2026-06-01",
          "target_date": "2026-06-02", "label_status": "mature", "calculation_version": "calc1",
          "target_high": 101, "target_low": 99, "target_close": 100,
          "path_min_return_from_entry": -0.02, "path_max_return_from_entry": 0.03, "target_return": 0.01,
          "reference_return_from_anchor_close": 0.01, "executable_return_from_next_open": 0.008,
          "vendor_evidence_id": "vv1", "snapshot_id": "ds1", "price_data_version": "pdv1",
          "provider": "eastmoney", "label_available_at": None,
          "label_availability_source": "vendor_published_at"}
    one = {"high": {"p10": 1, "p25": 1, "p50": 1, "p75": 1, "p90": 1},
           "low": {"p10": 1, "p25": 1, "p50": 1, "p75": 1, "p90": 1},
           "close": {"p10": 1, "p25": 1, "p50": 1, "p75": 1, "p90": 1}}
    monkeypatch.setattr(pe, "get_prediction_event", lambda eid: ev)
    monkeypatch.setattr(pe, "get_event_distribution", lambda e: one)
    monkeypatch.setattr(pe, "classify_evidence_mode", lambda e: {"mode": "STRICT_PIT", "issues": []})
    monkeypatch.setattr(ps, "get_multitarget_label", lambda lid: lb)

    v = validator.validate(ev["prediction_event_id"], lb["label_id"])
    assert v["eligibility_status"] != "ELIGIBLE"
    assert any("label_available_at_missing" in r for r in v["eligibility_reasons"])


def test_8_future_label_for_eval_not_input(monkeypatch):
    df = _frame()
    t = 100
    monkeypatch.setattr(walk_forward, "predict_statistical", _stub_predict)
    _, audit = walk_forward._predict_day(df, t, "600000", mc_sims=100)
    assert audit["future_label_used_for_evaluation"] is True
    assert audit["future_features_used_for_prediction"] is False
    assert audit["future_security_status_used_for_prediction"] is False
    assert audit["future_rule_used_for_prediction"] is False
    assert audit["prediction_input_max_date"] == str(df["date"].iloc[t])
    assert audit["label_available_at"] is None
