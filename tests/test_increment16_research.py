"""Increment 16 — 历史 Walk-forward 研究：针对性测试。

覆盖验收要点（离线、合成数据，不联网、不写正式库）：
 1 Walk-forward 不使用未来数据；2 周期正确生成；3 P10-P90 覆盖率；4 MAE/MFE 路径评价；
 5 买卖成交模拟；6 涨跌停/停牌；7 T+1 卖出限制；8 同日止盈止损保守处理；9 双边成本+最低佣金；
 10 整手；11 研究不污染正式库；12 无数据 INSUFFICIENT_DATA；13 可复现；14 两模型评价口径一致。
"""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from app.prediction.research import core, execution, runner, store
from app.prediction.decision import formulas as F
from app.prediction import trading_rules


def make_df(n=320, seed=1, start=10.0):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.012, n)
    close = start * np.cumprod(1 + ret)
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range("2023-01-02", periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                         "close": close, "volume": vol})


def _gen(d, code="600000", horizons=(1, 3, 5), mc_sims=300, min_train=60, ps=None, pe=None):
    return core.generate_samples(d, code, "rsrch_test", horizons=horizons,
                                 models=("statistical_mc", "naive"), mc_sims=mc_sims,
                                 min_train=min_train, pred_start=ps, pred_end=pe)


# ---- 1. Walk-forward 不使用未来数据 ----
def test_walkforward_no_future_data():
    d = make_df(320, seed=7)
    t = 200
    s1 = _gen(d, horizons=(3,), mc_sims=300, ps=t, pe=t)
    mc1 = [x for x in s1 if x["model"] == "statistical_mc"][0]["pred_targets"]
    # 篡改 t 之后（未来）的所有行
    d2 = d.copy()
    for col in ("open", "high", "low", "close"):
        d2.loc[t + 1:, col] = d2.loc[t + 1:, col] * 5.0
    s2 = _gen(d2, horizons=(3,), mc_sims=300, ps=t, pe=t)
    mc2 = [x for x in s2 if x["model"] == "statistical_mc"][0]["pred_targets"]
    assert mc1 == mc2, "预测不应受预测日之后数据影响（未来信息泄漏）"


# ---- 2. 不同预测周期正确生成 ----
def test_horizons_generated():
    d = make_df(320)
    s = _gen(d, horizons=(1, 3, 5), mc_sims=200, ps=200, pe=210)
    hs = set(x["horizon"] for x in s)
    assert hs == {1, 3, 5}
    for x in s:
        if x["model"] != "statistical_mc":
            continue
        if x["horizon"] == 1:
            assert x["algorithm_version"] == "mc_single_v1"
        else:
            assert x["algorithm_version"] == "mc_path_v2"
    # 不同 horizon 的标签日应随周期外推
    def lab(h):
        return [x["label_date"] for x in s if x["model"] == "statistical_mc" and x["horizon"] == h][0]
    assert lab(1) <= lab(3) <= lab(5)


# ---- 3. P10-P90 覆盖率计算 ----
def _fake(model, h, cur, q, actual, pred_path=None, a_max=None, a_min=None,
          pred_dir="flat", act_dir="flat"):
    return {"model": model, "horizon": h, "current_close": cur,
            "pred_targets": {"close": q, "high": dict(q), "low": dict(q)},
            "actual": {"close": actual, "high": actual, "low": actual},
            "pred_direction": pred_dir, "actual_direction": act_dir,
            "pred_path": pred_path, "actual_path_max": a_max, "actual_path_min": a_min}


def test_coverage_calc():
    q = {"p10": 9.0, "p25": 9.5, "p50": 10.0, "p75": 10.5, "p90": 11.0}
    rows = [
        _fake("statistical_mc", 1, 10.0, q, 10.2),   # inside
        _fake("statistical_mc", 1, 10.0, q, 10.4),   # inside
        _fake("statistical_mc", 1, 10.0, q, 12.0),   # outside
        _fake("statistical_mc", 1, 10.0, q, 8.0),    # outside
    ]
    acc = core.evaluate_accuracy(rows)
    e = acc["statistical_mc|T+1"]
    assert e["coverage80"] == 0.5
    assert e["n"] == 4


# ---- 4. MAE/MFE 路径评价 ----
def test_mae_mfe_path():
    q = {"p10": 9.8, "p25": 9.9, "p50": 10.0, "p75": 10.1, "p90": 10.2}
    pp = {"path_max_high_p50": 10.2, "path_min_low_p50": 9.8}  # pred mfe 0.02, pred mae 0.02
    rows = [_fake("statistical_mc", 1, 10.0, q, 10.0, pred_path=pp, a_max=10.3, a_min=9.7)]
    acc = core.evaluate_accuracy(rows)
    path = acc["statistical_mc|T+1"]["path"]
    assert abs(path["pred_mfe_mean"] - 0.02) < 1e-6
    assert abs(path["actual_mfe_mean"] - 0.03) < 1e-6
    assert abs(path["mfe_bias"] - (-0.01)) < 1e-6
    assert abs(path["mae_bias"] - (-0.01)) < 1e-6


# ---- 执行辅助：构造可控 df ----
def _exec_df(cur=10.0, entry_open=10.0, entry_hilo=None, day2=(10.0, 10.05, 9.95, 10.0),
             entry_vol=2_000_000):
    """构造 20 根 flat + 入口 + 若干退出日 的 df。t=20，cur=close[20]。"""
    n = 30
    dates = pd.bdate_range("2024-01-02", periods=n)
    closes = [cur] * n
    opens = [cur] * n
    highs = [cur] * n
    lows = [cur] * n
    vols = [2_000_000.0] * n
    # entry row 21
    eo, eh, el = entry_open, (entry_hilo[0] if entry_hilo else entry_open), (entry_hilo[1] if entry_hilo else entry_open)
    opens[21], highs[21], lows[21], vols[21] = eo, eh, el, entry_vol
    # row 22 (earliest exit for h=1)
    o2, h2, l2, c2 = day2
    opens[22], highs[22], lows[22], closes[22] = o2, h2, l2, c2
    return pd.DataFrame({"date": dates, "open": opens, "high": highs, "low": lows,
                         "close": closes, "volume": vols})


def _preds(cur, tp, stop):
    q = {"p10": stop, "p25": stop, "p50": cur, "p75": tp, "p90": tp}
    return {"close": q, "high": dict(q), "low": dict(q)}


# ---- 5. 买卖成交模拟（止盈命中） ----
def test_execution_tp():
    d = _exec_df(cur=10.0, entry_open=10.0, day2=(10.0, 10.3, 9.9, 10.1))
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    cfg = execution.default_cfg()
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.2, 9.7), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "FILLED"
    assert tr["exit_reason"] == "TP"
    assert abs(tr["exit_price"] - 10.2) < 1e-6
    assert tr["net_return"] > 0


# ---- 6a. 涨跌停（一字涨停无法买入） ----
def test_limit_up_locked_entry():
    d = _exec_df(cur=10.0, entry_open=11.0, entry_hilo=(11.0, 11.0))
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    cfg = execution.default_cfg()
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.2, 9.7), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "NO_FILL" and tr["reason"] == "limit_up_locked_at_entry"


# ---- 6b. 停牌（入口无成交） ----
def test_suspended_entry():
    d = _exec_df(cur=10.0, entry_open=10.0, entry_vol=0.0)
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    cfg = execution.default_cfg()
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.2, 9.7), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "NO_FILL" and tr["reason"] == "suspended_at_entry"


# ---- 7. T+1 卖出限制（h=1 也不能当日卖） ----
def test_t1_sell_restriction():
    # 入口日 t+1=21 无 TP/SL，h=1 → 最早 t+2=22 时间退出
    d = _exec_df(cur=10.0, entry_open=10.0, day2=(10.0, 10.05, 9.95, 10.0))
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    cfg = execution.default_cfg()
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.5, 9.5), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "FILLED" and tr["exit_reason"] == "TIME"
    exit_i = [i for i in range(len(d)) if str(d["date"].iloc[i])[:10] == tr["exit_date"]][0]
    assert exit_i >= 22  # 卖出日不早于 t+2，满足 T+1
    assert exit_i > 21   # 不能与买入日同日


# ---- 8. 同日止盈止损冲突 → 保守按止损 ----
def test_same_day_tp_sl_conservative():
    d = _exec_df(cur=10.0, entry_open=10.0, day2=(10.0, 10.3, 9.6, 10.0))  # high>=tp 且 low<=stop
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    cfg = execution.default_cfg()
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.2, 9.7), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "FILLED" and tr["exit_reason"] == "SL"


# ---- 9. 双边成本 + 最低佣金 ----
def test_costs_and_min_commission():
    cfg = execution.default_cfg()
    buy = F.order_buy_cost(100, 5.0, cfg)      # 500 元，佣金取最低 5 元
    assert buy["commission"] == cfg.commission_min == 5.0
    sell = F.order_sell_proceeds(100, 5.0, cfg)
    assert sell["stamp_tax"] > 0 and sell["commission"] >= 5.0
    pnl = F.order_net_pnl(1000, 10.0, 11.0, cfg)
    assert pnl["net_pnl"] < pnl["gross_pnl"]  # 扣双边成本后小于毛利


# ---- 10. 整手交易 ----
def test_lot_size():
    cfg = execution.default_cfg()
    shares = execution.size_by_cash(30000, 8.53, cfg)
    assert shares > 0 and shares % cfg.lot_size == 0
    assert F.order_buy_cost(shares, 8.53, cfg)["total_cost"] <= 30000 + 1e-6
    d = _exec_df(cur=10.0, entry_open=10.0, day2=(10.0, 10.3, 9.9, 10.1))
    rule = trading_rules.get_rule("600000", trade_date=str(d["date"].iloc[20])[:10], reference_price=10.0)
    tr = execution.simulate_trade(d, 20, 1, _preds(10.0, 10.2, 9.7), 10.0, rule, cfg, 30000,
                                  entry_filter=False, use_tpsl=True)
    assert tr["status"] == "FILLED" and tr["shares"] % cfg.lot_size == 0


# ---- 11. 研究数据不污染正式库 ----
def test_no_production_pollution(monkeypatch, tmp_path):
    # 统计正式 prediction.db 关键表行数（若存在）
    import sqlite3
    pdb = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "data", "prediction.db")
    before = {}
    if os.path.exists(pdb):
        con = sqlite3.connect(pdb)
        for t in ("predictions", "actuals"):
            try:
                before[t] = con.execute(f"select count(*) from {t}").fetchone()[0]
            except Exception:
                before[t] = None
        con.close()

    d = make_df(320)
    # 伪造 DataQuality
    class Q:
        ok = True; n_days = len(d); source = "eastmoney"; adjust = "qfq"
        date_min = str(d["date"].iloc[0])[:10]; date_max = str(d["date"].iloc[-1])[:10]; reason = None
    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    rdb = str(tmp_path / "research_test.db")
    rep = runner.run_research(["600000"], horizons=(1,), mc_sims=200, pred_n_dates=40,
                              cash_scenarios=(30000,), write_db=True, db_path=rdb)
    assert rep["isolation"]["writes_production"] is False
    assert os.path.exists(rdb)
    con = sqlite3.connect(rdb)
    assert con.execute("select count(*) from research_runs").fetchone()[0] >= 1
    con.close()
    # 正式库未被写入
    if before:
        con = sqlite3.connect(pdb)
        for t, v in before.items():
            if v is not None:
                assert con.execute(f"select count(*) from {t}").fetchone()[0] == v
        con.close()


# ---- 12. 无数据 → INSUFFICIENT_DATA / NO_TRADES ----
def test_insufficient_data():
    agg = execution.aggregate_trades([], {}, 30000)
    assert agg["status"] == "NO_TRADES" and agg["n_trades"] == 0
    report = {"accuracy": {}, "strategies": {}, "horizons": [1], "n_samples": 0,
              "universe": ["600000"], "data_quality": {"600000": {"ok": False}}, "mc_sims": 200}
    s = runner.build_summary(report)
    assert s["data_sufficiency"]["verdict"] == "INSUFFICIENT_FOR_REAL_TRADING"


# ---- 13. 可复现 ----
def test_reproducible():
    d = make_df(320, seed=11)
    a = _gen(d, horizons=(3,), mc_sims=200, ps=200, pe=205)
    b = _gen(d, horizons=(3,), mc_sims=200, ps=200, pe=205)
    ta = [(x["prediction_date"], x["horizon"], x["model"], x["pred_targets"]) for x in a]
    tb = [(x["prediction_date"], x["horizon"], x["model"], x["pred_targets"]) for x in b]
    assert ta == tb


# ---- 14. 两模型使用一致评价口径 ----
def test_same_eval_caliber():
    q = {"p10": 9.0, "p25": 9.5, "p50": 10.0, "p75": 10.5, "p90": 11.0}
    rows = [_fake("statistical_mc", 1, 10.0, q, 10.2, pred_path={"path_max_high_p50": 10.2, "path_min_low_p50": 9.8}, a_max=10.3, a_min=9.7),
            _fake("naive", 1, 10.0, q, 10.2, pred_path={"path_max_high_p50": 10.0, "path_min_low_p50": 10.0}, a_max=10.3, a_min=9.7)]
    acc = core.evaluate_accuracy(rows)
    keys_mc = set(acc["statistical_mc|T+1"].keys())
    keys_nv = set(acc["naive|T+1"].keys())
    assert keys_mc == keys_nv
    for k in ("close", "high", "low", "direction_accuracy", "coverage80", "path"):
        assert k in keys_mc



def test_summary_reports_metrics_but_never_ranks_best_horizon():
    report = {
        "accuracy": {
            "statistical_mc|T+1": {
                "n": 3000, "direction_accuracy": 0.56, "coverage80": 0.81,
                "close": {"mae": 0.02, "rmse": 0.03},
                "high": {"mae": 0.03, "rmse": 0.04},
                "low": {"mae": 0.025, "rmse": 0.035},
                "pinball_mean": {"close": 0.01},
            },
            "statistical_mc|T+3": {"n": 3000, "direction_accuracy": 0.52,
                                    "close": {"mae": 0.04, "rmse": 0.05}},
        },
        "strategies": {
            "statistical_mc|T+1|cash=30000": {
                "n_trades": 100, "fill_rate": 0.8, "unfilled_rate": 0.2, "unfilled_count": 25,
                "avg_net_return": 0.01, "sum_net_return": 1.0,
                "net_return_p10": -0.03, "net_return_p50": 0.008, "net_return_p90": 0.05,
                "net_pnl_p10": -900.0, "net_pnl_p50": 240.0, "net_pnl_p90": 1500.0,
                "win_rate": 0.55, "profit_factor": 1.2, "max_drawdown": 0.08,
            },
            "statistical_mc|T+3|cash=30000": {"n_trades": 80, "sum_net_return": 2.0},
        },
        "horizons": [1, 3], "n_samples": 6000, "universe": ["600000"],
        "data_quality": {"600000": {"ok": True}}, "mc_sims": 200,
    }
    summary = runner.build_summary(report)
    assert summary["best_horizon"]["selected"] is None
    assert summary["best_horizon"]["_selected"] is None
    assert summary["best_horizon"]["ranking"] == []
    assert summary["best_horizon"]["status"] == "NOT_RANKED_HISTORICAL_REPLAY"
    t1 = summary["horizon_metrics"]["T+1"]
    assert t1["status"] == "DESCRIPTIVE_ONLY"
    assert t1["rmse"] == 0.03 and t1["pinball_loss"] == {"close": 0.01}
    assert t1["fill_rate"] == 0.8 and t1["unfilled_rate"] == 0.2
    assert t1["net_return_p10"] == -0.03 and t1["net_pnl_p90"] == 1500.0
    assert t1["max_drawdown"] == 0.08 and t1["formal_forward_oos"] is False
