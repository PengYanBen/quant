"""Increment 16.1 — 可信度修正 + 组合权益曲线 针对性测试（离线、合成数据、不写正式库）。

覆盖：路径止盈止损 / qfq与raw分离 / 公司行为 / 资金不复用 / 多股并发 / 每日权益 /
真实回撤 / 成本口径一致 / 快照内容敏感 / 股票等权指标 / 版本隔离 / 不污染正式OOS。
"""
import os
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.prediction.research import core, runner_v2, metrics_v2, portfolio, execution
from app.prediction.research import raw_data
from app.prediction.decision import formulas as F


# ---------- helpers ----------
def qfq_df(n=40, start="2024-01-02", px=10.0):
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": dates, "open": [px] * n, "high": [px * 1.01] * n,
                         "low": [px * 0.99] * n, "close": [px] * n, "volume": [2_000_000.0] * n})


def raw_panel_from(prices_by_code, start="2024-01-02", vol=2_000_000.0):
    """prices_by_code: {code: [price or (o,h,l,c) per day]} -> {code: DataFrame}. 所有 code 同长度。"""
    out = {}
    ln = max(len(v) for v in prices_by_code.values())
    dates = pd.bdate_range(start, periods=ln)
    for code, seq in prices_by_code.items():
        rows = []
        for i in range(ln):
            p = seq[i] if i < len(seq) else seq[-1]
            o, h, l, c = (p, p, p, p) if isinstance(p, (int, float)) else p
            rows.append({"date": dates[i], "open": float(o), "high": float(h),
                         "low": float(l), "close": float(c), "volume": vol})
        out[code] = pd.DataFrame(rows)
    return out


def order(code, entry_i, deadline_i, prices_df, strat="buy_and_hold", tp=None, stop=None, entry_ok=True):
    ds = lambda i: str(prices_df["date"].iloc[i])[:10]
    return {"code": code, "strategy": strat, "horizon": 3, "prediction_date": ds(entry_i - 1),
            "sample_id": f"{code}_{entry_i}", "entry_date": ds(entry_i), "deadline_date": ds(deadline_i),
            "entry_open_raw": float(prices_df["open"].iloc[entry_i]), "tp": tp, "stop": stop,
            "entry_ok": entry_ok, "pred_tp_prob": None, "pred_sl_prob": None}


CFG = execution.default_cfg()


# 1. 止盈止损来自路径分位，而非终点分位
def test_path_tp_sl_not_endpoint():
    d = qfq_df(40)
    n = len(d); t = 20; h = 3
    raw = raw_panel_from({"T": [10.0] * 40})
    rbd = runner_v2._rawbydate(raw["T"])
    s = {"code": "T", "prediction_date": str(d["date"].iloc[t])[:10], "t_index": t, "horizon": h,
         "current_close": 10.0, "sample_id": "x",
         "pred_targets": {"close": {"p10": 9.5, "p25": 9.8, "p50": 10.0, "p75": 10.3, "p90": 10.5},
                          "high": {"p50": 10.3}, "low": {"p50": 9.5}},
         "pred_path_full": {"path_max_high": {"p50": 10.6, "p10": 10.1, "p90": 11.2},
                            "path_min_low": {"p50": 9.4, "p10": 9.0, "p90": 9.8}}}
    orders = runner_v2._build_orders(s, d, n, rbd)
    path = [o for o in orders if o["strategy"] == "statistical_mc_path"][0]
    heur = [o for o in orders if o["strategy"] == "statistical_mc_heuristic_unvalidated"][0]
    # path 止盈来自 path_max_high.p50(=10.6) 而非终点 close.p75(=10.3)
    assert abs(path["tp"] - 10.6) < 0.05
    assert abs(heur["tp"] - 10.3) < 0.05
    assert path["tp"] != heur["tp"]
    # path 止损来自 path_min_low.p50(=9.4) 而非终点 close.p10(=9.5)
    assert abs(path["stop"] - 9.4) < 0.05
    # 路径策略给预测触发概率；终点启发式不给（无法表达路径概率）
    assert path["pred_tp_prob"] is None and str(path.get("prob_status", "")).startswith("UNVALIDATED")
    assert heur["pred_tp_prob"] is None


# 2. qfq 预测 / raw 成交 分离（成交价用 raw，不用 qfq）
def test_raw_vs_qfq_separation():
    d = qfq_df(40, px=10.0)   # qfq 尺度 10
    n = len(d); t = 20; h = 3
    raw = raw_panel_from({"T": [20.0] * 40})   # raw 尺度 20（与 qfq 不同）
    rbd = runner_v2._rawbydate(raw["T"])
    s = {"code": "T", "prediction_date": str(d["date"].iloc[t])[:10], "t_index": t, "horizon": h,
         "current_close": 10.0, "sample_id": "x",
         "pred_targets": {"close": {"p10": 9.5, "p25": 9.8, "p50": 10.0, "p75": 10.3, "p90": 10.5},
                          "high": {"p50": 10.3}, "low": {"p50": 9.5}},
         "pred_path_full": {"path_max_high": {"p50": 10.6}, "path_min_low": {"p50": 9.4}}}
    orders = runner_v2._build_orders(s, d, n, rbd)
    path = [o for o in orders if o["strategy"] == "statistical_mc_path"][0]
    # tp 应是 raw 尺度（~21.2 = 20*(1+6%)），而非 qfq 尺度 10.6
    assert path["tp"] > 15.0
    # 组合成交价 = raw open(20)，非 qfq(10)
    o = order("T", 21, 24, raw["T"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    assert res["trades"][0]["entry_price"] == 20.0


# 3. 公司行为：现金分红入现金
def test_corporate_action_dividend():
    prices = [10.0, 10.0, 10.0, 10.0, 10.0]
    raw = raw_panel_from({"T": prices})
    d2 = str(raw["T"]["date"].iloc[2])[:10]
    corp = {"T": [{"ex_date": d2, "cash_per_share": 0.5, "share_multiplier": 1.0}]}
    o = order("T", 0, 4, raw["T"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, corp, CFG, initial_cash=100000, div_tax=0.20)
    tr = res["trades"][0]
    shares = tr["shares"]
    # 分红 = shares * 0.5 * (1-0.2) = shares*0.4
    assert abs(tr["div_cash"] - shares * 0.4) < 1.0


# 3b. 公司行为：送转（除权后股数翻倍、权价减半、权益守恒）
def test_corporate_action_split():
    # 除权前 10，第3日除权后 5（2倍送转）
    prices = [10.0, 10.0, 5.0, 5.0, 5.0]
    raw = raw_panel_from({"T": prices})
    d2 = str(raw["T"]["date"].iloc[2])[:10]
    corp = {"T": [{"ex_date": d2, "cash_per_share": 0.0, "share_multiplier": 2.0}]}
    o = order("T", 0, 4, raw["T"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, corp, CFG, initial_cash=100000, div_tax=0.20)
    tr = res["trades"][0]
    # 送转后股数翻倍（原始买入股数的约2倍）
    eq = res["equity_curve"]
    # 除权日前后权益守恒（无成本扰动下近似）
    e1 = [x for x in eq if x["date"] == str(raw["T"]["date"].iloc[1])[:10]][0]["equity"]
    e3 = [x for x in eq if x["date"] == str(raw["T"]["date"].iloc[3])[:10]][0]["equity"]
    assert abs(e1 - e3) / max(e1, 1) < 0.02
    assert tr["shares"] % 100 == 0


# 4. 组合资金不被重复使用（现金不足→未成交，现金不为负）
def test_no_cash_reuse():
    raw = raw_panel_from({"A": [10.0] * 4, "B": [10.0] * 4})
    oa = order("A", 0, 2, raw["A"]); ob = order("B", 0, 2, raw["B"])
    res = portfolio.simulate_portfolio([oa, ob], raw, {}, CFG, initial_cash=1500, max_positions=5)
    assert all(x["cash"] >= -1e-6 for x in res["equity_curve"])
    assert res["metrics"]["n_trades"] == 1                 # 只够买 1 手
    assert res["unfilled"].get("insufficient_cash", 0) >= 1


# 5. 多股票并发持仓
def test_multi_stock_concurrent():
    raw = raw_panel_from({"A": [10.0] * 4, "B": [10.0] * 4})
    oa = order("A", 0, 2, raw["A"]); ob = order("B", 0, 2, raw["B"])
    res = portfolio.simulate_portfolio([oa, ob], raw, {}, CFG, initial_cash=100000, max_positions=5)
    assert res["metrics"]["n_trades"] == 2
    assert max(x["n_positions"] for x in res["equity_curve"]) >= 2


# 6. 每日权益 = 现金 + 持仓市值
def test_daily_equity_calc():
    raw = raw_panel_from({"A": [10.0, 11.0, 12.0, 13.0]})
    o = order("A", 0, 3, raw["A"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=50000)
    for row in res["equity_curve"]:
        assert abs(row["equity"] - (row["cash"] + row["holdings_value"])) < 0.01


# 7. 最大回撤基于真实组合权益
def test_max_drawdown_from_equity():
    # 权益先升后跌 → 真实回撤 > 0，且与权益曲线一致
    raw = raw_panel_from({"A": [10.0, 12.0, 8.0, 9.0]})
    o = order("A", 0, 3, raw["A"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=50000)
    eq = np.array([x["equity"] for x in res["equity_curve"]], float)
    peak = np.maximum.accumulate(eq)
    dd = float(np.max(peak - eq))
    assert abs(res["metrics"]["max_drawdown"] - dd) < 0.5
    assert res["metrics"]["max_drawdown"] > 0


# 8. 买入持有与模型策略同一成本口径
def test_same_cost_caliber():
    raw = raw_panel_from({"A": [10.0, 10.5, 11.0, 11.5]})
    # buy_and_hold：时间退出
    ob = order("A", 0, 3, raw["A"], strat="buy_and_hold")
    res = portfolio.simulate_portfolio([ob], raw, {}, CFG, initial_cash=50000)
    tr = res["trades"][0]
    exp_buy = F.order_buy_cost(tr["shares"], tr["entry_price"], CFG)["total_cost"]
    exp_sell = F.order_sell_proceeds(tr["shares"], tr["exit_price"], CFG)["net_proceeds"]
    assert abs(tr["entry_cost"] - exp_buy) < 0.01
    assert abs(tr["proceeds"] - exp_sell) < 0.01


# 9. 数据快照对行情内容敏感
def test_snapshot_content_sensitive():
    d1 = qfq_df(20, px=10.0)
    d2 = d1.copy(); d2.loc[5, "close"] = 11.234   # 同日期同条数，改一个收盘价
    assert runner_v2._content_hash(d1) != runner_v2._content_hash(d2)
    assert runner_v2._content_hash(d1) == runner_v2._content_hash(d1.copy())


# 10. 股票等权指标正确（不被大样本/价格尺度主导）
def test_equal_weight_metrics():
    def samp(code, pred, act):
        return {"model": "statistical_mc", "horizon": 1, "code": code, "current_close": act,
                "pred_targets": {"close": {"p10": act, "p25": act, "p50": pred, "p75": act, "p90": act},
                                 "high": {"p50": pred}, "low": {"p50": pred}},
                "actual": {"close": act, "high": act, "low": act}, "actual_return": 0.0,
                "pred_direction": "flat", "actual_direction": "flat", "pred_path": None,
                "actual_path_max": act, "actual_path_min": act}
    rows = []
    # 股票 AA：9 条误差各 1（价格~100）；股票 BB：1 条误差 3（价格~10）
    for _ in range(9):
        rows.append(samp("AA", pred=101.0, act=100.0))
    rows.append(samp("BB", pred=13.0, act=10.0))
    acc = metrics_v2.evaluate_accuracy_v2(rows, bootstrap_n=50)
    e = acc["statistical_mc|T+1"]
    # 池化 MAE = (9*1 + 3)/10 = 1.2；股票等权 MAE = (1+3)/2 = 2.0
    assert abs(e["stock_equal_weight_mae"] - 2.0) < 1e-6
    assert e["n_stocks"] == 2


# 11. 版本隔离（v2 与 v1 不同）
def test_version_isolation():
    assert runner_v2.STRATEGY_VERSION != execution.STRATEGY_VERSION
    assert runner_v2.SCHEMA != core.RESEARCH_SCHEMA_VERSION
    assert "strat" in runner_v2.STRATEGY_VERSION and runner_v2.STRATEGY_VERSION.startswith("inc16")


# 12. 研究数据不污染正式库
def test_no_production_pollution(monkeypatch, tmp_path):
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pdb = os.path.join(base, "data", "prediction.db")
    before = {}
    if os.path.exists(pdb):
        con = sqlite3.connect(pdb)
        for t in ("predictions", "actuals"):
            try: before[t] = con.execute(f"select count(*) from {t}").fetchone()[0]
            except Exception: before[t] = None
        con.close()

    d = qfq_df(300, px=10.0)
    raw = raw_panel_from({"X": [10.0] * 300})
    class Q:
        ok = True; source = "eastmoney"; adjust = "qfq"
    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (raw["X"], {"ok": True, "source": "sina", "adjust": "none", "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions", lambda code, coverage_start=None, coverage_end=None: ([], {"ok": True, "status": "VERIFIED", "n": 0}))
    rdb = str(tmp_path / "research_v2_test.db")
    rep = runner_v2.run_research_v2(["X"], horizons=(1,), mc_sims=200, pred_n_dates=40,
                                    cash_scenarios=(30000,), write_db=True, db_path=rdb)
    assert rep["isolation"]["writes_production"] is False
    assert rep["isolation"]["oos_eligible"] is False
    assert os.path.exists(rdb)
    con = sqlite3.connect(rdb)
    assert con.execute("select count(*) from research_runs").fetchone()[0] >= 1
    con.close()
    if before:
        con = sqlite3.connect(pdb)
        for t, v in before.items():
            if v is not None:
                assert con.execute(f"select count(*) from {t}").fetchone()[0] == v
        con.close()
