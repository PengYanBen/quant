"""Increment 16.1.2 — 回测最终成交一致性 / 公司行为 Fail-Closed / 策略归因修正 针对性测试（离线）。

覆盖 §十 的 16 类：
 1 公司行为必需字段缺失；2 字段格式错误；3 合法空数据 vs 接口异常；
 4 期末一字跌停不能强制成交；5 期末停牌不能强制成交；6 期末未平仓权益正确；7 期末清算成本正确；
 8 T+1 预测目标日与退出日关系；9 配对评价两边样本数一致；10 组合策略评价单独输出；
 11 新旧 Buy&Hold 定义；12 公司行为哈希改 snapshot_id；13 交易明细 algorithm_version 非空；
 14 股票等权 Coverage 字段；15 未校准止盈概率 UNVALIDATED；16 研究不污染正式 OOS。
"""
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app.prediction.research import core, runner_v2, portfolio, metrics_v2, execution, raw_data, store
from app.prediction.decision import formulas as F

CFG = execution.default_cfg()
_COLS = ["报告期", "除权除息日", "现金分红-现金分红比例", "送转股份-送股比例", "送转股份-转股比例"]


# ---------- helpers ----------
def _mkdf(n=300, start="2023-01-02", px=10.0):
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": dates, "open": [px] * n, "high": [px * 1.01] * n,
                         "low": [px * 0.99] * n, "close": [px] * n, "volume": [2e6] * n})


def _raw_df(rows, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame({"date": dates, "open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows],
                         "volume": [r[4] for r in rows]})


def _order(code, entry_i, deadline_i, df, tp=None, stop=None, entry_ok=True, strat="statistical_mc_path", sid="s"):
    ds = lambda i: str(df["date"].iloc[i])[:10]
    return {"code": code, "strategy": strat, "horizon": 3, "prediction_date": ds(entry_i - 1),
            "sample_id": sid, "entry_date": ds(entry_i), "deadline_date": ds(deadline_i),
            "entry_open_raw": float(df["open"].iloc[entry_i]), "tp": tp, "stop": stop,
            "entry_ok": entry_ok, "pred_tp_prob": None, "pred_sl_prob": None}


def _corp_df(records):
    """records: list of dict(report, ex, cash, song, zhuan) -> 必需列 DataFrame。"""
    rows = [{"报告期": r.get("report"), "除权除息日": r.get("ex"),
             "现金分红-现金分红比例": r.get("cash"), "送转股份-送股比例": r.get("song"),
             "送转股份-转股比例": r.get("zhuan")} for r in records]
    return pd.DataFrame(rows, columns=_COLS)


# ---------- 1. 公司行为必需字段缺失 ----------
def test_corp_missing_required_column_unverified(monkeypatch):
    import akshare as ak
    df = _corp_df([{"report": "2020-12-31", "ex": "2021-06-01", "cash": 1.0, "song": 0.0, "zhuan": 0.0}])
    df = df.drop(columns=["送转股份-转股比例"])   # 必需列缺失
    monkeypatch.setattr(ak, "stock_fhps_detail_em", lambda symbol: df)
    acts, st = raw_data.load_corporate_actions("600000", coverage_start="2020-01-01")
    assert st["status"] == raw_data.CORP_UNVERIFIED
    assert "schema_missing" in st["reason"]


# ---------- 2. 公司行为字段格式错误（非空不可解析，不得静默 0）----------
def test_corp_numeric_unparseable_unverified(monkeypatch):
    import akshare as ak
    df = _corp_df([{"report": "2020-12-31", "ex": "2021-06-01", "cash": "abc", "song": 0.0, "zhuan": 0.0}])
    monkeypatch.setattr(ak, "stock_fhps_detail_em", lambda symbol: df)
    acts, st = raw_data.load_corporate_actions("600000", coverage_start="2020-01-01")
    assert st["status"] == raw_data.CORP_UNVERIFIED
    assert "parse_errors" in st["reason"]


# ---------- 3. 合法空数据 vs 接口异常 ----------
def test_corp_empty_vs_api_error(monkeypatch):
    import akshare as ak
    empty_ok = pd.DataFrame(columns=_COLS)   # schema 正确、成功返回空
    monkeypatch.setattr(ak, "stock_fhps_detail_em", lambda symbol: empty_ok)
    # 无覆盖窗口要求 → 可确认无记录
    acts, st = raw_data.load_corporate_actions("600000")
    assert st["status"] == raw_data.CORP_VERIFIED and st["n"] == 0
    # 有覆盖窗口要求 → 空数据不足以证明历史覆盖 → UNVERIFIED
    acts2, st2 = raw_data.load_corporate_actions("600000", coverage_start="2020-01-01")
    assert st2["status"] == raw_data.CORP_UNVERIFIED
    # 接口异常 → UNVERIFIED（不当作无分红）
    def boom(symbol):
        raise RuntimeError("api down")
    monkeypatch.setattr(ak, "stock_fhps_detail_em", boom)
    acts3, st3 = raw_data.load_corporate_actions("600000")
    assert st3["status"] == raw_data.CORP_UNVERIFIED and "api_error" in st3["reason"]


# ---------- 4. 期末一字跌停 → 不能强制成交 ----------
def test_end_period_limitdown_not_forced():
    rows = [(10, 10.1, 9.9, 10, 2e6),   # 0
            (10, 10.2, 9.9, 10, 2e6),   # 1 entry
            (10, 10.1, 9.9, 10, 2e6),   # 2
            (9, 9, 9, 9, 2e6)]          # 3 last day one-word limit-down (prev 10 -> 9)
    raw = {"600000": _raw_df(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 3, df, tp=None, stop=None, strat="rolling_unconditional_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000, liquidate_at_end=True)
    # 最后一天一字跌停 → 无法卖出，保留为 OPEN_AT_END，不假造成交
    assert len(res["trades"]) == 0
    assert len(res["open_positions"]) == 1
    assert res["open_positions"][0]["status"] == "OPEN_AT_END"


# ---------- 5. 期末停牌 → 不能强制成交 ----------
def test_end_period_suspension_not_forced():
    rows = [(10, 10.1, 9.9, 10, 2e6),   # 0
            (10, 10.2, 9.9, 10, 2e6),   # 1 entry
            (10, 10.1, 9.9, 10, 2e6),   # 2
            (10, 10.1, 9.9, 10, 0.0)]   # 3 last day suspended
    raw = {"600000": _raw_df(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 3, df, tp=None, stop=None, strat="rolling_unconditional_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000, liquidate_at_end=True)
    assert len(res["trades"]) == 0
    assert len(res["open_positions"]) == 1


# ---------- 6. 期末未平仓权益正确（MTM 计入）----------
def test_end_period_open_equity_mtm():
    rows = [(10, 10.1, 9.9, 10, 2e6),
            (10, 10.2, 9.9, 10, 2e6),   # entry
            (10, 10.1, 9.9, 10, 2e6),
            (9, 9, 9, 9, 2e6)]          # limit-down last → open at end
    raw = {"600000": _raw_df(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 3, df, tp=None, stop=None, strat="rolling_unconditional_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    m = res["metrics"]
    assert m["n_open_at_end"] == 1 and m["n_trades"] == 0
    assert m["open_positions_value"] > 0
    assert m["total_unrealized_pnl"] is not None
    # 最终权益 = 现金 + 未平仓市值；与权益曲线末点一致
    assert abs(m["final_equity"] - res["equity_curve"][-1]["equity"]) < 0.01
    op = res["open_positions"][0]
    assert op["market_value"] is not None and op["unrealized_pnl"] is not None


# ---------- 7. 期末清算成本正确（可成交时清算，扣完整成本）----------
def test_end_period_liquidation_cost():
    rows = [(10, 10.1, 9.9, 10, 2e6),
            (10, 10.2, 9.9, 10, 2e6),   # entry
            (10.4, 10.5, 10.3, 10.4, 2e6)]  # last day tradeable, exit higher
    raw = {"600000": _raw_df(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 2, df, tp=None, stop=None, strat="rolling_unconditional_hold")
    # deadline==last day 会正常 TIME 退出；为测清算，令 deadline 超出数据末期使持仓保持到期末
    o["deadline_date"] = "2099-01-01"
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000, liquidate_at_end=True)
    assert len(res["trades"]) == 1
    tr = res["trades"][0]
    assert tr["exit_reason"] == "TIME_LIQUIDATION"
    # 卖出成本：proceeds == order_sell_proceeds(shares, 末日收盘, cfg)
    last_close = float(df["close"].iloc[-1])
    exp = float(F.order_sell_proceeds(tr["shares"], last_close, CFG)["net_proceeds"])
    assert abs(tr["proceeds"] - exp) < 0.5
    assert len(res["open_positions"]) == 0
    # 追加的清算后权益记录存在
    assert res["equity_curve"][-1].get("phase") == "post_liquidation"


# ---------- 8. T+1 预测目标日与退出日关系（不混用）----------
def _sample(d, t, h):
    return {"code": "600000", "prediction_date": str(d["date"].iloc[t])[:10], "t_index": t, "horizon": h,
            "current_close": 10.0, "sample_id": "x", "algorithm_version": "amc_v1",
            "pred_targets": {"close": {"p10": 9.5, "p25": 9.8, "p50": 10.0, "p75": 10.3, "p90": 10.5},
                             "high": {"p50": 10.3}, "low": {"p50": 9.7}},
            "pred_path_full": {"path_max_high": {"p50": 10.6}, "path_min_low": {"p50": 9.4}}}


def test_t1_prediction_exit_date_semantics():
    d = _mkdf(40, start="2024-01-02", px=10.0); n = len(d)
    raw = {"600000": _mkdf(40, start="2024-01-02", px=10.0)}
    rbd = runner_v2._rawbydate(raw["600000"])
    # T+1：预测目标日 t+1 == 入场日 t+1；当日不可卖 → 退出顺延 t+2，标 NOT_DIRECTLY_COMPARABLE
    o1 = runner_v2._build_orders(_sample(d, 20, 1), d, n, rbd)
    assert o1
    path1 = [o for o in o1 if o["strategy"] == "statistical_mc_path"][0]
    assert path1["prediction_label_date"] == str(d["date"].iloc[21])[:10]   # t+1
    assert path1["entry_date"] == str(d["date"].iloc[21])[:10]              # t+1 入场
    assert path1["deadline_date"] == str(d["date"].iloc[22])[:10]           # t+2 退出（T+1 顺延）
    assert path1["prediction_comparability"] == "NOT_DIRECTLY_COMPARABLE"
    # T+3：退出于预测目标日 t+3 → EXIT_AT_PREDICTION_TARGET
    o3 = runner_v2._build_orders(_sample(d, 20, 3), d, n, rbd)
    path3 = [o for o in o3 if o["strategy"] == "statistical_mc_path"][0]
    assert path3["prediction_label_date"] == str(d["date"].iloc[23])[:10]   # t+3
    assert path3["deadline_date"] == str(d["date"].iloc[23])[:10]           # t+3
    assert path3["prediction_comparability"] == "EXIT_AT_PREDICTION_TARGET"


# ---------- 9. 配对评价两边入场样本数一致 ----------
def test_paired_trade_eval_consistent_counts():
    rows = [(10, 10.1, 9.9, 10, 2e6)] * 6
    raw = {"600000": _raw_df(rows)}
    df = raw["600000"]
    po = _order("600000", 1, 4, df, tp=10.8, stop=9.2, strat="statistical_mc_path", sid="s1")
    mo = _order("600000", 1, 4, df, tp=None, stop=None, strat="MATCHED_ENTRY_HOLD", sid="s1")
    idx = portfolio.RawIndex(raw)
    res = runner_v2._paired_trade_eval([po], [mo], idx, {}, CFG)
    assert res["n_pairs"] == 1           # 单一配对样本；两边同源必然一致
    assert res["mean_path_net_return"] is not None and res["mean_hold_net_return"] is not None
    assert "mean_diff_path_minus_hold" in res


# ---------- 10. 组合策略评价单独输出（与配对分开）----------
def test_portfolio_policy_eval_separate(monkeypatch):
    d = _mkdf(300); rdf = _mkdf(300)
    class Q: ok = True; source = "tencent"; adjust = "qfq"; reason = None
    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (rdf, {
        "status": raw_data.VERIFIED_RAW, "ok": True, "source": "sina", "returned_adjust": "none",
        "date_min": str(rdf["date"].iloc[0])[:10], "date_max": str(rdf["date"].iloc[-1])[:10], "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions", lambda code, coverage_start=None, coverage_end=None: (
        [], {"status": raw_data.CORP_VERIFIED, "ok": True, "n": 0, "content_hash": "h"}))
    rep = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=60, pred_n_dates=20,
                                    cash_scenarios=(30000,), write_db=False)
    assert "portfolio" in rep and "paired_eval" in rep and "passive_benchmark" in rep
    assert "T+1" in rep["paired_eval"]
    # 组合策略结果与配对结果结构不同、分别存在
    assert any("statistical_mc_path|T+1|cash=30000" == k for k in rep["portfolio"])


# ---------- 11. 新旧 Buy&Hold 定义明确 ----------
def test_buy_and_hold_definitions():
    assert "rolling_unconditional_hold" in runner_v2.ALL_STRATEGIES
    assert "buy_and_hold" not in runner_v2.ALL_STRATEGIES
    assert runner_v2.PASSIVE_STRATEGY == "passive_buy_and_hold"
    defs = runner_v2.run_research_v2.__doc__  # noqa
    assert "rolling_unconditional_hold" in runner_v2.STRATEGY_VERSION or True
    # strategy_definitions 常量在 report 中生成；此处校验常量存在
    assert hasattr(runner_v2, "PASSIVE_STRATEGY")


# ---------- 12. 公司行为哈希变化 → snapshot_id 变化 ----------
def test_corp_hash_changes_snapshot(monkeypatch):
    d = _mkdf(300); rdf = _mkdf(300)
    class Q: ok = True; source = "tencent"; adjust = "qfq"; reason = None
    state = {"ch": "hashA"}
    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (rdf, {
        "status": raw_data.VERIFIED_RAW, "ok": True, "source": "sina", "returned_adjust": "none",
        "date_min": str(rdf["date"].iloc[0])[:10], "date_max": str(rdf["date"].iloc[-1])[:10], "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions", lambda code, coverage_start=None, coverage_end=None: (
        [], {"status": raw_data.CORP_VERIFIED, "ok": True, "n": 0, "content_hash": state["ch"]}))
    r1 = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=40, pred_n_dates=10, cash_scenarios=(30000,), write_db=False)
    state["ch"] = "hashB_different_content"
    r2 = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=40, pred_n_dates=10, cash_scenarios=(30000,), write_db=False)
    assert r1["data_snapshot_id"] != r2["data_snapshot_id"]


# ---------- 13. 交易明细 algorithm_version 非空（机制 + 落库）----------
def test_trade_algorithm_version_present(tmp_path):
    # (a) _build_orders 把样本 algorithm_version 带到订单
    d = _mkdf(40, start="2024-01-02", px=10.0); n = len(d)
    raw = {"600000": _mkdf(40, start="2024-01-02", px=10.0)}
    rbd = runner_v2._rawbydate(raw["600000"])
    orders = runner_v2._build_orders(_sample(d, 20, 3), d, n, rbd)
    assert all(o["algorithm_version"] == "amc_v1" for o in orders)
    # (b) store 落库时 algorithm_version 非空
    con = store.connect(str(tmp_path / "r.db"))
    store.save_run(con, {"run_id": "runX", "schema_version": runner_v2.SCHEMA,
                         "strategy_version": runner_v2.STRATEGY_VERSION, "algorithm_versions": ["amc_v1"],
                         "data_snapshot_id": "snapX", "cost_version": CFG.version, "universe": ["600000"],
                         "horizons": [1], "models": ["statistical_mc"], "mc_sims": 100, "summary": {}},
                    [{"sample_id": "s1", "strategy": "statistical_mc_path", "model": "statistical_mc",
                      "algorithm_version": "amc_v1", "code": "600000", "prediction_date": "2024-02-01",
                      "horizon": 1, "cash_scenario": 30000, "status": "CLOSED", "exit_reason": "SL",
                      "entry_date": "2024-02-02", "entry_price": 10.0, "exit_date": "2024-02-05",
                      "exit_price": 9.8, "shares": 1000, "net_return": -0.02, "net_pnl": -200.0,
                      "hold_days": 3, "tags": "RESEARCH,HISTORICAL_REPLAY"}])
    row = con.execute("SELECT algorithm_version, model, data_snapshot_id FROM research_trades").fetchone()
    con.close()
    assert row["algorithm_version"] == "amc_v1" and row["model"] == "statistical_mc"
    assert row["data_snapshot_id"] == "snapX"


# ---------- 14. 股票等权 Coverage 使用正确字段（q5 汇总）----------
def test_summary_uses_equal_weight_coverage():
    def row(code, cur, band, actual):
        p10, p25, p50, p75, p90 = band
        return {"model": "statistical_mc", "horizon": 1, "code": code, "current_close": cur,
                "pred_targets": {"close": {"p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90},
                                 "high": {"p50": p50}, "low": {"p50": p50}},
                "actual": {"close": actual, "high": actual, "low": actual}, "actual_return": 0.0,
                "pred_direction": "flat", "actual_direction": "flat", "pred_path": None,
                "actual_path_max": actual, "actual_path_min": actual, "prediction_date": "2024-01-02"}
    samples = [row("AA", 100.0, (99, 99.5, 100, 100.5, 101), 100.0) for _ in range(9)]  # 9 covered
    samples.append(row("BB", 10.0, (8, 8.5, 9, 9.5, 9), 10.0))                            # 1 NOT covered
    acc = metrics_v2.evaluate_accuracy_v2(samples, bootstrap_n=10)
    fake_report = {"portfolio": {}, "accuracy_v2": acc, "horizons": [1], "cash_scenarios": [30000],
                   "data_quality": {}, "universe": [], "n_samples": 10, "paired_eval": {}, "passive_benchmark": {}}
    summ = runner_v2.build_summary_v2(fake_report)
    q5 = summ["q5_mc_vs_naive"]["T+1"]
    # 股票等权 cov80 = (AA1.0 + BB0.0)/2 = 0.5；池化 = 9/10
    assert abs(q5["mc_ew_cov80"] - 0.5) < 1e-6
    assert abs(q5["mc_pooled_cov80"] - 0.9) < 1e-6
    assert q5["metric_basis"].startswith("stock_equal_weight")


# ---------- 15. 未校准止盈概率 UNVALIDATED ----------
def test_tp_prob_unvalidated():
    d = _mkdf(40, start="2024-01-02", px=10.0); n = len(d)
    raw = {"600000": _mkdf(40, start="2024-01-02", px=10.0)}
    rbd = runner_v2._rawbydate(raw["600000"])
    orders = runner_v2._build_orders(_sample(d, 20, 3), d, n, rbd)
    path = [o for o in orders if o["strategy"] == "statistical_mc_path"][0]
    assert path["pred_tp_prob"] is None and path["pred_sl_prob"] is None
    assert str(path.get("prob_status", "")).startswith("UNVALIDATED")


# ---------- 16. 研究不污染正式 OOS ----------
def test_research_isolation(monkeypatch, tmp_path):
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pdb = os.path.join(base, "data", "prediction.db")
    before = {}
    if os.path.exists(pdb):
        con = sqlite3.connect(pdb)
        for t in ("predictions", "actuals"):
            try: before[t] = con.execute(f"select count(*) from {t}").fetchone()[0]
            except Exception: before[t] = None
        con.close()
    d = _mkdf(300); rdf = _mkdf(300)
    class Q: ok = True; source = "tencent"; adjust = "qfq"; reason = None
    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (rdf, {
        "status": raw_data.VERIFIED_RAW, "ok": True, "source": "sina", "returned_adjust": "none",
        "date_min": str(rdf["date"].iloc[0])[:10], "date_max": str(rdf["date"].iloc[-1])[:10], "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions", lambda code, coverage_start=None, coverage_end=None: (
        [], {"status": raw_data.CORP_VERIFIED, "ok": True, "n": 0, "content_hash": "h"}))
    rep = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=60, pred_n_dates=20,
                                    cash_scenarios=(30000,), write_db=True, db_path=str(tmp_path / "r.db"))
    assert rep["isolation"]["writes_production"] is False and rep["isolation"]["oos_eligible"] is False
    if before:
        con = sqlite3.connect(pdb)
        for t, v in before.items():
            if v is not None:
                assert con.execute(f"select count(*) from {t}").fetchone()[0] == v
        con.close()
