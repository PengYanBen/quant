"""Increment 16.1.1 — 回测成交门禁修正 / 匹配基准 / 跨股票区间评价 针对性测试（离线、合成数据）。

覆盖 10 类：
  1. 未复权行情身份验证（adjust none/qfq/缺失/source 缺失/source 不一致/获取失败）
  2. 公司行为失败时阻断成交（fail-closed），但保留 qfq 准确性评价
  3. 一字跌停期间触发止损无法成交（非到期日）
  4. 连续一字跌停 → 恢复后延迟成交
  5. 停牌后复牌（到期停牌顺延持有）
  6. MATCHED_ENTRY_HOLD 入场与 statistical_mc_path 完全一致
  7. MATCHED_ENTRY_HOLD 成本口径与模型一致
  8. 股票等权区间指标（coverage/宽度/相对宽度）
  9. 策略版本隔离
 10. 研究不污染正式 OOS / prediction.db
"""
import os
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.prediction.research import core, runner_v2, metrics_v2, portfolio, execution, raw_data
from app.prediction.decision import formulas as F

CFG = execution.default_cfg()


# ---------------- helpers ----------------
def _mkqfq(n=300, start="2023-01-02", px=10.0):
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": dates, "open": [px] * n, "high": [px * 1.01] * n,
                         "low": [px * 0.99] * n, "close": [px] * n, "volume": [2e6] * n})


def _mkraw(n=300, start="2023-01-02", px=10.0):
    return _mkqfq(n, start, px).copy()


def _raw_explicit(rows, start="2024-01-02"):
    """rows = [(open,high,low,close,volume), ...] -> DataFrame"""
    dates = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame({"date": dates,
                         "open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows],
                         "volume": [r[4] for r in rows]})


def _mk_kline_df(attrs, n=5):
    df = _mkqfq(n, px=10.0)
    df.attrs.update(attrs)
    return df


def _order(code, entry_i, deadline_i, df, tp=None, stop=None, entry_ok=True,
           strat="buy_and_hold", horizon=3):
    ds = lambda i: str(df["date"].iloc[i])[:10]
    return {"code": code, "strategy": strat, "horizon": horizon,
            "prediction_date": ds(max(0, entry_i - 1)), "sample_id": f"{code}_{entry_i}",
            "entry_date": ds(entry_i), "deadline_date": ds(deadline_i),
            "entry_open_raw": float(df["open"].iloc[entry_i]), "tp": tp, "stop": stop,
            "entry_ok": entry_ok, "pred_tp_prob": None, "pred_sl_prob": None}


def _sample_for_orders(d, t=20, h=3, cur=10.0, code="600000"):
    return {"code": code, "prediction_date": str(d["date"].iloc[t])[:10], "t_index": t, "horizon": h,
            "current_close": cur, "sample_id": "x",
            "pred_targets": {"close": {"p10": 9.5, "p25": 9.8, "p50": 10.0, "p75": 10.3, "p90": 10.5},
                             "high": {"p50": 10.3, "p10": 9.9, "p90": 10.6},
                             "low": {"p50": 9.7, "p10": 9.4, "p90": 9.9}},
            "pred_path_full": {"path_max_high": {"p50": 10.6}, "path_min_low": {"p50": 9.4}}}


# ---------------- 1. raw 身份验证 ----------------
def test_p001_raw_identity_verification(monkeypatch):
    cases = [
        ("none_sina", {"source": "sina", "adjust": "none", "is_fallback": True}, raw_data.VERIFIED_RAW),
        ("empty_eastmoney", {"source": "eastmoney", "adjust": ""}, raw_data.VERIFIED_RAW),
        ("qfq_response", {"source": "eastmoney", "adjust": "qfq"}, raw_data.RAW_UNAVAILABLE),
        ("missing_adjust", {"source": "sina"}, raw_data.UNVERIFIED_RAW),
        ("missing_source", {"adjust": "none"}, raw_data.UNVERIFIED_RAW),
        ("tencent_bypass_none", {"source": "tencent", "adjust": "none"}, raw_data.RAW_UNAVAILABLE),
        ("unknown_source", {"source": "mystery", "adjust": "none"}, raw_data.UNVERIFIED_RAW),
    ]
    for name, attrs, expect in cases:
        monkeypatch.setattr(raw_data, "services", SimpleNamespace(
            get_kline=lambda code, days=1500, period="daily", adjust="", _a=attrs: _mk_kline_df(_a)))
        df, q = raw_data.load_raw("600000")
        assert q["status"] == expect, (name, q)
        assert (df is not None) == (expect == raw_data.VERIFIED_RAW), name
        # provenance：请求参数/复权状态必须被记录
        assert q["requested_adjust"] == "" and "request_params" in q

    # 获取失败
    def _boom(code, days=1500, period="daily", adjust=""):
        raise RuntimeError("network down")
    monkeypatch.setattr(raw_data, "services", SimpleNamespace(get_kline=_boom))
    df, q = raw_data.load_raw("600000")
    assert q["status"] == raw_data.RAW_UNAVAILABLE and df is None and "fetch_error" in q["reason"]


# ---------------- 2. 公司行为 fail-closed 阻断成交 ----------------
def test_p002_corporate_actions_fail_closed_blocks_fills(monkeypatch):
    d = _mkqfq(300)
    rdf = _mkraw(300)

    class Q:
        ok = True; source = "tencent"; adjust = "qfq"; reason = None

    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (rdf, {
        "status": raw_data.VERIFIED_RAW, "ok": True, "source": "sina", "returned_adjust": "none",
        "date_min": str(rdf["date"].iloc[0])[:10], "date_max": str(rdf["date"].iloc[-1])[:10], "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions",
                        lambda code, coverage_start=None, coverage_end=None: (
                            [], {"status": raw_data.CORP_UNVERIFIED, "ok": False,
                                 "reason": "api_error:boom", "n": 0}))
    rep = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=100, pred_n_dates=30,
                                    cash_scenarios=(30000,), write_db=False)
    dq = rep["data_quality"]["600000"]
    assert dq["raw_ok"] is True                      # raw 已验证
    assert dq["corp_ok"] is False                    # 公司行为不可验证
    assert dq["corp_status"] == raw_data.CORP_UNVERIFIED
    assert rep["portfolio"] == {}                    # 成交模拟被整体阻断（无订单→无组合结果）
    assert rep["n_samples"] > 0                       # qfq 准确性评价仍保留
    assert any(sk.get("stage") == "execution" and "corporate_actions" in sk.get("reason", "")
               for sk in rep["skipped"])


# ---------------- 3. 一字跌停触发止损无法成交（非到期日）----------------
def test_p003_limitdown_stop_blocked_nondeadline():
    rows = [
        (10.0, 10.1, 9.9, 10.0, 2e6),   # 0
        (10.0, 10.2, 9.9, 10.0, 2e6),   # 1 入场 open=10
        (9.0, 9.0, 9.0, 9.0, 2e6),      # 2 一字跌停（prev=10 -> 9.0）
        (9.1, 9.3, 9.0, 9.2, 2e6),      # 3 恢复可交易
        (9.2, 9.4, 9.1, 9.3, 2e6),      # 4
        (9.3, 9.5, 9.2, 9.4, 2e6),      # 5
        (9.4, 9.6, 9.3, 9.5, 2e6),      # 6
    ]
    raw = {"600000": _raw_explicit(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 6, df, stop=9.5, strat="statistical_mc_path")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    assert len(res["trades"]) == 1
    tr = res["trades"][0]
    # 跌停当日不成交，顺延到恢复日按真实开盘价成交
    assert tr["stop_status"] == "STOP_FILLED_DELAYED"
    assert tr["delay_days"] >= 1
    assert tr["exit_date"] == str(df["date"].iloc[3])[:10]
    assert abs(tr["exit_price"] - 9.1) < 1e-6
    # 跌停当日权益仍按持仓市值 MTM，未提前记作现金
    eq2 = [x for x in res["equity_curve"] if x["date"] == str(df["date"].iloc[2])[:10]][0]
    assert eq2["n_positions"] == 1 and eq2["holdings_value"] > 0


# ---------------- 4. 连续一字跌停 → 恢复延迟成交 ----------------
def test_p003_limitdown_continuous_then_recovery():
    rows = [
        (10.0, 10.1, 9.9, 10.0, 2e6),   # 0
        (10.0, 10.2, 9.9, 10.0, 2e6),   # 1 入场
        (9.0, 9.0, 9.0, 9.0, 2e6),      # 2 跌停 (10->9)
        (8.1, 8.1, 8.1, 8.1, 2e6),      # 3 跌停 (9->8.1)
        (8.3, 8.5, 8.2, 8.4, 2e6),      # 4 恢复
        (8.4, 8.6, 8.3, 8.5, 2e6),      # 5
        (8.5, 8.7, 8.4, 8.6, 2e6),      # 6
    ]
    raw = {"600000": _raw_explicit(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 6, df, stop=9.5, strat="statistical_mc_path")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    assert len(res["trades"]) == 1
    tr = res["trades"][0]
    assert tr["stop_status"] == "STOP_FILLED_DELAYED"
    assert tr["delay_days"] >= 2
    assert tr["exit_date"] == str(df["date"].iloc[4])[:10]
    assert abs(tr["exit_price"] - 8.3) < 1e-6


# ---------------- 5. 停牌后复牌（到期停牌顺延持有）----------------
def test_p003_suspension_then_resume_at_deadline():
    rows = [
        (10.0, 10.1, 9.9, 10.0, 2e6),   # 0
        (10.0, 10.2, 9.9, 10.0, 2e6),   # 1 入场
        (10.1, 10.2, 10.0, 10.1, 0.0),  # 2 停牌（vol=0），且为 deadline
        (10.2, 10.3, 10.1, 10.3, 2e6),  # 3 复牌
        (10.3, 10.4, 10.2, 10.3, 2e6),  # 4
    ]
    raw = {"600000": _raw_explicit(rows)}
    df = raw["600000"]
    o = _order("600000", 1, 2, df, tp=None, stop=None, strat="buy_and_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    # 到期停牌当日不成交、不记现金，权益保留持仓
    eq2 = [x for x in res["equity_curve"] if x["date"] == str(df["date"].iloc[2])[:10]][0]
    assert eq2["n_positions"] == 1 and eq2["holdings_value"] > 0
    assert len(res["trades"]) == 1
    tr = res["trades"][0]
    assert tr["exit_date"] == str(df["date"].iloc[3])[:10]   # 复牌日退出
    assert tr["exit_reason"] == "TIME"


# ---------------- 6. MATCHED_ENTRY_HOLD 入场与 path 完全一致 ----------------
def test_p104_matched_entry_same_entries():
    d = _mkqfq(40, start="2024-01-02", px=10.0)
    n = len(d); t = 20; h = 3
    # raw：默认 10，入场日 open 压低到 9.6，使入场过滤 entry_ok=True
    rows = [(10.0, 10.1, 9.9, 10.0, 2e6)] * 40
    rows[t + 1] = (9.6, 9.9, 9.5, 9.7, 2e6)
    raw = {"600000": _raw_explicit(rows)}
    df = raw["600000"]
    rbd = runner_v2._rawbydate(df)
    s = _sample_for_orders(d, t, h)
    orders = {o["strategy"]: o for o in runner_v2._build_orders(s, d, n, rbd)}
    assert "MATCHED_ENTRY_HOLD" in orders and "statistical_mc_path" in orders
    p = orders["statistical_mc_path"]; m = orders["MATCHED_ENTRY_HOLD"]; b = orders["rolling_unconditional_hold"]
    for k in ("code", "prediction_date", "entry_date", "entry_open_raw", "entry_ok"):
        assert p[k] == m[k], k
    assert p["entry_ok"] is True and m["entry_ok"] is True
    assert m["tp"] is None and m["stop"] is None       # 无止损止盈
    assert b["entry_ok"] is True                        # 无条件入场基准


# ---------------- 7. MATCHED_ENTRY_HOLD 成本口径一致 ----------------
def test_p104_matched_entry_same_costs():
    d = _mkqfq(40, start="2024-01-02", px=10.0)
    n = len(d); t = 20; h = 3
    rows = [(10.0, 10.1, 9.9, 10.0, 2e6)] * 40
    rows[t + 1] = (9.6, 9.9, 9.5, 9.7, 2e6)
    raw = {"600000": _raw_explicit(rows)}
    df = raw["600000"]
    rbd = runner_v2._rawbydate(df)
    s = _sample_for_orders(d, t, h)
    orders = {o["strategy"]: o for o in runner_v2._build_orders(s, d, n, rbd)}
    p = orders["statistical_mc_path"]; m = orders["MATCHED_ENTRY_HOLD"]
    rp = portfolio.simulate_portfolio([p], raw, {}, CFG, initial_cash=100000)
    rm = portfolio.simulate_portfolio([m], raw, {}, CFG, initial_cash=100000)
    tp = rp["trades"][0]; tm = rm["trades"][0]
    assert abs(tp["entry_price"] - tm["entry_price"]) < 1e-9
    assert abs(tp["entry_cost"] - tm["entry_cost"]) < 0.01
    # 成交价为 raw 开盘 9.6；成本与 formulas 口径一致
    assert abs(tm["entry_price"] - 9.6) < 1e-6
    assert abs(tm["entry_cost"] - F.order_buy_cost(tm["shares"], tm["entry_price"], CFG)["total_cost"]) < 0.01


# ---------------- 8. 股票等权区间指标 ----------------
def test_p105_stock_equal_weight_interval_metrics():
    def row(code, cur, band, actual):
        p10, p25, p50, p75, p90 = band
        return {"model": "statistical_mc", "horizon": 1, "code": code, "current_close": cur,
                "pred_targets": {"close": {"p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90},
                                 "high": {"p50": p50}, "low": {"p50": p50}},
                "actual": {"close": actual, "high": actual, "low": actual}, "actual_return": 0.0,
                "pred_direction": "flat", "actual_direction": "flat", "pred_path": None,
                "actual_path_max": actual, "actual_path_min": actual,
                "prediction_date": "2024-01-02"}
    rows = [
        row("AA", 100.0, (99.0, 99.5, 100.0, 100.5, 101.0), 100.0),   # cov80=1, width=2, rel=0.02
        row("AA", 100.0, (99.0, 99.5, 100.0, 100.5, 101.0), 100.0),
        row("BB", 10.0, (8.0, 8.5, 9.0, 9.5, 9.0), 10.0),             # actual 10 在 [8,9] 外 → cov80=0
    ]
    acc = metrics_v2.evaluate_accuracy_v2(rows, bootstrap_n=20)
    e = acc["statistical_mc|T+1"]
    # 股票等权 cov80 = (AA 1.0 + BB 0.0)/2 = 0.5；池化 = 2/3
    assert abs(e["stock_equal_weight_coverage80"] - 0.5) < 1e-6
    assert abs(e["coverage80"] - 2 / 3) < 1e-3
    # 相对价格宽度存在（避免绝对宽度跨股票混合）
    assert e["stock_equal_weight_relwidth80"] is not None
    assert e["stock_equal_weight_width80"] is not None
    assert e["per_stock"]["BB"]["cov80"] == 0.0
    assert "cov80" in e["per_stock"]["AA"]


# ---------------- 9. 策略版本隔离 ----------------
def test_version_isolation_16_1_1():
    assert runner_v2.STRATEGY_VERSION != execution.STRATEGY_VERSION
    assert runner_v2.SCHEMA != core.RESEARCH_SCHEMA_VERSION
    assert runner_v2.STRATEGY_VERSION.startswith("inc16")
    assert set(runner_v2.ALL_STRATEGIES) >= {"statistical_mc_path", "MATCHED_ENTRY_HOLD",
                                             "statistical_mc_heuristic_unvalidated", "rolling_unconditional_hold"}


# ---------------- 10. 研究不污染正式 OOS / prediction.db ----------------
def test_no_production_oos_pollution(monkeypatch, tmp_path):
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pdb = os.path.join(base, "data", "prediction.db")
    before = {}
    if os.path.exists(pdb):
        con = sqlite3.connect(pdb)
        for t in ("predictions", "actuals"):
            try:
                before[t] = con.execute(f"select count(*) from {t}").fetchone()[0]
            except Exception:
                before[t] = None
        con.close()
    d = _mkqfq(300); rdf = _mkraw(300)

    class Q:
        ok = True; source = "tencent"; adjust = "qfq"; reason = None

    monkeypatch.setattr(core, "load_history", lambda code, days=None: (d, Q()))
    monkeypatch.setattr(raw_data, "load_raw", lambda code, days=1500: (rdf, {
        "status": raw_data.VERIFIED_RAW, "ok": True, "source": "sina", "returned_adjust": "none",
        "date_min": str(rdf["date"].iloc[0])[:10], "date_max": str(rdf["date"].iloc[-1])[:10], "n": 300}))
    monkeypatch.setattr(raw_data, "load_corporate_actions",
                        lambda code, coverage_start=None, coverage_end=None: (
                            [], {"status": raw_data.CORP_VERIFIED, "ok": True, "n": 0}))
    rdb = str(tmp_path / "research_v2_16_1_1.db")
    rep = runner_v2.run_research_v2(["600000"], horizons=(1,), mc_sims=100, pred_n_dates=30,
                                    cash_scenarios=(30000,), write_db=True, db_path=rdb)
    assert rep["isolation"]["writes_production"] is False
    assert rep["isolation"]["oos_eligible"] is False
    assert set(rep["strategies"]) == set(runner_v2.ALL_STRATEGIES) | {runner_v2.PASSIVE_STRATEGY}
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
