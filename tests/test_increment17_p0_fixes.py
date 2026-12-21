"""Increment 17 — P0-01 / P0-02 前置修正针对性测试（离线，无网络）。

覆盖规范 §二 要求：

P0-01 被动基准严格等权资金分配：
  - 等权组合可充分建仓 → FULL_EQUAL_WEIGHT，且各股权重相等；
  - 价格/资金导致某股买不起整手 → 不回退占用全部剩余现金、保留现金、标记 PARTIAL_ALLOCATION；
  - 未建仓股票 / 未投资现金 / 每股权重如实记录；
  - 建仓顺序不影响资金分配。

P0-02 配对交易送转股数与资金利用率：
  - 普通交易无公司行为：exit_shares == shares；
  - 送股/转股：exit_shares = round(shares × corp_mult)；
  - 现金分红：dividend_per_share 正确（短期红利税）；
  - 分红与送转同时发生；
  - 配对两侧出售数量各自正确（按各自退出日的公司行为调整）；
  - 分红/送转后组合资金利用率不虚高（invested 用原始投入成本，不随送转膨胀）。
"""
import numpy as np
import pandas as pd
import pytest

from app.prediction.research import portfolio, runner_v2, execution
from app.prediction.decision import formulas as F

CFG = execution.default_cfg()


# ---------------- helpers ----------------
def _raw(rows, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame({
        "date": dates,
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows],
        "volume": [r[4] for r in rows],
    })


def _flat(n, px, start="2024-01-02"):
    return _raw([(px, px, px, px, 2e6)] * n, start)


def _order(code, entry_i, deadline_i, df, tp=None, stop=None,
           strat="statistical_mc_path", sid="s", entry_ok=True):
    ds = lambda i: str(df["date"].iloc[i])[:10]
    return {"code": code, "strategy": strat, "horizon": 3,
            "prediction_date": ds(entry_i - 1), "sample_id": sid,
            "entry_date": ds(entry_i), "deadline_date": ds(deadline_i),
            "entry_open_raw": float(df["open"].iloc[entry_i]),
            "tp": tp, "stop": stop, "entry_ok": entry_ok}


# =================== P0-02 ===================

def test_p02_exit_shares_no_corp_action():
    """普通交易无公司行为：exit_shares == shares，corp_mult == 1。"""
    df = _flat(6, 10.0); raw = {"600000": df}; idx = portfolio.RawIndex(raw)
    o = _order("600000", 1, 4, df)
    r = portfolio.resolve_order_exit(o, idx, {}, CFG, shares=1000)
    assert r["status"] == "FILLED"
    assert r["corp_mult"] == 1.0
    assert r["exit_shares"] == 1000


def test_p02_exit_shares_after_split():
    """送股/转股：exit_shares = round(shares × corp_mult)。"""
    df = _flat(6, 10.0); raw = {"600000": df}; idx = portfolio.RawIndex(raw)
    ex = str(df["date"].iloc[2])[:10]
    corp = {"600000": [{"ex_date": ex, "cash_per_share": 0.0, "share_multiplier": 2.0}]}
    o = _order("600000", 1, 4, df)
    r = portfolio.resolve_order_exit(o, idx, corp, CFG, shares=1000)
    assert r["status"] == "FILLED"
    assert r["corp_mult"] == 2.0
    assert r["exit_shares"] == 2000


def test_p02_cash_dividend():
    """现金分红：dividend_per_share = 每股现金 × (1 - 短期红利税)，股数不变。"""
    df = _flat(6, 10.0); raw = {"600000": df}; idx = portfolio.RawIndex(raw)
    ex = str(df["date"].iloc[2])[:10]
    corp = {"600000": [{"ex_date": ex, "cash_per_share": 0.5, "share_multiplier": 1.0}]}
    o = _order("600000", 1, 4, df)
    r = portfolio.resolve_order_exit(o, idx, corp, CFG, shares=1000)
    assert r["status"] == "FILLED"
    assert r["exit_shares"] == 1000
    assert abs(r["dividend_per_share"] - 0.5 * (1 - 0.20)) < 1e-9


def test_p02_dividend_and_split_together():
    """现金分红与送转同时发生：股数按倍数调整、分红按除权前股数累计。"""
    df = _flat(6, 10.0); raw = {"600000": df}; idx = portfolio.RawIndex(raw)
    ex = str(df["date"].iloc[2])[:10]
    corp = {"600000": [{"ex_date": ex, "cash_per_share": 0.5, "share_multiplier": 1.5}]}
    o = _order("600000", 1, 4, df)
    r = portfolio.resolve_order_exit(o, idx, corp, CFG, shares=1000)
    assert r["exit_shares"] == 1500
    assert abs(r["dividend_per_share"] - 0.5 * (1 - 0.20)) < 1e-9


def test_p02_paired_both_sides_exit_shares_correct():
    """配对两侧出售数量：path 在除权前止盈(股数=原始)，hold 在除权后时间退出(股数=×2)；
    并验证 hold 收益接近盈亏平衡（若用原始 shares 会错记为 ≈-50%）。"""
    rows = [
        (10, 10, 10, 10, 2e6),      # d0
        (10, 10, 10, 10, 2e6),      # d1 entry(open=10)
        (10, 11, 10, 10.2, 2e6),    # d2 high=11 → path TP(10.8)（除权前）
        (5, 5, 5, 5, 2e6),          # d3 ex-date 2:1 拆股 → 价格 10→5
        (5, 5, 5, 5, 2e6),          # d4
        (5, 5, 5, 5, 2e6),          # d5 deadline（hold 时间退出，除权后）
    ]
    df = _raw(rows); raw = {"600000": df}; idx = portfolio.RawIndex(raw)
    ex = str(df["date"].iloc[3])[:10]
    corp = {"600000": [{"ex_date": ex, "cash_per_share": 0.0, "share_multiplier": 2.0}]}
    po = _order("600000", 1, 5, df, tp=10.8, stop=9.0, strat="statistical_mc_path", sid="s1")
    mo = _order("600000", 1, 5, df, tp=None, stop=None, strat="MATCHED_ENTRY_HOLD", sid="s1")

    rp = portfolio.resolve_order_exit(po, idx, corp, CFG, shares=1000)
    rm = portfolio.resolve_order_exit(mo, idx, corp, CFG, shares=1000)
    assert rp["exit_reason"] == "TP" and rp["corp_mult"] == 1.0 and rp["exit_shares"] == 1000
    assert rm["exit_reason"] == "TIME" and rm["corp_mult"] == 2.0 and rm["exit_shares"] == 2000

    res = runner_v2._paired_trade_eval([po], [mo], idx, corp, CFG)
    assert res["n_pairs"] == 1
    # 修正后 hold 侧按 2000 股卖出 → 近似盈亏平衡；若仍用原始 1000 股会错记为 ≈-50%
    assert res["mean_hold_net_return"] > -0.10
    assert res["mean_path_net_return"] > res["mean_hold_net_return"]


def test_p02_capital_utilization_not_inflated_after_split():
    """分红/送转后资金利用率不虚高：送转使持仓股数翻倍，但 invested 用原始投入成本不翻倍。"""
    rows = [
        (10, 10, 10, 10, 2e6),      # d0
        (10, 10, 10, 10, 2e6),      # d1 entry(open=10)
        (5, 5, 5, 5, 2e6),          # d2 ex-date 2:1 → 价格 10→5
        (5, 5, 5, 5, 2e6),          # d3
        (5, 5, 5, 5, 2e6),          # d4
        (5, 5, 5, 5, 2e6),          # d5
    ]
    df = _raw(rows); raw = {"600000": df}
    ex = str(df["date"].iloc[2])[:10]
    corp = {"600000": [{"ex_date": ex, "cash_per_share": 0.0, "share_multiplier": 2.0}]}
    o = _order("600000", 1, 5, df)   # no tp/stop → 时间退出 d5
    res = portfolio.simulate_portfolio([o], raw, corp, CFG, initial_cash=100000)

    # 拆股确实发生：成交股数翻倍
    assert len(res["trades"]) == 1 and res["trades"][0]["shares"] == 3800  # 1900 → ×2
    # invested 不因送转翻倍（原始投入 ~19000，而非 3800×10=38000）
    max_invested = max(x["invested"] for x in res["equity_curve"])
    assert max_invested <= 20000, "送转后 invested 不应按调整后股数×原始价膨胀"
    assert res["metrics"]["capital_utilization"] < 0.25


# =================== P0-01 ===================

def test_p01_passive_equal_weight_full_allocation():
    """3 只都能买得起整手 → 严格等权全部建仓，各股权重相等，几乎无闲置现金。"""
    n = 6
    raw = {"600000": _flat(n, 10.0), "600519": _flat(n, 10.0), "000001": _flat(n, 10.0)}
    buy = str(next(iter(raw.values()))["date"].iloc[1])[:10]
    end = str(next(iter(raw.values()))["date"].iloc[-1])[:10]
    res = runner_v2._passive_buy_and_hold(raw, {}, CFG, 30000.0, buy, end)
    al = res["allocation"]
    assert al["n_target"] == 3 and al["n_built"] == 3
    assert al["allocation_status"] == "FULL_EQUAL_WEIGHT"
    assert al["target_cash_per_stock"] == 10000.0
    ws = list(al["per_stock_weight_of_initial_cash"].values())
    assert len(ws) == 3 and (max(ws) - min(ws)) < 1e-6, "全部建仓时应严格等权"
    assert all(0.28 < w < 0.34 for w in ws)
    assert 2500 < al["uninvested_cash"] < 3200


def test_p01_passive_partial_allocation_no_cash_grab():
    """某股目标资金买不起整手 → 不建仓、不回退占用全部剩余现金、保留现金、标 PARTIAL。"""
    n = 6
    raw = {"CHEAP1": _flat(n, 10.0), "EXP": _flat(n, 200.0), "CHEAP2": _flat(n, 10.0)}
    buy = str(next(iter(raw.values()))["date"].iloc[1])[:10]
    end = str(next(iter(raw.values()))["date"].iloc[-1])[:10]
    res = runner_v2._passive_buy_and_hold(raw, {}, CFG, 30000.0, buy, end)
    al = res["allocation"]
    assert al["n_target"] == 3 and al["n_built"] == 2
    assert al["allocation_status"] == "PARTIAL_ALLOCATION"
    unbuilt = {u["code"]: u["reason"] for u in al["unbuilt"]}
    assert "EXP" in unbuilt and unbuilt["EXP"] == "target_below_one_lot"
    # 高价股未占用剩余现金：闲置现金 ≈ 为其保留的目标资金(10000) + 零钱
    assert al["uninvested_cash"] > 8000
    # 已建仓的两只仍等权，且没有哪只吃掉全部现金
    ws = list(al["per_stock_weight_of_initial_cash"].values())
    assert len(ws) == 2 and (max(ws) - min(ws)) < 1e-6
    assert max(ws) < 0.40


def test_p01_passive_allocation_order_independent():
    """建仓顺序不影响资金分配（目标资金固定，与字典/遍历顺序无关）。"""
    n = 6
    dfc = _flat(n, 10.0); dfe = _flat(n, 200.0)
    panel_a = {"CHEAP": dfc.copy(), "EXP": dfe.copy()}
    panel_b = {"EXP": dfe.copy(), "CHEAP": dfc.copy()}
    buy = str(dfc["date"].iloc[1])[:10]
    end = str(dfc["date"].iloc[-1])[:10]
    ra = runner_v2._passive_buy_and_hold(panel_a, {}, CFG, 20000.0, buy, end)
    rb = runner_v2._passive_buy_and_hold(panel_b, {}, CFG, 20000.0, buy, end)
    assert ra["allocation"]["n_built"] == rb["allocation"]["n_built"]
    assert ra["allocation"]["per_stock_weight_of_initial_cash"] == \
        rb["allocation"]["per_stock_weight_of_initial_cash"]
    assert ra["allocation"]["uninvested_cash"] == rb["allocation"]["uninvested_cash"]


def test_p01_default_mode_unchanged_for_other_strategies():
    """默认 allocation_mode='cash_capped'：普通策略仍保留原行为（不返回 allocation 块）。"""
    rows = [(10, 10.1, 9.9, 10, 2e6)] * 6
    raw = {"600000": _raw(rows)}
    o = _order("600000", 1, 4, raw["600000"], strat="rolling_unconditional_hold")
    res = portfolio.simulate_portfolio([o], raw, {}, CFG, initial_cash=100000)
    assert "allocation" not in res  # 仅 passive 等权模式才附带
