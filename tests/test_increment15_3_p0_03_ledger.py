"""增量15.3 · P0-03 账户资金账本 —— TP1/TP2 按日期分批结算 + 每日盯市 + 对账（真实纯函数测试，无 Mock 生产流程）。

覆盖：TP1 提前卖出剩余减少 / TP1 现金流当日计入 / TP2 卖出剩余 / TP1 后止损 /
TP1 与 TP2 不同日期 / 同日止盈止损保守止损 / 多股票并发 / 分批中间净值 / 分批对账 /
买入费用致超预算自动减手 / 浮亏进入净值与最大回撤 / 非法参数 / 未平仓 reconciled=False。
"""
from __future__ import annotations

import pytest

from app.prediction.decision import decision_backtest as bt
from app.prediction.decision import formulas as F


# ---------- 直接账本交易构造（用于精确验证账户逐日结算）----------
def _mk_ledger_trade(tid, entry, exit_, buy_cost, buy_shares, sells, marks):
    """sells: [(date, shares, net_proceeds, reason, price)]; marks: {date: close}."""
    ledger = [{"type": "BUY", "date": entry, "shares": buy_shares, "price": marks.get(entry),
               "net_cash_change": -buy_cost, "remaining_shares": buy_shares}]
    rem = buy_shares
    total_sell = 0.0
    for (dt, sh, np_, rs, px) in sells:
        rem -= sh
        total_sell += np_
        ledger.append({"type": "SELL", "date": dt, "shares": sh, "price": px,
                       "net_proceeds": np_, "reason": rs, "remaining_shares": rem})
    net_pnl = total_sell - buy_cost
    return {"prediction_event_id": tid, "entry_date": entry, "exit_date": exit_,
            "invested_cash": buy_cost, "shares": buy_shares,
            "daily_marks": [{"date": d, "close": c} for d, c in marks.items()],
            "ledger": ledger, "net_pnl": net_pnl}


# ---------- simulate_trade 端到端构造 ----------
def _ev(horizon="T+3", anchor=100.0, high=None, low=None):
    return {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": horizon,
            "anchor_close": anchor,
            "pred_distribution": {"high": high or {"p50": 105.0, "p90": 112.0},
                                  "low": low or {"p10": 90.0, "p50": 99.0},
                                  "close": {"p50": 101.0}}}


_BARS_TP = [
    {"date": "2026-01-05", "open": 99, "high": 100, "low": 98, "close": 99},     # fill day
    {"date": "2026-01-06", "open": 100, "high": 106, "low": 99.5, "close": 105},  # TP1 (high>=105)
    {"date": "2026-01-07", "open": 105, "high": 115, "low": 104, "close": 110},   # TP2 (high>=112)
]

_BARS_TP_THEN_STOP = [
    {"date": "2026-01-05", "open": 99, "high": 100, "low": 98, "close": 99},
    {"date": "2026-01-06", "open": 100, "high": 106, "low": 99.5, "close": 105},  # TP1
    {"date": "2026-01-07", "open": 96, "high": 97, "low": 94, "close": 95},        # low<=stop(95)
]


# =================== A. simulate_trade 端到端 ===================
def test_tp1_tp2_partial_dates_and_shares():
    r = bt.simulate_trade(_ev(), _BARS_TP, params={"entry_discount": 0.005, "capital": 100000})
    led = r["ledger"]
    assert led[0]["type"] == "BUY" and led[0]["remaining_shares"] == r["shares"]
    sells = [e for e in led if e["type"] == "SELL"]
    assert len(sells) == 2
    # TP1 与 TP2 在不同日期；TP1 后剩余减少，TP2 后归零
    assert sells[0]["reason"] == "take_profit_1" and sells[1]["reason"] == "take_profit_2"
    assert sells[0]["date"] != sells[1]["date"]
    assert 0 < sells[0]["remaining_shares"] < r["shares"]
    assert sells[1]["remaining_shares"] == 0
    assert sells[0]["shares"] + sells[1]["shares"] == r["shares"]


def test_tp1_then_stop():
    r = bt.simulate_trade(_ev(low={"p10": 95.0}), _BARS_TP_THEN_STOP, params={"entry_discount": 0.005, "capital": 100000})
    reasons = [e["reason"] for e in r["ledger"] if e["type"] == "SELL"]
    assert reasons[0] == "take_profit_1" and reasons[-1] == "stop_loss"


def test_same_bar_tp_and_stop_conservative_stop():
    # 单根退出 bar 同时 high>=tp1 且 low<=stop → 保守先止损
    bars = [{"date": "2026-01-05", "open": 99, "high": 100, "low": 98, "close": 99},
            {"date": "2026-01-06", "open": 100, "high": 106, "low": 94, "close": 100}]
    r = bt.simulate_trade(_ev(horizon="T+2", low={"p10": 95.0}), bars, params={"entry_discount": 0.005, "capital": 100000})
    reasons = [e["reason"] for e in r["ledger"] if e["type"] == "SELL"]
    assert reasons == ["stop_loss"]


def test_budget_reduces_below_one_lot_when_fees_exceed():
    # capital 刚好超过一手毛额但不足含费成本 → 必须减到 0，不能产生虚假有效持仓
    bars = [{"date": "d1", "open": 100, "high": 101, "low": 99, "close": 100},
            {"date": "d2", "open": 101, "high": 103, "low": 100, "close": 102},
            {"date": "d3", "open": 102, "high": 104, "low": 101, "close": 103}]
    ev = _ev(anchor=100.0, high={"p50": 103.0, "p90": 108.0}, low={"p10": 95.0})
    # 一手(100股)@100 = 10000 + 费(5+0.1+5)=10010.1 > 10005 → 减为 0
    r = bt.simulate_trade(ev, bars, params={"entry_discount": 0.0, "capital": 10005})
    assert r["filled"] is False and r.get("reason") == "insufficient_capital_for_one_lot"
    assert r.get("shares", 0) == 0 and r.get("invested_cash", 0) == 0


def test_budget_invested_cost_within_capital():
    r = bt.simulate_trade(_ev(), _BARS_TP, params={"entry_discount": 0.005, "capital": 10100})
    assert r["filled"] is True
    assert 0 < r["invested_cash"] <= 10100 + 1e-9


# =================== B. simulate_account 逐日账本 ===================
def test_tp1_cash_flow_immediate_and_tp2_remainder():
    tr = _mk_ledger_trade(
        "T1", "2026-01-05", "2026-01-07", buy_cost=100000.0, buy_shares=1000,
        sells=[("2026-01-06", 500, 52500.0, "take_profit_1", 105.0),
               ("2026-01-07", 500, 56000.0, "take_profit_2", 112.0)],
        marks={"2026-01-05": 100.0, "2026-01-06": 105.0, "2026-01-07": 112.0})
    acct = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.0)
    assert acct["reconciled"] is True
    # TP2 后归零：期终现金=100000-100000+52500+56000=108500
    assert abs(acct["final_equity"] - 108500.0) < 1e-2
    # TP1 当日现金已计入（>0，买入后当日为 0）
    deq = {d["date"]: d for d in acct["daily_equity"]}
    assert deq["2026-01-05"]["cash"] == 0.0
    assert deq["2026-01-06"]["cash"] == 52500.0
    # 账户净值 = 现金 + 持仓市值（2026-01-06 剩余500*105 + 现金52500）
    assert abs(deq["2026-01-06"]["equity"] - (52500.0 + 500 * 105.0)) < 1e-2


def test_reconciliation_after_partial_sells():
    tr = _mk_ledger_trade(
        "T1", "2026-01-05", "2026-01-07", buy_cost=100000.0, buy_shares=1000,
        sells=[("2026-01-06", 500, 52500.0, "take_profit_1", 105.0),
               ("2026-01-07", 500, 56000.0, "take_profit_2", 112.0)],
        marks={"2026-01-05": 100.0, "2026-01-06": 105.0, "2026-01-07": 112.0})
    acct = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.0)
    assert acct["reconciled"] is True
    assert abs(acct["expected_final_equity"] - (100000 + tr["net_pnl"])) < 1e-2
    assert abs(acct["final_equity"] - acct["expected_final_equity"]) < 1e-2


def test_floating_loss_in_daily_equity_and_drawdown():
    tr = _mk_ledger_trade(
        "T1", "2026-01-05", "2026-01-08", buy_cost=100000.0, buy_shares=1000,
        sells=[("2026-01-08", 1000, 101000.0, "time_exit", 101.0)],
        marks={"2026-01-05": 100.0, "2026-01-06": 90.0, "2026-01-07": 95.0, "2026-01-08": 101.0})
    acct = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.0)
    # 2026-01-06 收盘跌到90 → 浮亏 10% 进入净值与最大回撤
    assert acct["max_drawdown_pct"] is not None and acct["max_drawdown_pct"] > 0.09
    assert acct["unrealized_max_drawdown_abs"] > 0
    deq = {d["date"]: d for d in acct["daily_equity"]}
    assert deq["2026-01-06"]["equity"] < 100000


def test_multi_stock_concurrent_positions():
    tr1 = _mk_ledger_trade("T1", "2026-01-05", "2026-01-07", 50000.0, 500,
                           [("2026-01-07", 500, 51000.0, "time_exit", 102.0)],
                           {"2026-01-05": 100.0, "2026-01-06": 101.0, "2026-01-07": 102.0})
    tr2 = _mk_ledger_trade("T2", "2026-01-06", "2026-01-08", 50000.0, 500,
                           [("2026-01-08", 500, 51500.0, "time_exit", 103.0)],
                           {"2026-01-06": 100.0, "2026-01-07": 102.0, "2026-01-08": 103.0})
    acct = bt.simulate_account([tr1, tr2], initial_capital=100000, position_fraction=1.0)
    assert acct["max_concurrent_positions"] == 2
    assert acct["trades_taken"] == 2
    assert acct["reconciled"] is True


def test_insufficient_cash_skips_trade_with_reason():
    tr1 = _mk_ledger_trade("T1", "2026-01-05", "2026-01-07", 80000.0, 800,
                           [("2026-01-07", 800, 81000.0, "time_exit", 101.25)],
                           {"2026-01-05": 100.0, "2026-01-07": 101.25})
    tr2 = _mk_ledger_trade("T2", "2026-01-06", "2026-01-08", 80000.0, 800,
                           [("2026-01-08", 800, 82000.0, "time_exit", 102.5)],
                           {"2026-01-06": 100.0, "2026-01-08": 102.5})
    acct = bt.simulate_account([tr1, tr2], initial_capital=100000, position_fraction=1.0)
    # 第一笔占 80000，第二笔现金不足 → 跳过
    assert acct["trades_skipped_insufficient_cash"] == 1
    assert acct["max_concurrent_positions"] == 1
    skips = [e for e in acct["ledger"] if e["type"] == "SKIP"]
    assert skips and skips[0]["reason"] == "insufficient_cash_for_trade"


def test_open_position_is_not_reconciled():
    # 只卖出部分 → 期末仍有持仓 → reconciled False
    tr = _mk_ledger_trade("T1", "2026-01-05", "2026-01-07", 100000.0, 1000,
                          [("2026-01-07", 500, 52000.0, "take_profit_1", 104.0)],
                          {"2026-01-05": 100.0, "2026-01-07": 104.0})
    acct = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.0)
    assert acct["reconciled"] is False
    assert acct["open_positions_end"] == 1


def test_invalid_account_parameters_rejected():
    tr = _mk_ledger_trade("T1", "2026-01-05", "2026-01-07", 100000.0, 1000,
                          [("2026-01-07", 1000, 101000.0, "time_exit", 101.0)],
                          {"2026-01-05": 100.0, "2026-01-07": 101.0})
    bad_cap = bt.simulate_account([tr], initial_capital=-5, position_fraction=1.0)
    assert bad_cap["reconciled"] is False and bad_cap.get("formal_ok") is False
    assert any("invalid_initial_capital" in e for e in bad_cap["param_errors"])
    bad_pf = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.5)
    assert bad_pf["reconciled"] is False
    assert any("invalid_position_fraction" in e for e in bad_pf["param_errors"])


def test_ledger_events_traceable_fields():
    tr = _mk_ledger_trade("T1", "2026-01-05", "2026-01-07", 100000.0, 1000,
                          [("2026-01-06", 500, 52500.0, "take_profit_1", 105.0),
                           ("2026-01-07", 500, 56000.0, "take_profit_2", 112.0)],
                          {"2026-01-05": 100.0, "2026-01-06": 105.0, "2026-01-07": 112.0})
    acct = bt.simulate_account([tr], initial_capital=100000, position_fraction=1.0)
    buy = [e for e in acct["ledger"] if e["type"] == "BUY"][0]
    for k in ("trade_id", "date", "shares", "net_cash_change", "remaining_shares"):
        assert k in buy
    sell = [e for e in acct["ledger"] if e["type"] == "SELL"][0]
    for k in ("trade_id", "date", "shares", "price", "net_proceeds", "reason", "remaining_shares"):
        assert k in sell
