"""增量15.4 · P0-03 账户账本边界加固（真实纯函数测试，无 Mock）。

覆盖：超卖(SELL>剩余)拒绝并记录、负数/零股卖出拒绝、未平仓交易不静默排除(进入账户并阻断完美对账)、
正常完成交易仍可对账。异常一律 reconciled=False。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt


def _marks(d1, d2, c1=100.0, c2=100.0):
    return [{"date": d1, "close": c1}, {"date": d2, "close": c2}]


def _trade(ledger, entry, exit_, buy_cost, shares, net_pnl, marks, filled=True):
    return {"prediction_event_id": "T1", "filled": filled, "entry_date": entry, "exit_date": exit_,
            "invested_cash": buy_cost, "shares": shares, "net_pnl": net_pnl,
            "daily_marks": marks, "ledger": ledger}


def test_oversell_rejected_and_unreconciled():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-03", "shares": 1500, "price": 100.0,
         "net_proceeds": 150000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    acct = bt.simulate_account([_trade(ledger, "2026-01-02", "2026-01-03", 100000.0, 1000, 50000.0,
                                       _marks("2026-01-02", "2026-01-03"))], 100000, 1.0)
    assert any(a["reason"] == "oversell" for a in acct["sell_anomalies"])
    assert acct["reconciled"] is False


def test_negative_sell_shares_rejected():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-03", "shares": -100, "price": 100.0,
         "net_proceeds": -10000.0, "reason": "x", "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-04", "shares": 1000, "price": 100.0,
         "net_proceeds": 100000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    acct = bt.simulate_account([_trade(ledger, "2026-01-02", "2026-01-04", 100000.0, 1000, 0.0,
                                       _marks("2026-01-02", "2026-01-04"))], 100000, 1.0)
    assert any(a["reason"] == "non_positive_sell_shares" for a in acct["sell_anomalies"])
    assert acct["reconciled"] is False


def test_zero_sell_shares_rejected():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-03", "shares": 0, "price": 100.0,
         "net_proceeds": 0.0, "reason": "x", "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-04", "shares": 1000, "price": 100.0,
         "net_proceeds": 100000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    acct = bt.simulate_account([_trade(ledger, "2026-01-02", "2026-01-04", 100000.0, 1000, 0.0,
                                       _marks("2026-01-02", "2026-01-04"))], 100000, 1.0)
    assert any(a["reason"] == "non_positive_sell_shares" for a in acct["sell_anomalies"])
    assert acct["reconciled"] is False


def test_open_position_not_silently_excluded():
    # 已成交但未平仓：不得被静默排除，须计入未平仓并阻断完美对账
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
    ]
    trade = _trade(ledger, "2026-01-02", None, 100000.0, 1000, None,
                   _marks("2026-01-02", "2026-01-03", 100.0, 101.0))
    trade["exit_date"] = None
    trade["net_pnl"] = None
    acct = bt.simulate_account([trade], 100000, 1.0)
    assert acct["open_positions_unsettled"] >= 1
    assert acct["reconciled"] is False


def test_normal_completed_trade_still_reconciles():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-03", "shares": 1000, "price": 101.0,
         "net_proceeds": 101000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    acct = bt.simulate_account([_trade(ledger, "2026-01-02", "2026-01-03", 100000.0, 1000, 1000.0,
                                       _marks("2026-01-02", "2026-01-03"))], 100000, 1.0)
    assert acct["sell_anomalies"] == []
    assert acct["reconciled"] is True
    assert abs(acct["final_equity"] - 101000.0) < 1e-2
