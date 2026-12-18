"""增量15.5 · P0-03 账户账本加固（真实纯函数测试，无 Mock）。

针对 15.4 复审确认的缺陷：
1) 超卖曾裁剪股数后仍按原始 net_proceeds 增加现金 → 制造虚假现金/净值。修复后：整笔 SELL 拒绝入账，
   不增加现金、不减少持仓，标记 ledger_integrity=False / reconciled=False，异常交易不产生虚假已实现收益。
2) 已成交但未平仓的交易曾只被单独统计、未真正进入账户净值。修复后：买入扣现金、剩余股数进入 active、
   每日收盘盯市、未实现盈亏计入每日净值；无可靠收盘价则标记 valuation_gaps 并阻断完整对账。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt


def _marks(pairs):
    return [{"date": d, "close": c} for d, c in pairs]


def _trade(tid, entry, exit_, buy_cost, shares, net_pnl, marks, ledger, filled=True):
    return {"prediction_event_id": tid, "filled": filled, "entry_date": entry, "exit_date": exit_,
            "invested_cash": buy_cost, "shares": shares, "net_pnl": net_pnl,
            "daily_marks": marks, "ledger": ledger}


# ============ 1) 超卖不得增加虚假现金 ============
def test_oversell_does_not_inflate_cash():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        # SELL 1500 > 持仓 1000：原始净收入 150000 不得入账
        {"type": "SELL", "date": "2026-01-03", "shares": 1500, "price": 100.0,
         "net_proceeds": 150000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    tr = _trade("T1", "2026-01-02", "2026-01-03", 100000.0, 1000, 50000.0,
                _marks([("2026-01-02", 100.0), ("2026-01-03", 100.0)]), ledger)
    acct = bt.simulate_account([tr], 100000, 1.0)
    # 超卖整笔拒绝：买入后现金为 0，卖出不得增加现金
    assert abs(acct["final_cash"] - 0.0) < 1e-2, acct["final_cash"]
    # 净值 = 现金0 + 仍持有的 1000 股 * 100 = 100000，绝不是伪造的 150000
    assert abs(acct["final_equity"] - 100000.0) < 1e-2, acct["final_equity"]
    assert acct["ledger_integrity"] is False
    assert acct["reconciled"] is False
    assert any(a["reason"] == "oversell" for a in acct["sell_anomalies"])
    assert any(e["type"] == "SELL_REJECTED" for e in acct["ledger"])


def test_oversell_position_not_reduced_and_no_fake_realized():
    ledger = [
        {"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
         "net_cash_change": -100000.0, "remaining_shares": 1000},
        {"type": "SELL", "date": "2026-01-03", "shares": 1200, "price": 100.0,
         "net_proceeds": 120000.0, "reason": "time_exit", "remaining_shares": 0},
    ]
    tr = _trade("T1", "2026-01-02", "2026-01-03", 100000.0, 1000, 20000.0,
                _marks([("2026-01-02", 100.0), ("2026-01-03", 100.0)]), ledger)
    acct = bt.simulate_account([tr], 100000, 1.0)
    # 持仓不得被降低（仍 1000 股未平仓）；不得把超卖原始收入当已实现收益
    assert acct["open_positions_end"] == 1
    assert abs(acct["final_equity"] - 100000.0) < 1e-2
    # 若按旧缺陷：现金会虚增到 120000，净值虚增为 120000。此处必须显著低于该值。
    assert acct["final_equity"] < 110000.0


# ============ 2) 未平仓交易必须进入每日持仓市值与净值 ============
def test_open_position_enters_daily_equity_and_unrealized():
    ledger = [{"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
               "net_cash_change": -100000.0, "remaining_shares": 1000}]
    tr = _trade("T1", "2026-01-02", None, 100000.0, 1000, None,
                _marks([("2026-01-02", 100.0), ("2026-01-03", 105.0)]), ledger)
    acct = bt.simulate_account([tr], 100000, 1.0)
    deq = {d["date"]: d for d in acct["daily_equity"]}
    # 买入后现金 0，持仓按收盘盯市进入净值
    assert abs(deq["2026-01-02"]["equity"] - 100000.0) < 1e-2
    assert abs(deq["2026-01-03"]["equity"] - 105000.0) < 1e-2
    # 未实现盈亏进入净值（day2 浮盈 5000）
    assert abs(deq["2026-01-03"]["unrealized_pnl"] - 5000.0) < 1e-2
    # 正常未平仓不是超卖：不产生 sell_anomalies，但不可完整对账、资产完整包含仓位
    assert acct["sell_anomalies"] == []
    assert acct["open_positions_end"] == 1
    assert acct["reconciled"] is False
    assert acct["valuation_gaps"] == []


def test_open_position_missing_close_marks_valuation_gap():
    # 未平仓且无任何收盘价 → 标记估值缺失，阻断完整净值验证，但按成本近似不虚增
    ledger = [{"type": "BUY", "date": "2026-01-02", "shares": 1000, "price": 100.0,
               "net_cash_change": -100000.0, "remaining_shares": 1000}]
    tr = _trade("T1", "2026-01-02", None, 100000.0, 1000, None, [], ledger)
    acct = bt.simulate_account([tr], 100000, 1.0)
    assert acct["open_positions_end"] == 1
    assert len(acct["valuation_gaps"]) >= 1
    assert acct["reconciled"] is False
    assert abs(acct["final_equity"] - 100000.0) < 1e-2


# ============ 3) 正常完成交易仍可完整对账（回归保护）============
def test_closed_and_open_mixed_blocks_reconciliation():
    closed = _trade(
        "T1", "2026-01-02", "2026-01-03", 50000.0, 500, 1000.0,
        _marks([("2026-01-02", 100.0), ("2026-01-03", 102.0)]),
        [{"type": "BUY", "date": "2026-01-02", "shares": 500, "price": 100.0,
          "net_cash_change": -50000.0, "remaining_shares": 500},
         {"type": "SELL", "date": "2026-01-03", "shares": 500, "price": 102.0,
          "net_proceeds": 51000.0, "reason": "time_exit", "remaining_shares": 0}])
    openp = _trade(
        "T2", "2026-01-02", None, 40000.0, 400, None,
        _marks([("2026-01-02", 100.0), ("2026-01-03", 101.0)]),
        [{"type": "BUY", "date": "2026-01-02", "shares": 400, "price": 100.0,
          "net_cash_change": -40000.0, "remaining_shares": 400}])
    acct = bt.simulate_account([closed, openp], 100000, 1.0)
    # 同时持有已平仓与未平仓 → 不可完整对账，但两者都进入账本
    assert acct["reconciled"] is False
    assert acct["open_positions_end"] == 1
    assert acct["trades_taken"] == 2
    # 期末净值 = 现金(100000-50000-40000+51000=61000) + 未平仓 400*101 = 101400
    assert abs(acct["final_equity"] - 101400.0) < 1e-2
