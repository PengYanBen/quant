"""增量15.6 · P0-03 账户账本继续加固 —— 真实纯函数测试（无 Mock 生产流程）。

A. Legacy 未知股数分支：负股/零股/无可核实股数不得制造卖出现金流；仅当具备明确来源 + settlement 类型
   且股数>0 可核实才可入账。B. 过期收盘价估值：标记 valuation_date / stale_mark / mark_age_days /
   valuation_gap_days；旧价冒充当日 → STALE_ESTIMATE，不可作为完整净值证据（不完整对账）。
覆盖负向 + 正向。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt


def _mk_ledger_trade(tid, entry, exit_, buy_cost, buy_shares, sells, marks):
    ledger = [{"type": "BUY", "date": entry, "shares": buy_shares, "price": marks.get(entry),
               "net_cash_change": -buy_cost, "remaining_shares": buy_shares}]
    rem = buy_shares
    total_sell = 0.0
    for (dt, sh, np_, rs, px) in sells:
        rem -= sh
        total_sell += np_
        ledger.append({"type": "SELL", "date": dt, "shares": sh, "price": px,
                       "net_proceeds": np_, "reason": rs, "remaining_shares": rem})
    return {"prediction_event_id": tid, "entry_date": entry, "exit_date": exit_,
            "invested_cash": buy_cost, "shares": buy_shares,
            "daily_marks": [{"date": d, "close": c} for d, c in marks.items()],
            "ledger": ledger, "net_pnl": total_sell - buy_cost}


def _legacy_trade(tid, entry, exit_, buy_cost, sell_shares, net_proceeds, marks, extra=None):
    # buy_shares=0（无法核实买入股数）→ 触发 legacy 分支
    t = {"prediction_event_id": tid, "filled": True, "entry_date": entry, "exit_date": exit_,
         "invested_cash": buy_cost, "shares": 0, "net_pnl": net_proceeds - buy_cost,
         "daily_marks": [{"date": d, "close": c} for d, c in marks.items()],
         "ledger": [{"type": "BUY", "date": entry, "shares": 0, "price": marks.get(entry),
                     "net_cash_change": -buy_cost, "remaining_shares": 0},
                    {"type": "SELL", "date": exit_, "shares": sell_shares, "price": marks.get(exit_),
                     "net_proceeds": net_proceeds, "reason": "time_exit", "remaining_shares": 0}]}
    if extra:
        t.update(extra)
    return t


# ================= A. Legacy 未知股数 =================
def test_legacy_no_source_rejected_no_fake_cash():
    tr = _legacy_trade("L1", "2026-01-02", "2026-01-05", 100000.0, 1000, 90000.0,
                       {"2026-01-02": 100.0, "2026-01-05": 90.0})
    acct = bt.simulate_account([tr], 100000, 1.0)
    assert acct["final_cash"] == 0.0                       # 未虚增卖出现金
    assert acct["ledger_integrity"] is False
    assert acct["reconciled"] is False
    assert any(a["reason"] == "legacy_unverifiable_sell" for a in acct["sell_anomalies"])


def test_legacy_zero_shares_rejected():
    tr = _legacy_trade("L1", "2026-01-02", "2026-01-05", 100000.0, 0, 0.0,
                       {"2026-01-02": 100.0, "2026-01-05": 90.0})
    acct = bt.simulate_account([tr], 100000, 1.0)
    assert acct["final_cash"] == 0.0
    assert any(a["reason"] == "legacy_unverifiable_sell" for a in acct["sell_anomalies"])


def test_legacy_with_source_and_settlement_allowed():
    tr = _legacy_trade("L1", "2026-01-02", "2026-01-05", 100000.0, 1000, 90000.0,
                       {"2026-01-02": 100.0, "2026-01-05": 90.0},
                       extra={"legacy_source": "broker_export", "legacy_settlement_type": "cash_settled"})
    acct = bt.simulate_account([tr], 100000, 1.0)
    assert abs(acct["final_cash"] - 90000.0) < 1e-2       # 合法 legacy 卖出正常入账
    assert acct["ledger_integrity"] is True
    assert not any(a["reason"] == "legacy_unverifiable_sell" for a in acct["sell_anomalies"])


# ================= B. 过期收盘价估值 =================
def test_consecutive_closes_not_stale():
    tr = _mk_ledger_trade("T1", "2026-01-02", "2026-01-04", 100000.0, 1000,
                          [("2026-01-04", 1000, 101000.0, "time_exit", 101.0)],
                          {"2026-01-02": 100.0, "2026-01-03": 100.5, "2026-01-04": 101.0})
    acct = bt.simulate_account([tr], 100000, 1.0)
    deq = {d["date"]: d for d in acct["daily_equity"]}
    for dt in ("2026-01-02", "2026-01-03", "2026-01-04"):
        assert deq[dt]["stale_mark"] is False
    assert acct["stale_valuation_detected"] is False
    assert acct["reconciled"] is True


def test_missing_close_marks_stale_then_recovery():
    # B 缺 01-03 收盘（A 有 → 01-03 仍是估值日），B 沿用旧价 → stale_mark, mark_age_days=1；01-04 恢复
    A = _mk_ledger_trade("A", "2026-01-02", "2026-01-05", 50000.0, 500,
                         [("2026-01-05", 500, 51000.0, "time_exit", 102.0)],
                         {"2026-01-02": 100.0, "2026-01-03": 101.0, "2026-01-04": 101.5, "2026-01-05": 102.0})
    B = _mk_ledger_trade("B", "2026-01-02", "2026-01-05", 50000.0, 500,
                         [("2026-01-05", 500, 51000.0, "time_exit", 102.0)],
                         {"2026-01-02": 100.0, "2026-01-04": 101.5, "2026-01-05": 102.0})  # 缺 01-03
    acct = bt.simulate_account([A, B], 100000, 1.0)
    deq = {d["date"]: d for d in acct["daily_equity"]}
    assert deq["2026-01-03"]["stale_mark"] is True
    assert deq["2026-01-03"]["mark_age_days"] == 1
    assert deq["2026-01-04"]["stale_mark"] is False       # 恢复新价 → 解除
    assert acct["stale_valuation_detected"] is True
    assert acct["reconciled"] is False                    # 存在陈旧估值 → 不完整对账


def test_multi_day_missing_age_increments():
    A = _mk_ledger_trade("A", "2026-01-02", "2026-01-06", 50000.0, 500,
                         [("2026-01-06", 500, 51000.0, "time_exit", 102.0)],
                         {"2026-01-02": 100.0, "2026-01-03": 101.0, "2026-01-04": 101.5,
                          "2026-01-05": 101.8, "2026-01-06": 102.0})
    B = _mk_ledger_trade("B", "2026-01-02", "2026-01-06", 50000.0, 500,
                         [("2026-01-06", 500, 51000.0, "time_exit", 102.0)],
                         {"2026-01-02": 100.0, "2026-01-06": 102.0})  # 缺 03/04/05
    acct = bt.simulate_account([A, B], 100000, 1.0)
    deq = {d["date"]: d for d in acct["daily_equity"]}
    assert deq["2026-01-03"]["mark_age_days"] == 1
    assert deq["2026-01-04"]["mark_age_days"] == 2
    assert deq["2026-01-05"]["mark_age_days"] == 3
    assert acct["max_mark_age_days"] == 3
