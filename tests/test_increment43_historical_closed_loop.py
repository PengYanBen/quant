"""Increment 43 · 历史 Walk-forward 交易决策闭环回归（P0-01 / P0-02）。

P0-01：交易成交/持仓/资金账本使用 raw 未复权 OHLC + 公司行为（现金分红入现金、
       送转调整持股与止盈止损、除权参考价不被误判为跌停）；qfq 仅用于预测。
P0-02：预测周期与计划退出日严格对应；T+1 预测(目标日=买入日)当日不可卖出，
       不得仅改 target_date 沿用不匹配分布 -> 不可交易。
"""
from __future__ import annotations

import pandas as pd
import pytest

from app.prediction.decision import formulas as F
from app.prediction.research import historical_oos as ho
from app.prediction.research import portfolio


# ---------------- 通用构造 ----------------
def _dates(n=8):
    return pd.bdate_range("2026-01-05", periods=n)


def _df(dates, price):
    return pd.DataFrame({
        "date": list(dates),
        "open": [price] * len(dates), "high": [price] * len(dates),
        "low": [price] * len(dates), "close": [price] * len(dates),
        "volume": [1_000_000.0] * len(dates),
    })


# ============================================================
# P0-01: 公司行为解析
# ============================================================
def test_build_corp_actions_parses_cash_and_split():
    div = pd.DataFrame([
        {"dividOperateDate": "2024-07-18", "dividCashPsBeforeTax": "0.321",
         "dividStocksPs": "0", "dividReserveToStockPs": ""},
        {"dividOperateDate": "2025-07-16", "dividCashPsBeforeTax": "0.41",
         "dividStocksPs": "0.5", "dividReserveToStockPs": "0.2"},
    ])
    acts = ho.build_corp_actions("600000", div)
    assert len(acts) == 2
    assert acts[0]["ex_date"] == "2024-07-18"
    assert abs(acts[0]["cash_per_share"] - 0.321) < 1e-9
    assert acts[0]["share_multiplier"] == 1.0
    # 送股0.5 + 转增0.2 => share_multiplier = 1.7
    assert abs(acts[1]["share_multiplier"] - 1.7) < 1e-9
    assert abs(acts[1]["cash_per_share"] - 0.41) < 1e-9
    # 无分红 -> 空列表（合法：无公司行为）
    assert ho.build_corp_actions("600000", pd.DataFrame()) == []


# ============================================================
# P0-01: raw≠qfq，成交价必须用 raw，而非 qfq
# ============================================================
def test_simulate_decisions_executes_at_raw_not_qfq_price():
    dates = _dates(6)
    qfq = _df(dates, 10.0)          # 预测用 qfq
    raw = _df(dates, 12.0)          # 真实成交用 raw（qfq*1.2）
    dec = {
        "sample_id": "s1", "code": "600000", "prediction_date": str(dates[0].date()),
        "label_date": str(dates[2].date()), "horizon": 2, "model": "statistical_mc",
        "risk_quantile": "p75", "approved_for_simulation": True, "t_index": 0,
        "buy_high": 10.5, "stop_ref": 5.0, "order_shares": 1000,
        "sell": {"take_profit_1": 100.0},
    }
    res_raw = ho.simulate_decisions("600000", qfq, [dec], F.TradingCostConfig(), 100_000.0,
                                    raw_df=raw, corp_actions={"600000": []})
    assert res_raw["metrics"]["trading_data_source"] == "raw+corphandled"
    assert res_raw["trades"], res_raw["metrics"].get("entry_skip_reasons")
    # 成交价 = raw open 12.0（qfq->raw conv=1.2, max_buy=10.5*1.2=12.6 >= 12.0）
    assert abs(res_raw["trades"][0]["entry_price"] - 12.0) < 1e-6

    res_qfq = ho.simulate_decisions("600000", qfq, [dec], F.TradingCostConfig(), 100_000.0)
    assert res_qfq["metrics"]["trading_data_source"] == "qfq_fallback"
    assert abs(res_qfq["trades"][0]["entry_price"] - 10.0) < 1e-6


# ============================================================
# P0-01: 现金分红入现金
# ============================================================
def test_portfolio_books_cash_dividend_into_cash():
    dates = _dates(6)
    raw = _df(dates, 10.0)
    order = {
        "code": "600000", "strategy": "x", "horizon": 2,
        "entry_date": str(dates[1].date()), "deadline_date": str(dates[4].date()),
        "entry_open_raw": 10.0, "tp": None, "stop": None, "entry_ok": True,
        "sample_id": "s", "prediction_date": str(dates[0].date()), "algorithm_version": "v",
    }
    corp = {"600000": [{"ex_date": str(dates[2].date()), "share_multiplier": 1.0,
                        "cash_per_share": 0.5}]}
    res = portfolio.simulate_portfolio([order], {"600000": raw}, corp,
                                       F.TradingCostConfig(), initial_cash=100_000.0,
                                       max_positions=1, liquidate_at_end=True)
    trades = res["trades"]
    assert trades, res
    tr = trades[0]
    assert tr["div_cash"] > 0
    # 现金分红 = 持股 * 0.5 * (1 - 20%红利税)
    assert abs(tr["div_cash"] - tr["shares"] * 0.5 * 0.8) < 1.0


# ============================================================
# P0-01: 送转股 2:1，持股翻倍且不被误判跌停（除权参考价）
# ============================================================
def test_portfolio_split_doubles_shares_without_false_limit_down():
    dates = _dates(6)
    # 除权日 dates[2] 起 2:1，价格 10 -> 5
    closes = [10.0, 10.0, 5.0, 5.0, 5.0, 5.0]
    raw = pd.DataFrame({"date": list(dates), "open": closes, "high": closes,
                        "low": closes, "close": closes, "volume": [1_000_000.0] * 6})
    order = {
        "code": "600000", "strategy": "x", "horizon": 3,
        "entry_date": str(dates[1].date()), "deadline_date": str(dates[4].date()),
        "entry_open_raw": 10.0, "tp": None, "stop": None, "entry_ok": True,
        "sample_id": "s", "prediction_date": str(dates[0].date()), "algorithm_version": "v",
    }
    corp = {"600000": [{"ex_date": str(dates[2].date()), "share_multiplier": 2.0,
                        "cash_per_share": 0.0}]}
    res = portfolio.simulate_portfolio([order], {"600000": raw}, corp,
                                       F.TradingCostConfig(), initial_cash=100_000.0,
                                       max_positions=1, liquidate_at_end=True)
    trades = res["trades"]
    assert trades, res
    tr = trades[0]
    # 入场约 9900 股，拆股后约 19800 股（>1.5 倍即可，规避取整细节）
    assert tr["shares"] > 14_000
    # 若被误判为一字跌停，止损/时间退出都会被 BLOCKED，这里应能正常以 ~5 元平仓
    assert abs(tr["exit_price"] - 5.0) < 1.0


# ============================================================
# P0-02: enrich_samples 日期契约（T+1 不可交易；T+3 目标日=退出日）
# ============================================================
def test_enrich_date_contract_t1_not_tradable_t3_aligned():
    n = 12
    dates = _dates(n)
    df = _df(dates, 10.0)
    samples = [
        {"code": "600000", "model": "naive", "horizon": 1, "t_index": 0,
         "execution_date": str(dates[1].date())},
        {"code": "600000", "model": "naive", "horizon": 3, "t_index": 0,
         "execution_date": str(dates[1].date())},
    ]
    out = ho.enrich_samples(samples, df, 100)
    h1 = next(s for s in out if s["horizon"] == 1)
    h3 = next(s for s in out if s["horizon"] == 3)
    # T+1：目标日=t+1=买入日，不可当日卖出 -> 不可交易、无计划退出日
    assert h1["tradable"] is False
    assert h1["planned_exit_date"] is None
    assert h1["earliest_exit_date"] == str(dates[2].date())
    # T+3：目标日=t+3，买入日=t+1，最早卖出=t+2<=t+3 -> 可交易，退出日=预测目标日
    assert h3["tradable"] is True
    assert h3["prediction_target_date"] == str(dates[3].date())
    assert h3["planned_exit_date"] == h3["prediction_target_date"]
    assert h3["holding_horizon"] == 2


# ============================================================
# P0-02: decide_sample 门控（T+1 不可进入成交模拟；>=T+2 可）
# ============================================================
def _make_sample(**overrides):
    s = {
        "sample_id": "s-current", "code": "600000", "symbol": "600000",
        "prediction_date": "2026-06-01", "label_date": "2026-06-02",
        "execution_date": "2026-06-02", "horizon": 1,
        "model": "statistical_mc", "model_name": "statistical_mc",
        "model_version": "v1", "feature_version": ho.MC_FEATURE_VERSION,
        "artifact_id": "artifact-a", "model_artifact_id": "artifact-a",
        "calibration_version": ho.CALIBRATION_VERSION,
        "mae_calculation_version": ho.CALCULATION_VERSION,
        "current_close": 10.0, "t_index": 260,
        "pred_targets": {"close": {"p10": 10.2, "p25": 10.3, "p50": 10.4,
                                   "p75": 10.5, "p90": 10.6}},
    }
    s.update(overrides)
    return s


def _make_prior(n=20, artifact="artifact-a", horizon=1):
    rows = []
    for i in range(n):
        rows.append(_make_sample(
            sample_id="prior-%d" % i, artifact_id=artifact, model_artifact_id=artifact,
            horizon=horizon,
            prediction_date="2026-01-%02d" % (i + 1),
            label_date="2026-01-%02d" % (i + 1),
            path_mae=0.01 + i * 0.004, path_mfe=0.03 + i * 0.001))
    return rows


def test_decide_sample_blocks_t_plus_1_same_day():
    current = _make_sample()  # horizon=1
    stats = ho.build_causal_risk_stats(_make_prior(20), current)
    d = ho.decide_sample(current, stats, "p75", 100_000,
                         risk_params={"volatility": 0.005})
    assert d["buy_feasible"] is True          # 买入本身可行
    assert d["approved_for_simulation"] is False
    assert "t_plus_1" in (d["buy_reason"] or "")


def test_decide_sample_allows_t_plus_2_and_above():
    current = _make_sample(horizon=2)
    stats = ho.build_causal_risk_stats(_make_prior(20, horizon=2), current)
    d = ho.decide_sample(current, stats, "p75", 100_000,
                         risk_params={"volatility": 0.005})
    assert d["buy_feasible"] is True
    assert d["approved_for_simulation"] is True
