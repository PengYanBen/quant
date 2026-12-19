#!/usr/bin/env python3
"""增量13.9 · 真实数据闭环一次运行（ESTIMATE 级，非正式可执行建议）。

把「真实数据 / 券商成本 / 实时报价」接进现有决策数学层，跑通一次：
  真实行情(kline) + 真实统计模型(Monte Carlo 经验分布) → 预测 P10..P90
  + 最新实时报价(spot) 作为当前参考价 + 用户确认成本(user_confirmed 公开标准费率)
  → 买入价 / 卖出计划 / 净收益 / 最大亏损（多周期 T+1/T+3/T+5，多资金 1万/3万/5万）。

诚实边界（务必阅读）：
  * 行情=东方财富真实前复权日线；模型=真实统计模型在这些真实数据上的经验分布；成本=公开标准费率的 server_managed_default（程序内置估算）。
  * 价格类型=最新行情(LATEST_MARKET_QUOTE)/历史收盘(HISTORICAL_CLOSE)，**不是**实时可执行盘口 → 不 LIVE_READY。
  * 成本是 user_confirmed 公开标准费率，**不是**券商账户核验(broker_verified) → 不标 executable。
  * 当前无真实 OOS/校准证据 → 决策为 ESTIMATE，**非正式 OK / 非可执行建议**。
  * 上述任一门禁不满足，都如实标注，不放宽、不伪造。

用法: .venv/bin/python scripts/real_closed_loop.py [股票代码，默认600000]
"""
import sys
import os
import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app import em_client
from app.prediction import trading_rules, trading_calendar
from app.prediction.decision import formulas as F
from app.prediction.decision import risk_analyzer, decision_builder
from app.prediction.models.statistical.baseline import predict_statistical

SYMBOL = (sys.argv[1] if len(sys.argv) > 1 else "600000").strip()
HORIZONS = [("T+1", 1), ("T+3", 3), ("T+5", 5)]
CAPITALS = [10000, 30000, 50000]


def _board_of(code):
    c = str(code)
    if c.startswith("688"):
        return "star"
    if c.startswith("300"):
        return "chinext"
    if c.startswith(("8", "4", "920")):
        return "bse"
    return "main"


def _q(arr):
    return {k: round(float(np.quantile(arr, p)), 3)
            for p, k in zip((0.10, 0.25, 0.50, 0.75, 0.90), ("p10", "p25", "p50", "p75", "p90"))}


def empirical_horizon(df, cur_close, h, rule):
    """由真实 kline 的 h 日前瞻 OHLC 比 bootstrap 出终点分位（真实经验分布）。"""
    d = df.reset_index(drop=True)
    c = d["close"].to_numpy(); hi = d["high"].to_numpy(); lo = d["low"].to_numpy()
    n = len(d)
    rh, rl, rc = [], [], []
    for t in range(n - h):
        base = c[t]
        rh.append(max(hi[t + 1:t + 1 + h]) / base - 1)
        rl.append(min(lo[t + 1:t + 1 + h]) / base - 1)
        rc.append(c[t + h] / base - 1)
    rh, rl, rc = np.array(rh), np.array(rl), np.array(rc)
    rng = np.random.default_rng(20261219)
    idx = rng.integers(0, len(rc), size=10000)
    sh, sl, sc = cur_close * (1 + rh[idx]), cur_close * (1 + rl[idx]), cur_close * (1 + rc[idx])
    if rule.applies_limit and h == 1:  # 仅单日按涨跌停裁剪；多日终点不应被单日价格带裁剪
        lo_b = cur_close * (1 - rule.limit_down_pct); hi_b = cur_close * (1 + rule.limit_up_pct)
        sh, sl, sc = np.clip(sh, lo_b, hi_b), np.clip(sl, lo_b, hi_b), np.clip(sc, lo_b, hi_b)
    targets = {"high": _q(sh), "low": _q(sl), "close": _q(sc)}
    mae = abs(float(np.mean(rl)))          # 历史 h 日路径最大不利（均值）
    mfe = max(0.0, float(np.mean(rh)))     # 历史 h 日路径最大有利（均值）
    return targets, mae, mfe


def main():
    print("=" * 84)
    print("增量13.9 · 真实数据闭环一次运行  symbol=%s" % SYMBOL)
    print("=" * 84)

    # 1) 真实行情
    df = em_client.kline(SYMBOL, period="daily", adjust="qfq", beg="20220101", end="20500101")
    if df is None or len(df) < 60:
        print("行情不足，无法运行"); return
    last_date = str(df["date"].iloc[-1])[:10]
    last_close = float(df["close"].iloc[-1])

    # 2) 最新实时报价（真实 spot）
    spot = em_client.spot_by_code().get(SYMBOL) or {}
    quote_time = dt.datetime.now().isoformat(timespec="seconds")
    current_price = float(spot.get("price") or last_close)
    prev_close = float(spot.get("pre_close") or last_close)
    name = spot.get("name") or str(df["name"].iloc[-1])
    is_st = "ST" in str(name).upper()
    board = _board_of(SYMBOL)
    rule = trading_rules.get_rule(SYMBOL, reference_price=current_price)

    print("\n[真实数据]")
    print("  最新日线: %s 收盘 %.3f（前复权，共 %d 根）" % (last_date, last_close, len(df)))
    print("  实时报价: %s 现价 %.3f 昨收 %.3f（抓取时间 %s）" % (name, current_price, prev_close, quote_time))
    print("  price_class = LATEST_MARKET_QUOTE（最新行情，非实时可执行盘口）；board=%s is_st=%s 涨跌停±%.0f%%"
          % (board, is_st, rule.limit_up_pct * 100))

    # 3) 券商成本（用户确认·公开标准费率；非券商账户核验）
    cfg = F.TradingCostConfig(cost_status="server_managed_default", commission_rate=0.00025, commission_min=5.0,
                              stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
                              buy_slippage_rate=0.0005, sell_slippage_rate=0.0005,
                              version="cn_a_share_server_managed_v1", effective_date="2026-01-01")
    print("\n[券商成本] server_managed_default 公开标准费率（程序内置估算，非user_confirmed/非broker_verified）：佣金0.025%%(最低5元) 印花税0.05%%(卖) 过户费0.001%% 滑点0.05%%")
    print("  说明：这是 server_managed_default（程序内置）配置，未做券商核验 → 不标 executable。")

    risk_params = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
                   "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}

    print("\n[决策数学层：build_buy + build_sell]（ESTIMATE 级，非正式 OK）")
    for label, h in HORIZONS:
        # 分布：T+1 用仓库真实统计模型；T+3/T+5 用真实 h 日经验分布
        if h == 1:
            mc = predict_statistical(df, SYMBOL, rule=rule)
            tgt = mc["targets"]; cur_close = mc["current_close"]
            _, mae, mfe = empirical_horizon(df, cur_close, 1, rule)
        else:
            tgt, mae, mfe = empirical_horizon(df, current_price, h, rule)
        cq = tgt["close"]
        try:
            tgt_date = trading_calendar.next_trading_day(last_date, h)
        except Exception:
            tgt_date = None
        hpred = {
            "horizon": label, "horizon_days": h, "target_date": tgt_date,
            "p10": cq["p10"], "p25": cq["p25"], "p50": cq["p50"], "p75": cq["p75"], "p90": cq["p90"],
            "model_name": "statistical_mc", "model_version": "real_empirical_v1",
            "feature_version": "n/a", "calibration_status": "nominal_uncalibrated",
            "pit_status": "not_strict", "base_time": quote_time,
            "expected_mae": round(mae, 6), "expected_mfe": round(mfe, 6),
            "mae_horizon": label, "mae_source": "historical_path_computed",
            "sample_count": int(len(df)), "sample_period": "%s~%s" % (str(df['date'].iloc[0])[:10], last_date),
        }
        risk = risk_analyzer.analyze(hpred, risk_params, require_provenance=False)
        buy = decision_builder.build_buy(current_price, hpred, risk, risk_params, cfg,
                                         cost_evidence=None, market_rule_evidence=None,
                                         capital=30000, prev_close=prev_close, board=board,
                                         is_st=is_st, base_time=quote_time)
        print("\n  ── %s（%d 交易日，目标日 %s）──" % (label, h, tgt_date))
        print("   预测终点分位(close): P10 %.3f | P25 %.3f | P50 %.3f | P75 %.3f | P90 %.3f"
              % (cq["p10"], cq["p25"], cq["p50"], cq["p75"], cq["p90"]))
        print("   历史路径风险: MAE %.3f%% | MFE %.3f%%（真实历史 h 日路径，mean；非 OOS）" % (mae * 100, mfe * 100))
        print("   买入求解: feasible=%s status=%s reason=%s" % (buy.get("feasible"), buy.get("decision_status"), buy.get("reason")))
        if buy.get("feasible"):
            plan = buy.get("buy_price_plan") or {}
            print("   最高可接受买入价=%.3f 买入区间上限=%.3f 建议股数=%s 净收益(P50)=%.4f RR=%.3f 止损参考=%.3f"
                  % (plan.get("max_acceptable_buy_price") or 0, plan.get("reasonable_buy_high") or 0,
                     buy.get("order_shares"), buy.get("net_return") or 0, buy.get("net_rr") or 0,
                     buy.get("stop_ref") or 0))
            shares = buy.get("order_shares")
            sell = decision_builder.build_sell(buy["buy_high"], hpred, shares, cfg, buy.get("stop_ref"), trade_date=last_date)
            print("   卖出计划: 首选%.3f 止盈1(P75)%.3f 止盈2(P90)%.3f 止损%.3f 保本%.3f 时间退出=%s"
                  % (sell.get("preferred_sell_price") or 0, sell.get("take_profit_1") or 0,
                     sell.get("take_profit_2") or 0, sell.get("stop_loss_price") or 0,
                     sell.get("breakeven_sell_price") or 0, sell.get("time_exit_date")))
            for cap in CAPITALS:
                n = F.round_lot(cap / buy["buy_high"], cfg.lot_size)
                if n <= 0:
                    continue
                pnl = F.order_net_pnl(n, buy["buy_high"], float(cq["p50"]), cfg)
                if pnl.get("valid"):
                    print("   资金 %5d → 买 %d 股：毛收益 %.2f，净收益 %.2f 元（%.3f%%），佣金/印花税/过户费/滑点已扣"
                          % (cap, n, pnl["gross_pnl"], pnl["net_pnl"], (pnl["net_return"] or 0) * 100))
        else:
            print("   拒绝原因: %s（不放宽门禁，不硬凑买入价）" % buy.get("reason"))

    print("\n" + "=" * 84)
    print("[证据状态 · 诚实结论]")
    print("  price_class=LATEST_MARKET_QUOTE(非实时可执行) | cost=server_managed_default(非broker_verified)")
    print("  OOS样本=0 | 校准证据=无 → 决策=ESTIMATE，非正式OK、非可执行建议、非LIVE_READY")
    print("  以上买入价/卖出价/净收益均为真实行情+真实统计模型上的估算级数值，可用于研究判断，不构成投资建议。")
    print("=" * 84)


if __name__ == "__main__":
    main()
