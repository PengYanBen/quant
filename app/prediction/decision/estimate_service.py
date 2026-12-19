"""决策中心（Section 7）数据服务：真实数据 → 决策面板 payload（ESTIMATE 级）。

复用：em_client(真实行情/报价) + predict_statistical/真实 h 日经验分布(真实模型)
      + decision_builder.build_buy/build_sell + formulas + risk_analyzer(数学层)。
后端完成全部计算；前端仅展示，不做计算、不改状态。证据等级如实标注。

诚实边界：price_class=LATEST_MARKET_QUOTE；cost=user_confirmed(非broker_verified)；
无真实 OOS/校准证据 → grade=ESTIMATE，非正式 OK、非 LIVE_READY、非可执行建议。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

from ... import em_client
from .. import trading_rules, trading_calendar
from . import formulas as F
from . import risk_analyzer, decision_builder
from ..models.statistical.baseline import predict_statistical

HORIZONS = [("T+1", 1), ("T+3", 3), ("T+5", 5)]
CAPITALS = [10000, 30000, 50000]
_QKEYS = ("p10", "p25", "p50", "p75", "p90")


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
            for p, k in zip((0.10, 0.25, 0.50, 0.75, 0.90), _QKEYS)}


def _empirical_horizon(df, cur_close, h, rule):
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
    if rule.applies_limit:
        lo_b = cur_close * (1 - rule.limit_down_pct); hi_b = cur_close * (1 + rule.limit_up_pct)
        sh, sl, sc = np.clip(sh, lo_b, hi_b), np.clip(sl, lo_b, hi_b), np.clip(sc, lo_b, hi_b)
    targets = {"high": _q(sh), "low": _q(sl), "close": _q(sc)}
    mae = abs(float(np.mean(rl)))
    mfe = max(0.0, float(np.mean(rh)))
    # probabilities (up/down/flat) from constrained close samples
    from .. import config as _pcfg
    flat_th = float(getattr(_pcfg, "PREDICTION_FLAT_THRESHOLD", 0.005))
    ret = sc / cur_close - 1
    up = float(np.mean(ret > flat_th)); down = float(np.mean(ret < -flat_th))
    return targets, mae, mfe, {"up": round(up, 4), "down": round(down, 4), "flat": round(max(0.0, 1 - up - down), 4)}


def _cost_cfg():
    return F.TradingCostConfig(cost_status="user_confirmed", commission_rate=0.00025, commission_min=5.0,
                               stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
                               buy_slippage_rate=0.0005, sell_slippage_rate=0.0005,
                               version="cn_a_share_user_confirmed_v1", effective_date="2026-01-01")


def _model_reliability(symbol):
    """模型 OOS 可靠性（P0-02 对比接口）。无合格真实样本 → 如实 BLOCKED，不虚构。"""
    try:
        from ..oos_evaluation import aggregation_service as agg
        comp = agg.aggregate_model_comparison(symbol=symbol)
        models = comp.get("models") or []
        if not models:
            return {"status": "BLOCKED", "models": [],
                    "note": "无合格真实 OOS 样本（ELIGIBLE=0），各模型无法给出可验证 MAE/MFE/Pinball/覆盖率；不填充虚构数据。"}
        return {"status": "OK", "models": models, "note": "按 model_name+model_version 独立聚合，样本不足者为 INSUFFICIENT。"}
    except Exception as e:  # noqa
        return {"status": "BLOCKED", "models": [], "note": "模型可靠性查询失败：%s" % type(e).__name__}


def build_center_payload(symbol="600000", capital=30000, history_days=120):
    symbol = str(symbol or "").strip()
    try:
        capital = float(capital)
    except Exception:
        capital = 30000.0
    df = em_client.kline(symbol, period="daily", adjust="qfq", beg="20220101", end="20500101")
    if df is None or len(df) < 60:
        return {"ok": False, "error": "行情样本不足(<60)，无法生成决策中心"}

    last_date = str(df["date"].iloc[-1])[:10]
    last_close = float(df["close"].iloc[-1])
    spot = em_client.spot_by_code().get(symbol) or {}
    quote_time = dt.datetime.now().isoformat(timespec="seconds")
    current_price = float(spot.get("price") or last_close)
    prev_close = float(spot.get("pre_close") or last_close)
    name = spot.get("name") or str(df["name"].iloc[-1])
    is_st = "ST" in str(name).upper()
    board = _board_of(symbol)
    rule = trading_rules.get_rule(symbol, reference_price=current_price)
    cfg = _cost_cfg()
    risk_params = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
                   "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}

    horizons = {}
    feasible_recs = []
    for label, h in HORIZONS:
        if h == 1:
            mc = predict_statistical(df, symbol, rule=rule)
            tgt = mc["targets"]; cur_close = mc["current_close"]
            _, mae, mfe, probs = _empirical_horizon(df, cur_close, 1, rule)
        else:
            tgt, mae, mfe, probs = _empirical_horizon(df, current_price, h, rule)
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
            "sample_count": int(len(df)),
            "sample_period": "%s~%s" % (str(df["date"].iloc[0])[:10], last_date),
        }
        risk = risk_analyzer.analyze(hpred, risk_params, require_provenance=False)
        buy = decision_builder.build_buy(current_price, hpred, risk, risk_params, cfg,
                                         cost_evidence=None, market_rule_evidence=None,
                                         capital=capital, prev_close=prev_close, board=board,
                                         is_st=is_st, base_time=quote_time)
        plan = buy.get("buy_price_plan") or {}
        sell = None
        capital_pnls = []
        if buy.get("feasible"):
            shares = buy.get("order_shares")
            sell = decision_builder.build_sell(buy["buy_high"], hpred, shares, cfg, buy.get("stop_ref"), trade_date=last_date)
            for cap in CAPITALS:
                n = F.round_lot(cap / buy["buy_high"], cfg.lot_size)
                if n <= 0:
                    continue
                pnl = F.order_net_pnl(n, buy["buy_high"], float(cq["p50"]), cfg)
                if pnl.get("valid"):
                    capital_pnls.append({"capital": cap, "shares": n,
                                         "gross": pnl["gross_pnl"], "net": pnl["net_pnl"],
                                         "net_return": pnl["net_return"]})
            feasible_recs.append((label, buy.get("net_return") or -9))
        scenarios = buy.get("scenarios") or {}
        horizons[label] = {
            "status": buy.get("decision_status"), "target_date": tgt_date, "horizon_days": h,
            "quantiles": tgt, "probabilities": probs,
            "risk": {"mae": round(mae, 6), "mfe": round(mfe, 6),
                     "volatility": risk.get("volatility"), "risk_reward_ratio": risk.get("risk_reward_ratio"),
                     "mae_source": "historical_path_computed", "provenance_ok": risk.get("provenance_ok")},
            "buy": {
                "feasible": bool(buy.get("feasible")), "decision_status": buy.get("decision_status"),
                "buy_high": buy.get("buy_high"), "order_shares": buy.get("order_shares"),
                "max_acceptable_buy_price": plan.get("max_acceptable_buy_price"),
                "reasonable_buy_high": plan.get("reasonable_buy_high"),
                "legal_price_limit_low": plan.get("legal_price_limit_low"),
                "legal_price_limit_high": plan.get("legal_price_limit_high"),
                "preferred_entry_price": plan.get("preferred_entry_price"),
                "net_return": buy.get("net_return"), "net_rr": buy.get("net_rr"),
                "stop_ref": buy.get("stop_ref"), "loss_amt": buy.get("loss_amt"),
                "reason": buy.get("reason"), "basis": plan.get("basis"),
                "scenarios": scenarios, "cost_breakdown": buy.get("cost_breakdown"),
            },
            "sell": None if sell is None else {
                "preferred_sell_price": sell.get("preferred_sell_price"),
                "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
                "stop_loss_price": sell.get("stop_loss_price"),
                "breakeven_sell_price": sell.get("breakeven_sell_price"),
                "time_exit_date": sell.get("time_exit_date"), "time_exit_price": sell.get("time_exit_price"),
                "scenario_pnl": sell.get("scenario_pnl"), "net_profit_breakdown": sell.get("net_profit_breakdown"),
                "risk_notes": sell.get("risk_notes"),
            },
            "capital_pnls": capital_pnls,
        }

    # 推荐周期：可行且净收益最高
    rec_h = None
    if feasible_recs:
        feasible_recs.sort(key=lambda x: x[1], reverse=True)
        rec_h = feasible_recs[0][0]
    rec = horizons.get(rec_h) or {}
    rbuy = rec.get("buy") or {}
    rsell = rec.get("sell") or {}

    # 价格图历史（最近 N 根）
    hist = df.tail(int(history_days))
    history = [{"date": str(r["date"])[:10], "open": float(r["open"]), "close": float(r["close"]),
                "high": float(r["high"]), "low": float(r["low"])} for _, r in hist.iterrows()]

    overview = {
        "recommended_horizon": rec_h,
        "decision_status": rec.get("status") if rec else "BLOCKED",
        "buy_range_low": rbuy.get("legal_price_limit_low"),
        "buy_range_high": rbuy.get("max_acceptable_buy_price"),
        "max_acceptable_buy_price": rbuy.get("max_acceptable_buy_price"),
        "preferred_entry_price": rbuy.get("preferred_entry_price"),
        "expected_sell_price": rsell.get("preferred_sell_price"),
        "take_profit": rsell.get("take_profit_1"), "take_profit_2": rsell.get("take_profit_2"),
        "stop_loss": rsell.get("stop_loss_price") or rbuy.get("stop_ref"),
        "expected_net_return": rbuy.get("net_return"),
        "potential_loss_rate": (None if not rbuy.get("loss_amt") or not capital else round(-abs(rbuy["loss_amt"]) / capital, 4)),
        "capital": capital,
        "note": "合理买入区间下限/首选入场价需经验证的入场价值模型，当前为 null；此处给出的是求解器“最高可接受买入价”（回调到该价以内才买）。",
    }

    evidence = {
        "price_class": "LATEST_MARKET_QUOTE",
        "cost_status": cfg.cost_status, "cost_note": "user_confirmed 公开标准费率（非券商账户核验 broker_verified）",
        "oos_status": _model_reliability(symbol).get("status"),
        "calibration_status": "nominal_uncalibrated",
        "grade": "ESTIMATE",
        "not_live_ready_reason": "最新行情(非实时可执行盘口) + 成本未券商核验 + 无 OOS/校准证据",
        "block_reasons": ["oos_sample=0", "calibration_evidence=none", "cost=user_confirmed", "price=LATEST_MARKET_QUOTE"],
    }

    calc_trace = {
        "input": {"current_price": current_price, "prev_close": prev_close, "quote_time": quote_time,
                  "history_last_date": last_date, "history_bars": int(len(df))},
        "model": {"name": "statistical_mc", "version": "real_empirical_v1",
                  "method": "T+1 经验 OHLC 联合分布 bootstrap；T+3/T+5 真实 h 日经验分布 bootstrap",
                  "mae_mfe_source": "historical_path_computed（真实历史路径均值，非 OOS）"},
        "cost": cfg.to_dict(),
        "formula": {"buy": "反向逐 tick 求解满足 净收益≥r_min / 最大亏损≤dd_max / 净RR≥rr_min / 止损可执行(含真实MAE) / 整手资金 / 涨跌停 的最高买入价",
                    "sell": "build_exit_plan：止盈=P75/P90终点情景，首选卖出=P50，止损=求解器 stop_ref，保本价覆盖双边成本，时间退出用交易日历",
                    "net": "net_pnl = order_sell_proceeds(net) - order_buy_cost(total)"},
        "per_horizon_quantiles": {k: v.get("quantiles", {}).get("close") for k, v in horizons.items()},
        "block_reason_detail": "ESTIMATE 级：无真实 OOS 样本与校准证据，成本为 user_confirmed、价格为最新行情；非正式 OK / 非 LIVE_READY。",
    }

    return {
        "ok": True,
        "symbol": symbol, "name": name, "board": board, "is_st": is_st,
        "quote": {"current_price": current_price, "prev_close": prev_close,
                  "quote_time": quote_time, "price_class": "LATEST_MARKET_QUOTE",
                  "source": "eastmoney spot + qfq daily"},
        "cost": {"status": cfg.cost_status, "rates": cfg.to_dict(),
                 "note": "user_confirmed 公开标准费率：佣金0.025%(最低5元)/印花税0.05%(卖)/过户费0.001%/滑点0.05%"},
        "evidence": evidence,
        "overview": overview,
        "horizons": horizons,
        "chart": {"history": history, "current_price": current_price,
                  "horizons": {k: {"target_date": v["target_date"],
                                   "close": v["quantiles"]["close"]} for k, v in horizons.items()}},
        "model_reliability": _model_reliability(symbol),
        "calc_trace": calc_trace,
    }
