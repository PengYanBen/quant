"""决策中心（Section 7）数据服务 — Increment 13.9c 加固。

修复：
- P0-04：程序默认费率标注 server_managed_default（**非** user_confirmed）；记录来源/版本/确认时间。
- P1 报价时间：读取行情源真实 quote_time（东方财富 f86），缺失→None（非实时），不用 datetime.now() 冒充。
- P1 多周期路径：T+3/T+5 用**逐日路径模拟**（每日按当日涨跌停约束，终点不被单日价格带裁剪），区分路径最高/最低/终点。
- P1 命名：recommended_horizon → estimated_horizon_ranking（未验证排序不得称“最佳周期”）。
- P1 多模型：读取真实预测事件，按 model 独立产决策；无事件的模型显示 NO_PREDICTION，不冒充、不混算。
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
REQUIRED_MODELS = ["lightgbm", "xgboost", "arima", "garch", "hmm", "ensemble"]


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


def _real_quote_time(symbol, secid):
    """读取行情源真实报价时间（东方财富 f86，unix 秒）。缺失返回 None（不伪造）。"""
    try:
        j = em_client._get_json("https://push2.eastmoney.com/api/qt/stock/get",
                                {"secid": secid, "fields": "f43,f86,f57,f58"})
        d = (j or {}).get("data") or {}
        ts = d.get("f86")
        if ts:
            return dt.datetime.fromtimestamp(int(ts)).isoformat(timespec="seconds")
    except Exception:
        pass
    return None


def _simulate_path_dist(df, cur_close, h, rule, n_sims=8000):
    """逐日路径模拟：每日按**当日**涨跌停约束；记录持有期最高/最低/终点。
    终点价格不被单日价格带裁剪（多日可累积超单日幅度）。"""
    d = df.reset_index(drop=True)
    c = d["close"].to_numpy()
    rets = c[1:] / c[:-1] - 1.0
    rets = rets[np.isfinite(rets)]
    if rets.size < 30:
        rets = np.array([0.0])
    ldn = rule.limit_down_pct if rule.applies_limit else 0.10
    lup = rule.limit_up_pct if rule.applies_limit else 0.10
    rng = np.random.default_rng(20261219)
    highs = np.empty(n_sims); lows = np.empty(n_sims); terms = np.empty(n_sims)
    for i in range(n_sims):
        px = cur_close; hi = cur_close; lo = cur_close
        for _ in range(h):
            r = rets[rng.integers(0, rets.size)]
            nxt = px * (1.0 + r)
            if rule.applies_limit:
                nxt = min(max(nxt, px * (1.0 - ldn)), px * (1.0 + lup))  # 当日相对前收的涨跌停
            px = nxt
            if px > hi: hi = px
            if px < lo: lo = px
        highs[i] = hi; lows[i] = lo; terms[i] = px
    targets = {"high": _q(highs), "low": _q(lows), "close": _q(terms)}
    mae = abs(float(np.mean(lows / cur_close - 1.0)))
    mfe = max(0.0, float(np.mean(highs / cur_close - 1.0)))
    from .. import config as _pcfg
    flat_th = float(getattr(_pcfg, "PREDICTION_FLAT_THRESHOLD", 0.005))
    ret = terms / cur_close - 1.0
    up = float(np.mean(ret > flat_th)); down = float(np.mean(ret < -flat_th))
    return targets, mae, mfe, {"up": round(up, 4), "down": round(down, 4),
                               "flat": round(max(0.0, 1 - up - down), 4)}, \
        {"path_high_p50": targets["high"]["p50"], "path_low_p50": targets["low"]["p50"],
         "terminal_p50": targets["close"]["p50"], "method": "daily_path_simulation"}


def _cost_cfg():
    """P0-04：程序默认费率 **server_managed_default**（估算），非 user_confirmed、非 broker_verified。"""
    return F.TradingCostConfig(cost_status="server_managed_default", commission_rate=0.00025,
                               commission_min=5.0, stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
                               buy_slippage_rate=0.0005, sell_slippage_rate=0.0005,
                               version="cn_a_share_server_managed_v1", effective_date="2026-01-01")


def _cost_meta(cfg):
    return {"status": cfg.cost_status, "version": cfg.version, "effective_date": cfg.effective_date,
            "source": "公开标准费率（程序内置，估算）", "confirmed_at": None,
            "note": "server_managed_default：未经用户保存/券商核验，净收益计算使用此可追溯配置；不标 executable。"}


def _model_reliability(symbol):
    try:
        from ..oos_evaluation import aggregation_service as agg
        comp = agg.aggregate_model_comparison(symbol=symbol)
        models = comp.get("models") or []
        if not models:
            return {"status": "BLOCKED", "models": [],
                    "note": "无合格真实 OOS 样本（ELIGIBLE=0），各模型无法给出可验证 MAE/MFE/Pinball/覆盖率；不填充虚构数据。"}
        return {"status": "OK", "models": models, "note": "按 model_name+model_version 独立聚合。"}
    except Exception as e:  # noqa
        return {"status": "BLOCKED", "models": [], "note": "模型可靠性查询失败：%s" % type(e).__name__}


def _model_oos(symbol, horizon, model_name, model_version):
    try:
        from ..oos_evaluation import aggregation_service as agg
        res = agg.aggregate(symbol=symbol, horizon=horizon, model_name=model_name,
                            model_version=model_version, include_fixtures=False)
        if res.get("status") == "OK":
            m = res.get("metrics") or {}
            return {"status": "OK", "sample_count": res.get("sample_count"),
                    "mae": m.get("path_mae"), "mfe": m.get("path_mfe")}
        return {"status": res.get("status"), "sample_count": res.get("sample_count")}
    except Exception:
        return {"status": "BLOCKED", "sample_count": 0}


def _horizon_decision(label, h, targets, cur_price, prev_close, board, is_st, cfg, risk_params,
                      capital, trade_date, mae, mfe, model_name, model_version, probs, base_time,
                      mae_source="historical_path_computed", calibration_status="nominal_uncalibrated",
                      pit_status="not_strict", path_meta=None):
    cq = targets["close"]
    try:
        tgt_date = trading_calendar.next_trading_day(trade_date, h)
    except Exception:
        tgt_date = None
    hpred = {
        "horizon": label, "horizon_days": h, "target_date": tgt_date,
        "p10": cq["p10"], "p25": cq["p25"], "p50": cq["p50"], "p75": cq["p75"], "p90": cq["p90"],
        "model_name": model_name, "model_version": model_version, "feature_version": "n/a",
        "calibration_status": calibration_status, "pit_status": pit_status, "base_time": base_time,
        "expected_mae": (None if mae is None else round(mae, 6)),
        "expected_mfe": (None if mfe is None else round(mfe, 6)),
        "mae_horizon": label, "mae_source": mae_source,
        "sample_count": None, "sample_period": None,
    }
    risk = risk_analyzer.analyze(hpred, risk_params, require_provenance=False)
    buy = decision_builder.build_buy(cur_price, hpred, risk, risk_params, cfg,
                                     cost_evidence=None, market_rule_evidence=None,
                                     capital=capital, prev_close=prev_close, board=board,
                                     is_st=is_st, base_time=base_time)
    plan = buy.get("buy_price_plan") or {}
    sell = None
    capital_pnls = []
    if buy.get("feasible"):
        shares = buy.get("order_shares")
        sell = decision_builder.build_sell(buy["buy_high"], hpred, shares, cfg, buy.get("stop_ref"), trade_date=trade_date)
        for cap in CAPITALS:
            n = F.round_lot(cap / buy["buy_high"], cfg.lot_size)
            if n <= 0:
                continue
            pnl = F.order_net_pnl(n, buy["buy_high"], float(cq["p50"]), cfg)
            if pnl.get("valid"):
                capital_pnls.append({"capital": cap, "shares": n, "gross": pnl["gross_pnl"],
                                     "net": pnl["net_pnl"], "net_return": pnl["net_return"]})
    return {
        "status": buy.get("decision_status"), "target_date": tgt_date, "horizon_days": h,
        "quantiles": targets, "probabilities": probs, "path_meta": path_meta,
        "risk": {"mae": (None if mae is None else round(mae, 6)), "mfe": (None if mfe is None else round(mfe, 6)),
                 "volatility": risk.get("volatility"), "risk_reward_ratio": risk.get("risk_reward_ratio"),
                 "mae_source": mae_source, "provenance_ok": risk.get("provenance_ok")},
        "buy": {"feasible": bool(buy.get("feasible")), "decision_status": buy.get("decision_status"),
                "buy_high": buy.get("buy_high"), "order_shares": buy.get("order_shares"),
                "max_acceptable_buy_price": plan.get("max_acceptable_buy_price"),
                "reasonable_buy_high": plan.get("reasonable_buy_high"),
                "legal_price_limit_low": plan.get("legal_price_limit_low"),
                "legal_price_limit_high": plan.get("legal_price_limit_high"),
                "preferred_entry_price": plan.get("preferred_entry_price"),
                "net_return": buy.get("net_return"), "net_rr": buy.get("net_rr"),
                "stop_ref": buy.get("stop_ref"), "loss_amt": buy.get("loss_amt"),
                "reason": buy.get("reason"), "basis": plan.get("basis"),
                "scenarios": buy.get("scenarios") or {}, "cost_breakdown": buy.get("cost_breakdown")},
        "sell": None if sell is None else {
            "preferred_sell_price": sell.get("preferred_sell_price"),
            "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
            "stop_loss_price": sell.get("stop_loss_price"), "breakeven_sell_price": sell.get("breakeven_sell_price"),
            "time_exit_date": sell.get("time_exit_date"), "time_exit_price": sell.get("time_exit_price"),
            "scenario_pnl": sell.get("scenario_pnl"), "net_profit_breakdown": sell.get("net_profit_breakdown"),
            "risk_notes": sell.get("risk_notes")},
        "capital_pnls": capital_pnls,
    }


def _statistical_block(df, symbol, cur_price, prev_close, board, is_st, cfg, risk_params, capital,
                       trade_date, base_time):
    """统计模型（真实分布，ESTIMATE）。T+1 用仓库统计模型；T+3/T+5 用逐日路径模拟。"""
    horizons = {}
    for label, h in HORIZONS:
        if h == 1:
            mc = predict_statistical(df, symbol, rule=trading_rules.get_rule(symbol, reference_price=cur_price))
            tgt = mc["targets"]; probs = mc.get("probabilities") or {}; path_meta = None
            # T+1 path MAE/MFE 用 1 日经验（与分布一致）
            _, mae, mfe, _, _ = _simulate_path_dist(df, cur_price, 1, trading_rules.get_rule(symbol, reference_price=cur_price))
        else:
            tgt, mae, mfe, probs, path_meta = _simulate_path_dist(
                df, cur_price, h, trading_rules.get_rule(symbol, reference_price=cur_price))
        horizons[label] = _horizon_decision(label, h, tgt, cur_price, prev_close, board, is_st, cfg,
                                            risk_params, capital, trade_date, mae, mfe,
                                            "statistical_mc", "real_path_simulation", probs, base_time,
                                            path_meta=path_meta)
    return {"model_name": "statistical_mc", "model_version": "real_path_simulation_v2",
            "artifact_id": None, "source": "computed_estimate_on_real_kline", "status": "ESTIMATE",
            "horizons": horizons,
            "oos": {"status": "BLOCKED", "sample_count": 0},
            "calibration": {"status": "nominal_uncalibrated"}}


def _event_model_block(model_name, model_version, events_by_h, symbol, cur_price, prev_close, board,
                       is_st, cfg, risk_params, capital, trade_date, base_time):
    """从真实预测事件构建该模型的决策（每周期独立；无该周期事件→该周期 NO_PREDICTION）。"""
    from .. import prediction_events as pe
    aid = None
    try:
        from ..models import artifact_registry as ar
        aid = (ar.find_artifact_by_model(model_name, model_version, purpose="production") or {}).get("artifact_id")
    except Exception:
        aid = None
    horizons = {}
    for label, h in HORIZONS:
        ev = (events_by_h.get(label) or [None])[0]
        if not ev:
            horizons[label] = {"status": "NO_PREDICTION", "target_date": None, "horizon_days": h,
                               "quantiles": None, "buy": None, "sell": None, "capital_pnls": [],
                               "risk": None, "reason": "无该周期真实预测事件"}
            continue
        dist = pe.get_event_distribution(ev) or {}
        if not (dist.get("close") and dist["close"].get("p10") is not None):
            horizons[label] = {"status": "NO_PREDICTION", "target_date": None, "horizon_days": h,
                               "quantiles": None, "buy": None, "sell": None, "capital_pnls": [],
                               "risk": None, "reason": "事件无预测分布"}
            continue
        targets = {"high": dist.get("high") or dist["close"], "low": dist.get("low") or dist["close"],
                   "close": dist["close"]}
        oos = _model_oos(symbol, label, model_name, model_version)
        mae = oos.get("mae"); mfe = oos.get("mfe")
        if mae is None:  # 无合格 OOS → 无法量化风险 → 该模型该周期证据不足
            horizons[label] = {"status": "INSUFFICIENT", "target_date": None, "horizon_days": h,
                               "quantiles": targets, "buy": None, "sell": None, "capital_pnls": [],
                               "risk": {"mae": None, "mfe": None, "mae_source": "oos_missing"},
                               "reason": "该模型缺合格 OOS MAE/MFE，风险不可量化 → INSUFFICIENT"}
            continue
        horizons[label] = _horizon_decision(label, h, targets, cur_price, prev_close, board, is_st, cfg,
                                            risk_params, capital, trade_date, mae, mfe,
                                            model_name, model_version, {}, base_time,
                                            mae_source="oos", path_meta=None)
    oos0 = _model_oos(symbol, "T+1", model_name, model_version)
    return {"model_name": model_name, "model_version": model_version, "artifact_id": aid,
            "source": "prediction_event", "status": "OK" if any(
                (horizons.get(l, {}) or {}).get("buy") for l, _ in HORIZONS) else "INSUFFICIENT",
            "horizons": horizons, "oos": oos0, "calibration": {"status": "nominal_uncalibrated"}}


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
    secid = em_client.secid(symbol)
    spot = em_client.spot_by_code().get(symbol) or {}
    quote_time = _real_quote_time(symbol, secid)   # P1：真实行情时间；缺失 None
    current_price = float(spot.get("price") or last_close)
    prev_close = float(spot.get("pre_close") or last_close)
    name = spot.get("name") or str(df["name"].iloc[-1])
    is_st = "ST" in str(name).upper()
    board = _board_of(symbol)
    cfg = _cost_cfg()
    risk_params = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
                   "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}

    # ---- 多模型：统计估算 + 各真实事件的模型 + 缺失模型的 NO_PREDICTION ----
    models = []
    stat_block = _statistical_block(df, symbol, current_price, prev_close, board, is_st, cfg,
                                     risk_params, capital, last_date, quote_time)
    models.append(stat_block)

    try:
        from .. import prediction_events as pe
        all_events = pe.list_prediction_events(symbol=symbol) or []
    except Exception:
        all_events = []
    # 按 (model_name, model_version) 分组；每模型每周期取一条事件
    grouped = {}
    for ev in all_events:
        key = (str(ev.get("model_name")), str(ev.get("model_version")))
        grouped.setdefault(key, {}).setdefault(str(ev.get("horizon")), []).append(ev)
    for (mn, mv), byh in grouped.items():
        models.append(_event_model_block(mn, mv, byh, symbol, current_price, prev_close, board,
                                         is_st, cfg, risk_params, capital, last_date, quote_time))
    present = set(str(k[0]) for k in grouped.keys())
    for rm in REQUIRED_MODELS:
        if rm not in present:
            models.append({"model_name": rm, "model_version": None, "artifact_id": None,
                           "source": "prediction_event", "status": "NO_PREDICTION",
                           "horizons": {l: {"status": "NO_PREDICTION", "horizon_days": h, "quantiles": None,
                                            "buy": None, "sell": None, "capital_pnls": [], "risk": None,
                                            "reason": "无该模型真实预测事件"} for l, h in HORIZONS},
                           "oos": {"status": "NO_PREDICTION", "sample_count": 0},
                           "calibration": {"status": "nominal_uncalibrated"}})

    # 顶层 horizons 用统计估算（供总览/图表用，标注 ESTIMATE）
    horizons = stat_block["horizons"]

    # 估算周期排序（不称“最佳/推荐”）
    ranking = []
    for label, h in HORIZONS:
        b = (horizons.get(label) or {}).get("buy") or {}
        if b.get("feasible") and b.get("net_return") is not None:
            ranking.append({"horizon": label, "net_return": b.get("net_return")})
    ranking.sort(key=lambda x: x["net_return"], reverse=True)
    est_best = ranking[0]["horizon"] if ranking else None
    rec = horizons.get(est_best) or {}
    rbuy = rec.get("buy") or {}
    rsell = rec.get("sell") or {}

    hist = df.tail(int(history_days))
    history = [{"date": str(r["date"])[:10], "open": float(r["open"]), "close": float(r["close"]),
                "high": float(r["high"]), "low": float(r["low"])} for _, r in hist.iterrows()]

    overview = {
        "estimated_horizon_ranking": ranking,
        "estimated_best_horizon": est_best,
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
        "note": "周期排序为未经验证的估算排序（estimated_horizon_ranking），不称“最佳投资周期”；合理买入下限/首选入场价需经验证入场模型，当前 null。",
    }

    evidence = {
        "price_class": "LATEST_MARKET_QUOTE" if quote_time else "UNKNOWN",
        "quote_time_available": bool(quote_time),
        "cost_status": cfg.cost_status,
        "cost_note": "server_managed_default 公开标准费率（程序内置估算，非 user_confirmed、非 broker_verified）",
        "oos_status": _model_reliability(symbol).get("status"),
        "calibration_status": "nominal_uncalibrated",
        "grade": "ESTIMATE",
        "not_live_ready_reason": ("行情报价时间缺失(UNKNOWN)" if not quote_time else "最新行情非实时可执行盘口") +
                                 " + 成本未券商核验 + 无 OOS/校准证据",
        "block_reasons": ([] if quote_time else ["quote_time=UNKNOWN"]) +
                         ["oos_sample=0", "calibration_evidence=none", "cost=server_managed_default",
                          "price=LATEST_MARKET_QUOTE"],
    }

    calc_trace = {
        "input": {"current_price": current_price, "prev_close": prev_close, "quote_time": quote_time,
                  "quote_time_source": "eastmoney_f86" if quote_time else "UNKNOWN",
                  "history_last_date": last_date, "history_bars": int(len(df))},
        "cost": {**cfg.to_dict(), "source": "server_managed_default(program_builtin)", "confirmed_at": None},
        "models": [{"model_name": m["model_name"], "model_version": m["model_version"],
                    "source": m["source"], "status": m["status"]} for m in models],
        "formula": {"buy": "反向逐 tick 求解 净收益≥r_min / 最大亏损≤dd_max / 净RR≥rr_min / 止损可执行 / 整手资金 / 涨跌停 的最高买入价",
                    "sell": "build_exit_plan：止盈=P75/P90终点情景，首选卖出=P50，止损=stop_ref，保本价覆盖双边成本，时间退出用交易日历",
                    "net": "net_pnl = order_sell_proceeds - order_buy_cost",
                    "multi_day": "T+3/T+5 逐日路径模拟（每日按当日前收涨跌停约束），终点不被单日价格带裁剪"},
        "block_reason_detail": "ESTIMATE 级：无真实 OOS + 校准、成本 server_managed_default、价格最新行情；非正式 OK / 非 LIVE_READY。",
    }

    return {
        "ok": True, "symbol": symbol, "name": name, "board": board, "is_st": is_st,
        "quote": {"current_price": current_price, "prev_close": prev_close,
                  "quote_time": quote_time, "quote_time_source": "eastmoney_f86" if quote_time else "UNKNOWN",
                  "price_class": "LATEST_MARKET_QUOTE" if quote_time else "UNKNOWN",
                  "source": "eastmoney spot + qfq daily"},
        "cost": {**_cost_meta(cfg), "rates": cfg.to_dict()},
        "evidence": evidence,
        "overview": overview,
        "models": models,
        "horizons": horizons,
        "chart": {"history": history, "current_price": current_price,
                  "horizons": {k: {"target_date": v["target_date"], "close": (v.get("quantiles") or {}).get("close")}
                               for k, v in horizons.items()}},
        "model_reliability": _model_reliability(symbol),
        "calc_trace": calc_trace,
    }
