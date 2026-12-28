"""决策中心数据服务 — Increment 13.9d（多模型交易决策闭环修复）。

在 13.9c 基础上修复：
- P1-01：总览/买卖价/收益/周期排序改为**采纳真实模型**（若有可行真实模型），否则明确 statistical_baseline_only；
         无合格模型→NO_VALID_MODEL_DECISION；绝不把统计基线伪装成多模型结论。
- P1-02：事件选择校验有效性（status/分布/PIT/日期/制品一致），过期/失败/不一致事件不入决策。
- P1-03：模型状态按 buy.feasible 判定（OK/ESTIMATE/INSUFFICIENT/NO_PREDICTION/BLOCKED），不可行不显示 OK。
- P1-04：按完整身份读取校准证据，validated+未过期→qhat 扩区间并重新校验单调/边界/LOW≤CLOSE≤HIGH；否则 nominal。
- P1-05：逐日路径模拟区分 close_path_high/low 与 intraday_path_high/low；无 OHLC 时不冒充真实盘中 MAE/MFE；按证券状态取涨跌停。
"""
from __future__ import annotations

import copy
import datetime as dt
import json

import numpy as np

from ... import em_client
from .. import trading_rules, trading_calendar
from . import formulas as F
from . import risk_analyzer, decision_builder, field_diagnostics as FD
from ..models.statistical.baseline import predict_statistical

HORIZONS = [("T+1", 1), ("T+3", 3), ("T+5", 5)]
SUPPORTED_CENTER_HORIZON_DAYS = {1, 2, 3, 5}
CAPITALS = [10000, 30000, 50000]
_QKEYS = ("p10", "p25", "p50", "p75", "p90")
REQUIRED_MODELS = ["lightgbm", "xgboost", "arima", "garch", "hmm", "ensemble"]
_VALID_PRED_STATUS = {"ok", "done", "valid", "success", "completed", "ready", "produced"}
_HISTORICAL_USAGE = "HISTORICAL_REPLAY"


def _is_historical_replay(ev):
    """§四：历史非严格 PIT 事件(HISTORICAL_REPLAY)不得进入正式生产决策。"""
    up = str((ev or {}).get("usage_purpose") or "").upper()
    if up == _HISTORICAL_USAGE:
        return True
    if not up and str((ev or {}).get("pit_status") or "") == "historical_non_pit":
        return True
    return False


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


def _build_rule(symbol, trade_date, ref_price, board, is_st, st_known=True):
    """按证券状态构建交易规则（ST 走 5% 等）；规则不确定时返回 uncertainty 标记。"""
    status = {"board": board, "is_st": bool(is_st), "is_st_known": bool(st_known)}
    try:
        rule = trading_rules.get_rule(symbol, trade_date=trade_date, reference_price=ref_price, status=status)
    except Exception:
        rule = trading_rules.get_rule(symbol, reference_price=ref_price)
    uncertain = bool(getattr(rule, "status_uncertain", False))
    return rule, uncertain


def _real_quote_time(symbol, secid):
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


# ============================================================
# P1-05：逐日路径模拟（区分 intraday / close path；按状态涨跌停）
# ============================================================
def _simulate_path_dist(df, cur_close, h, rule, n_sims=8000, status_uncertain=False):
    d = df.reset_index(drop=True)
    c = d["close"].to_numpy().astype(float)
    intraday_available = ("high" in d.columns and "low" in d.columns)
    cprev = c[:-1]
    if intraday_available:
        hi = d["high"].to_numpy().astype(float); lo = d["low"].to_numpy().astype(float)
        r_high = hi[1:] / cprev - 1.0
        r_low = lo[1:] / cprev - 1.0
        r_close = c[1:] / cprev - 1.0
    else:
        r_close = c[1:] / c[:-1] - 1.0
        r_high = np.maximum(r_close, 0.0); r_low = np.minimum(r_close, 0.0)
    m = np.isfinite(r_high) & np.isfinite(r_low) & np.isfinite(r_close)
    r_high, r_low, r_close = r_high[m], r_low[m], r_close[m]
    if r_close.size < 30:
        r_high = r_low = r_close = np.array([0.0])
    ldn = rule.limit_down_pct if rule.applies_limit else 0.10
    lup = rule.limit_up_pct if rule.applies_limit else 0.10
    rng = np.random.default_rng(20261219)
    ih = np.empty(n_sims); il = np.empty(n_sims); ch = np.empty(n_sims); cl = np.empty(n_sims); term = np.empty(n_sims)
    for i in range(n_sims):
        px = cur_close
        _ih = _il = _ch = _cl = px
        for _ in range(h):
            j = rng.integers(0, r_close.size)
            dhi = px * (1 + r_high[j]); dlo = px * (1 + r_low[j]); dcl = px * (1 + r_close[j])
            if rule.applies_limit:
                up = px * (1 + lup); dn = px * (1 - ldn)
                dhi = min(max(dhi, dn), up); dcl = min(max(dcl, dn), up); dlo = min(max(dlo, dn), up)
            if dhi > _ih: _ih = dhi
            if dlo < _il: _il = dlo
            if dcl > _ch: _ch = dcl
            if dcl < _cl: _cl = dcl
            px = dcl
        ih[i] = _ih; il[i] = _il; ch[i] = _ch; cl[i] = _cl; term[i] = px
    if intraday_available:
        targets = {"high": _q(ih), "low": _q(il), "close": _q(term)}
        mae = abs(float(np.mean(il / cur_close - 1.0)))
        mfe = max(0.0, float(np.mean(ih / cur_close - 1.0)))
        label = "bootstrap_intraday_path"
    else:
        targets = {"high": _q(ch), "low": _q(cl), "close": _q(term)}
        mae = abs(float(np.mean(cl / cur_close - 1.0)))
        mfe = max(0.0, float(np.mean(ch / cur_close - 1.0)))
        label = "close_path_only"
    from .. import config as _pcfg
    flat_th = float(getattr(_pcfg, "PREDICTION_FLAT_THRESHOLD", 0.005))
    ret = term / cur_close - 1.0
    up = float(np.mean(ret > flat_th)); down = float(np.mean(ret < -flat_th))
    path_meta = {
        "method": "daily_path_simulation",
        "intraday_available": bool(intraday_available),
        "source": "historical_ohlc_bootstrap" if intraday_available else "close_only_bootstrap",
        "mae_mfe_label": label,
        "intraday_path_high_p50": round(float(np.median(ih)), 3),
        "intraday_path_low_p50": round(float(np.median(il)), 3),
        "close_path_high_p50": round(float(np.median(ch)), 3),
        "close_path_low_p50": round(float(np.median(cl)), 3),
        "terminal_p50": targets["close"]["p50"],
        "rule_uncertain": bool(status_uncertain),
    }
    return targets, mae, mfe, {"up": round(up, 4), "down": round(down, 4),
                               "flat": round(max(0.0, 1 - up - down), 4)}, path_meta


def _cost_cfg():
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


def _model_oos(symbol, horizon, model_name, model_version, feature_version=None,
                calibration_version=None, artifact_id=None):
    try:
        from ..oos_evaluation import aggregation_service as agg
        res = agg.aggregate(symbol=symbol, horizon=horizon, model_name=model_name,
                            model_version=model_version, feature_version=feature_version,
                            calibration_version=calibration_version, model_artifact_id=artifact_id,
                            include_fixtures=False)
        if res.get("status") == "OK":
            m = res.get("metrics") or {}
            risk = m.get("path_mae_risk") or {}
            if res.get("identity_consistent") is False or risk.get("identity_consistent") is False:
                return {"status": "INSUFFICIENT", "sample_count": res.get("sample_count"),
                        "sample_period": res.get("sample_period"),
                        "reason": "mae_identity_or_artifact_inconsistent",
                        "mae_risk_stats": risk}
            if risk and (risk.get("version_consistent") is False
                         or not risk.get("calculation_version")):
                return {"status": "INSUFFICIENT", "sample_count": res.get("sample_count"),
                        "sample_period": res.get("sample_period"),
                        "reason": "mae_calculation_version_missing_or_inconsistent",
                        "mae_risk_stats": risk}
            return {"status": "OK", "sample_count": res.get("sample_count"),
                    "sample_period": res.get("sample_period"),
                    "model_versions": res.get("model_versions"),
                    "feature_versions": res.get("feature_versions"),
                    "mae": m.get("path_mae"), "mfe": m.get("path_mfe"),
                    "calculation_version": risk.get("calculation_version"),
                    "mae_risk_stats": risk,
                    "identity": res.get("identity"),
                    "evaluation_ids": res.get("evaluation_ids")}
        return {"status": res.get("status"), "sample_count": res.get("sample_count"),
                "sample_period": res.get("sample_period"),
                "model_versions": res.get("model_versions"),
                "feature_versions": res.get("feature_versions"),
                "mae_risk_stats": ((res.get("metrics") or {}).get("path_mae_risk")
                                   if isinstance(res.get("metrics"), dict) else None)}
    except Exception:
        return {"status": "BLOCKED", "sample_count": 0}


def _horizon_decision(label, h, targets, cur_price, prev_close, board, is_st, cfg, risk_params,
                      capital, trade_date, mae, mfe, model_name, model_version, probs, base_time,
                      mae_source="historical_path_computed", calibration_status="nominal_uncalibrated",
                      pit_status="not_strict", path_meta=None, oos=None,
                      feature_version=None, calibration_version=None, artifact_id=None,
                      prediction_event_id=None):
    cq = targets["close"]
    try:
        tgt_date = trading_calendar.next_trading_day(trade_date, h)
    except Exception:
        tgt_date = None
    try:
        entry_date_planned = trading_calendar.next_trading_day(trade_date, 1)
    except Exception:
        entry_date_planned = None
    try:
        earliest_exit_date = trading_calendar.next_trading_day(trade_date, 2)
    except Exception:
        earliest_exit_date = None
    date_contract = {
        "prediction_date": str(trade_date)[:10] if trade_date is not None else None,
        "entry_date": entry_date_planned,
        "entry_date_planned": entry_date_planned,
        "earliest_exit_date": earliest_exit_date,
        "prediction_target_date": tgt_date,
        "planned_exit_date": tgt_date if h >= 2 else None,
        "prediction_horizon": int(h),
        "holding_horizon": int(h - 1) if h >= 2 else None,
        "tradable": bool(h >= 2 and tgt_date),
        "date_match": bool(h >= 2 and tgt_date),
        "rule": "T 日收盘预测；T+1 开盘入场；A股 T+1 最早 T+2 卖出；退出分布必须与预测目标日一致",
    }
    hpred = {
        "horizon": label, "horizon_days": h, "target_date": tgt_date,
        "base_time": base_time, "date_contract": date_contract,
        "entry_date_planned": entry_date_planned, "earliest_exit_date": earliest_exit_date,
        "planned_exit_date": date_contract["planned_exit_date"],
        "holding_horizon": date_contract["holding_horizon"],
        "tradable": date_contract["tradable"], "date_match": date_contract["date_match"],
        "p10": cq["p10"], "p25": cq["p25"], "p50": cq["p50"], "p75": cq["p75"], "p90": cq["p90"],
        "model_name": model_name, "model_version": model_version,
        "feature_version": feature_version or "n/a",
        "calibration_version": calibration_version,
        "artifact_id": artifact_id, "model_artifact_id": artifact_id,
        "prediction_event_id": prediction_event_id,
        "calibration_status": calibration_status, "pit_status": pit_status,
        "expected_mae": (None if mae is None else round(abs(float(mae)), 6)),
        "expected_mfe": (None if mfe is None else round(float(mfe), 6)),
        "mae_horizon": label, "mfe_horizon": label,
        "mae_source": mae_source, "mfe_source": mae_source,
        "sample_count": None, "sample_period": None,
    }
    hpred["oos_provenance"] = oos or {}
    if mae_source == "oos" and isinstance(oos, dict) and oos.get("status") == "OK":
        risk_stats = oos.get("mae_risk_stats") or {}
        calc_version = oos.get("calculation_version")
        hpred.update({
            "sample_count": oos.get("sample_count"),
            "mae_sample_count": oos.get("sample_count"),
            "mae_sample_period": oos.get("sample_period"),
            "mae_oos_status": "valid", "oos_status": "valid",
            "label_maturity_status": "mature",
            "mae_pit_qualification": "strict_pit", "pit_qualification": "strict_pit",
            "mae_calculation_version": calc_version, "calculation_version": calc_version,
            "mae_risk_stats": risk_stats,
            "mae_model_name": model_name, "mae_model_version": model_version,
            "mae_feature_version": feature_version,
            "mae_calibration_version": calibration_version,
            "mae_artifact_id": artifact_id,
            "oos_evaluation_ids": oos.get("evaluation_ids") or [],
        })
    risk = risk_analyzer.analyze(hpred, risk_params, require_provenance=False)
    buy = decision_builder.build_buy(cur_price, hpred, risk, risk_params, cfg,
                                     cost_evidence=None, market_rule_evidence=None,
                                     capital=capital, prev_close=prev_close, board=board,
                                     is_st=is_st, base_time=base_time)
    plan = buy.get("buy_price_plan") or {}
    sell = None
    capital_pnls = []
    if buy.get("feasible") and buy.get("order_shares"):
        shares = buy.get("order_shares")
        sell = decision_builder.build_sell(
            buy["buy_high"], hpred, shares, cfg, buy.get("stop_ref"),
            trade_date=trade_date, risk=risk, buy=buy,
            date_contract=date_contract, oos=oos,
            calibration={"status": calibration_status})
        for cap in CAPITALS:
            n = F.round_lot(cap / buy["buy_high"], cfg.lot_size)
            if n <= 0:
                continue
            pnl = F.order_net_pnl(n, buy["buy_high"], float(cq["p50"]), cfg)
            if pnl.get("valid"):
                capital_pnls.append({"capital": cap, "shares": n, "gross": pnl["gross_pnl"],
                                     "net": pnl["net_pnl"], "net_return": pnl["net_return"]})
    risk_view = {
        "status": risk.get("status"),
        "mae": risk.get("mae"), "mae_mean": (None if mae is None else round(abs(float(mae)), 6)),
        "mfe": risk.get("mfe"),
        "mae_quantile_used": risk.get("mae_quantile_used"),
        "mae_quantile_value": risk.get("mae_quantile_value"),
        "mae_is_risk_quantile": risk.get("mae_is_risk_quantile"),
        "mae_sample_count": risk.get("mae_sample_count"),
        "mae_sample_period": risk.get("mae_sample_period"),
        "mae_calculation_version": risk.get("mae_calculation_version"),
        "reasons": risk.get("reasons"),
        "provenance": risk.get("provenance"),
        "volatility": risk.get("volatility"), "risk_reward_ratio": risk.get("risk_reward_ratio"),
        "mae_source": mae_source, "provenance_ok": risk.get("provenance_ok"),
    }
    buy_view = {
        "feasible": bool(buy.get("feasible")), "decision_status": buy.get("decision_status"),
        "buy_high": buy.get("buy_high"), "order_shares": buy.get("order_shares"),
        "max_acceptable_buy_price": plan.get("max_acceptable_buy_price"),
        "reasonable_buy_high": plan.get("reasonable_buy_high"),
        "reasonable_buy_low": plan.get("reasonable_buy_low"),
        "reasonable_buy_low_reason": plan.get("reasonable_buy_low_reason"),
        "legal_price_limit_low": plan.get("legal_price_limit_low"),
        "legal_price_limit_high": plan.get("legal_price_limit_high"),
        "preferred_entry_price": plan.get("preferred_entry_price"),
        "net_return": buy.get("net_return"), "net_rr": buy.get("net_rr"),
        "expected_net_return": buy.get("expected_net_return"),
        "expected_net_profit": buy.get("expected_net_profit"),
        "expected_basis": buy.get("expected_basis"),
        "stop_ref": buy.get("stop_ref"), "loss_amt": buy.get("loss_amt"),
        "reason": buy.get("reason"), "basis": plan.get("basis"),
        "executable": buy.get("executable"), "executable_reasons": buy.get("executable_reasons"),
        "p10_risk": buy.get("p10_risk"), "solve_trace": buy.get("solve_trace"),
        "scenarios": buy.get("scenarios") or {}, "cost_breakdown": buy.get("cost_breakdown"),
        "field_status": buy.get("field_status") or {},
        "blocked_fields": buy.get("blocked_fields") or {},
        "date_contract": date_contract,
    }
    sell_view = None if sell is None else {
        "status": sell.get("status"), "reasons": sell.get("reasons"),
        "preferred_sell_price": sell.get("preferred_sell_price"),
        "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
        "take_profit_2_verified": sell.get("take_profit_2_verified"),
        "tp2_validation_status": sell.get("tp2_validation_status"),
        "stop_loss_price": sell.get("stop_loss_price"), "breakeven_sell_price": sell.get("breakeven_sell_price"),
        "time_exit_date": sell.get("time_exit_date"), "time_exit_price": sell.get("time_exit_price"),
        "scenario_pnl": sell.get("scenario_pnl"), "net_profit_breakdown": sell.get("net_profit_breakdown"),
        "exit_tranches": sell.get("exit_tranches"),
        "risk_notes": sell.get("risk_notes"),
        "field_status": sell.get("field_status") or {},
        "blocked_fields": sell.get("blocked_fields") or {},
        "date_contract": date_contract,
    }
    diag = FD.diagnose_fields(
        risk=risk, buy={**buy, **plan}, sell=sell_view or {}, horizon=h,
        date_contract=date_contract, oos=oos or {},
        calibration={"status": calibration_status},
        expected_distribution=bool(buy.get("distribution_method")
                                   and buy.get("distribution_weights")))
    return {
        "status": buy.get("decision_status"), "target_date": tgt_date, "horizon_days": h,
        "quantiles": targets, "probabilities": probs, "path_meta": path_meta,
        "prediction_event_id": prediction_event_id,
        "prediction_date": date_contract["prediction_date"],
        "entry_date_planned": entry_date_planned,
        "earliest_exit_date": earliest_exit_date,
        "prediction_target_date": tgt_date,
        "planned_exit_date": date_contract["planned_exit_date"],
        "holding_horizon": date_contract["holding_horizon"],
        "tradable": date_contract["tradable"],
        "date_match": date_contract["date_match"],
        "date_contract": date_contract,
        "trading_status": ("BLOCKED_HORIZON_T1" if h == 1 else
                           buy.get("decision_status") if not buy.get("feasible") else "ESTIMATE_ONLY"),
        "risk": risk_view,
        "buy": buy_view,
        "sell": sell_view,
        "capital_pnls": capital_pnls,
        "oos_provenance": oos or {},
        "calibration_status": calibration_status,
        "field_status": diag["field_status"],
        "blocked_fields": diag["blocked_fields"],
    }


def _apply_qhat(targets, qhat, cur_close, rule):
    """P1-04：按每目标 qhat 外扩 P10/P90，再重新施加涨跌停 + 一致性 + 单调校验；失败抛异常（调用方回退）。"""
    out = copy.deepcopy(targets)
    for tgt in ("high", "low", "close"):
        td = out.get(tgt) or {}
        q = qhat.get(tgt) if isinstance(qhat, dict) else None
        if isinstance(q, dict):
            q = q.get("80") or q.get(80)
        if q is None:
            continue
        if td.get("p10") is not None:
            td["p10"] = round(float(td["p10"]) - float(q), 3)
        if td.get("p90") is not None:
            td["p90"] = round(float(td["p90"]) + float(q), 3)
    from ..models._common import finalize_targets
    out = finalize_targets(out, float(cur_close), rule)
    for k in _QKEYS:
        lo = (out.get("low") or {}).get(k); cl = (out.get("close") or {}).get(k); hi = (out.get("high") or {}).get(k)
        if None not in (lo, cl, hi) and not (float(lo) - 1e-6 <= float(cl) <= float(hi) + 1e-6):
            raise ValueError("calibration consistency violated")
    return out


def _statistical_block(df, symbol, cur_price, prev_close, board, is_st, cfg, risk_params, capital,
                       trade_date, base_time, rule, status_uncertain, horizon_specs=None):
    """P0-01（增量15.2）：统计基线统一走 baseline.predict_statistical(horizon_days)（与生产同一入口、同一算法）。
    逐周期返回终点 OHLC 分布 + 持有期路径极值分布 + 算法元数据；不再调用独立的 _simulate_path_dist。"""
    horizons = {}
    for label, h in (horizon_specs or HORIZONS):
        mc = predict_statistical(df, symbol, rule=rule, horizon_days=h)
        tgt = mc["targets"]; probs = mc.get("probabilities") or {}
        path = mc.get("path") or {}
        meta = mc.get("meta") or {}
        mae = mc.get("mae"); mfe = mc.get("mfe")
        algo = meta.get("algorithm_version") or "mc_path_v2"
        method = mc.get("method") or meta.get("method")
        path_meta = {"method": method, "algorithm_version": algo, "horizon_days": meta.get("horizon_days"),
                     "seed": meta.get("seed"), "mc_sims": meta.get("mc_sims"),
                     "source": "unified_predict_statistical", "intraday_available": True, "path": path}
        hd = _horizon_decision(label, h, tgt, cur_price, prev_close, board, is_st, cfg, risk_params,
                               capital, trade_date, mae, mfe, "statistical_mc", "%s_h%d" % (algo, h),
                               probs, base_time, mae_source=(method or "path_simulation"), path_meta=path_meta)
        hd["path"] = path
        hd["algorithm_version"] = algo
        hd["method"] = method
        hd["seed"] = meta.get("seed")
        hd["mc_sims"] = meta.get("mc_sims")
        horizons[label] = hd
    return {"model_name": "statistical_mc", "model_version": "unified_mc_v15_2",
            "artifact_id": None, "source": "computed_estimate_on_real_kline", "status": "ESTIMATE",
            "horizons": horizons, "oos": {"status": "BLOCKED", "sample_count": 0},
            "calibration": {"status": "nominal_uncalibrated"}, "decision_basis": "statistical_baseline"}


def _strict_time_ordering(ev):
    """13.9f P1-01：严格时间顺序校验 feature_available_at <= prediction_started_at <= prediction_completed_at。

    任一字段缺失/不可解析，或顺序错误，返回 (False, reason)。"""
    from .. import timeutil
    try:
        _fa = timeutil.to_aware((ev or {}).get("feature_available_at"))
        _st = timeutil.to_aware((ev or {}).get("prediction_started_at"))
        _ct = timeutil.to_aware((ev or {}).get("prediction_completed_at"))
    except Exception:
        return False, "time_unparseable"
    if _fa is None or _st is None or _ct is None:
        return False, "time_missing"
    if _fa > _st:
        return False, "feature_after_start"
    if _st > _ct:
        return False, "start_after_complete"
    return True, None


def _select_valid_event(events, analysis_date, aid=None, model_name=None, model_version=None,
                        feature_version=None):
    """13.9e P1-02/P1-04 + 13.9f P1-01 + 13.9g P0-01：选有效事件并**逐条独立**校验制品身份。

    每条候选事件必须独立通过 resolve_and_validate_event_artifact 解析出与本次决策一致的 artifact_id，
    不得继承其他事件的 artifact_id；解析失败/多候选/缺失/不一致 → 丢弃该候选（不调用 OOS/校准）。"""
    from .. import prediction_events as pe
    from ..models import artifact_registry as ar
    best = None
    best_das = None
    for ev in (events or []):
        if _is_historical_replay(ev):
            continue
        if str(ev.get("prediction_status") or "").lower() not in _VALID_PRED_STATUS:
            continue
        dist = pe.get_event_distribution(ev) or {}
        if not (dist.get("close") and dist["close"].get("p10") is not None):
            continue
        if str(ev.get("pit_status") or "").upper() in ("BLOCKED",):
            continue
        cutoff = str(ev.get("prediction_cutoff") or "")[:10]
        if not cutoff:
            continue
        if analysis_date and cutoff > str(analysis_date)[:10]:
            continue
        das = str(ev.get("data_as_of") or "")[:10]
        if das and analysis_date and das > str(analysis_date)[:10]:
            continue
        # 13.9g P0-01：逐条独立解析，必须等于本次决策 artifact_id（禁止继承/补身份）。
        # 仅补齐分组键 model_name/model_version（缺失时用本组模型；绝不补 artifact_id / feature_version）。
        if aid is not None:
            _eff = dict(ev)
            if _eff.get("model_name") in (None, ""):
                _eff["model_name"] = model_name
            if _eff.get("model_version") in (None, ""):
                _eff["model_version"] = model_version
            try:
                _r = ar.resolve_and_validate_event_artifact(
                    _eff, model_name=model_name, model_version=model_version, feature_version=feature_version)
            except Exception:
                _r = {"status": "ERROR"}
            if _r.get("status") != "OK" or _r.get("artifact_id") != aid:
                continue
        _time_ok, _time_reason = _strict_time_ordering(ev)
        cand = dict(ev)
        cand["_strict_time_ok"] = bool(_time_ok)
        cand["_strict_time_reason"] = _time_reason
        if best is None or (das or "") > (best_das or ""):
            best = cand
            best_das = das or ""
    return best


def _event_model_block(model_name, model_version, events_by_h, symbol, cur_price, prev_close, board,
                       is_st, cfg, risk_params, capital, trade_date, base_time, rule, feature_version=None,
                       horizon_specs=None):
    """P1-02/03/04：真实事件→逐周期决策（有效事件校验/状态按 feasible/校准证据消费/制品一致）。"""
    hzs = horizon_specs or HORIZONS
    from .. import prediction_events as pe
    from ..calibration import store as cal_store
    events_by_h = {l: [ev for ev in evs if not _is_historical_replay(ev)]
                   for l, evs in (events_by_h or {}).items()}
    any_ev = None
    for l, _ in hzs:
        evs = events_by_h.get(l) or []
        if evs:
            any_ev = evs[0]; break
    if any_ev is None:
        # 13.9f：无任何真实预测事件 → 不冒充真实模型结论，不计算 OOS/校准
        return {"model_name": model_name, "model_version": model_version, "artifact_id": None,
                "feature_version": feature_version, "source": "prediction_event", "status": "NO_PREDICTION",
                "horizons": {l: {"status": "NO_PREDICTION", "target_date": None, "horizon_days": h,
                                 "quantiles": None, "buy": None, "sell": None, "capital_pnls": [],
                                 "risk": None, "reason": "无该模型真实预测事件"} for l, h in hzs},
                "oos": {"status": "NO_PREDICTION", "sample_count": 0},
                "calibration": {"status": "nominal_uncalibrated"}, "pit_qualification": "none",
                "decision_basis": "real_model"}
    fv = feature_version or (any_ev or {}).get("feature_version")
    aid = None
    art_status = "ERROR"
    art_reason = None
    try:
        from ..models import artifact_registry as ar
        # 仅补齐分组键（缺失时用本组模型；绝不补 artifact_id / feature_version）
        _any_eff = dict(any_ev)
        if _any_eff.get("model_name") in (None, ""):
            _any_eff["model_name"] = model_name
        if _any_eff.get("model_version") in (None, ""):
            _any_eff["model_version"] = model_version
        _res = ar.resolve_and_validate_event_artifact(_any_eff, model_name=model_name,
                                                      model_version=model_version, feature_version=fv)
        art_status = _res.get("status") or "ERROR"
        art_reason = _res.get("reason")
        aid = _res.get("artifact_id") if art_status == "OK" else None
    except Exception as e:  # noqa
        art_status = "ERROR"; art_reason = "%s:%s" % (type(e).__name__, e); aid = None
    if art_status != "OK" or not aid:
        # 13.9f P0-03：制品身份无法确认 → 正式模型决策 BLOCKED/INSUFFICIENT；
        # 禁止 OOS/校准/跨 artifact_id 聚合，禁止未验证事件进入 OK。
        _blocked = {l: {"status": "BLOCKED", "target_date": None, "horizon_days": h,
                        "quantiles": None, "buy": None, "sell": None, "capital_pnls": [],
                        "risk": None,
                        "reason": "制品身份无法确认(%s) → BLOCKED；禁止使用其他制品 OOS/校准证据" % art_status}
                    for l, h in hzs}
        return {"model_name": model_name, "model_version": model_version, "artifact_id": None,
                "feature_version": fv, "source": "prediction_event", "status": "INSUFFICIENT",
                "horizons": _blocked, "oos": {"status": "BLOCKED", "sample_count": 0},
                "calibration": {"status": "nominal_uncalibrated"}, "pit_qualification": "none",
                "decision_basis": "real_model",
                "block_reason_detail": "artifact_identity_unresolved(%s)%s" % (
                    art_status, (":" + str(art_reason)) if art_reason else "")}
    horizons = {}
    any_feasible = False; strict_feasible = False; any_pred = False
    calib_used = "nominal_uncalibrated"
    for label, h in hzs:
        ev = _select_valid_event(events_by_h.get(label), trade_date, aid,
                               model_name=model_name, model_version=model_version,
                               feature_version=fv)
        if not ev:
            horizons[label] = {"status": "NO_PREDICTION", "target_date": None, "horizon_days": h,
                               "quantiles": None, "buy": None, "sell": None, "capital_pnls": [],
                               "risk": None, "reason": "无有效预测事件(状态/分布/PIT/日期/制品不满足)"}
            continue
        dist = pe.get_event_distribution(ev) or {}
        targets = {"high": dist.get("high") or dist["close"], "low": dist.get("low") or dist["close"],
                   "close": dist["close"]}
        # 13.9e P1-01：严格 PIT 分级（DB 重算证据模式，不信事件自报字符串）
        emode = None
        try:
            emode = (pe.classify_evidence_mode(ev) or {}).get("mode")
        except Exception:
            emode = None
        _time_ok = ev.get("_strict_time_ok", False)
        pit_strict = (emode == "STRICT_PIT") and bool(_time_ok)
        # P1-04：按完整身份读校准证据，validated+未过期才扩区间
        cal_status = "nominal_uncalibrated"
        try:
            cal_ev = cal_store.get_calibration_evidence(
                symbol=symbol, horizon=label, model_name=model_name, model_version=model_version,
                artifact_id=aid, feature_version=fv, calibration_version=ev.get("calibration_version"),
                method="split_conformal_time_split", method_version="v2")
        except Exception:
            cal_ev = None
        if cal_ev and cal_ev.get("validated") and not cal_ev.get("expired") and cal_ev.get("qhat"):
            try:
                targets = _apply_qhat(targets, cal_ev["qhat"], cur_price, rule)
                cal_status = "split_conformal_oos_validated"; calib_used = cal_status
            except Exception:
                cal_status = "nominal_uncalibrated"
        oos = _model_oos(symbol, label, model_name, model_version, feature_version=fv,
                            calibration_version=ev.get("calibration_version"), artifact_id=aid)
        mae = oos.get("mae"); mfe = oos.get("mfe")
        _oos_reason = oos.get("reason") or "missing_eligible_oos_mae"
        hd = _horizon_decision(label, h, targets, cur_price, prev_close, board, is_st, cfg, risk_params,
                               capital, trade_date, mae, mfe, model_name, model_version, {}, base_time,
                               mae_source=("oos" if mae is not None else "oos_missing"),
                               calibration_status=cal_status,
                               path_meta={"intraday_available": False}, oos=oos,
                               feature_version=fv, calibration_version=ev.get("calibration_version"),
                               artifact_id=aid, prediction_event_id=ev.get("prediction_event_id"))
        if mae is None:
            hd["reason"] = "OOS MAE/MFE unavailable: %s; decision INSUFFICIENT" % _oos_reason
        hd["calibration_status"] = cal_status
        hd["evidence_mode"] = emode
        hd["pit_strict"] = bool(pit_strict)
        hd["calibration_version"] = ev.get("calibration_version")
        # P0-01(26.2)：附真实前向 OOS 聚合来源证明（供 decision_card 校验 actual_performance 真实性）
        hd["oos_provenance"] = {
            "source": "oos_aggregation", "status": oos.get("status"),
            "sample_count": oos.get("sample_count"), "sample_period": oos.get("sample_period"),
            "eligibility": "ELIGIBLE", "include_fixtures": False,
            "agg_model_versions": oos.get("model_versions"), "agg_feature_versions": oos.get("feature_versions"),
            "calculation_version": oos.get("calculation_version"),
            "mae_risk_stats": oos.get("mae_risk_stats"),
            "identity": {"symbol": symbol, "horizon": label, "model_name": model_name,
                         "model_version": model_version, "artifact_id": aid, "feature_version": fv,
                         "calibration_version": ev.get("calibration_version")},
        }
        horizons[label] = hd
        any_pred = True
        if (hd.get("buy") or {}).get("feasible"):
            any_feasible = True
            if pit_strict:
                strict_feasible = True
    # P1-03 + P1-01：状态按 buy.feasible + 严格 PIT 判定（非严格 PIT 不得标 OK）
    if strict_feasible:
        status = "OK"
    elif any_feasible:
        status = "ESTIMATE"  # 可行但 PIT 非严格 → 仅估算，不冒充验证过的 real_model
    elif any_pred:
        status = "INSUFFICIENT"
    else:
        status = "NO_PREDICTION"
    oos0 = _model_oos(symbol, "T+1", model_name, model_version, feature_version=fv,
                      calibration_version=(any_ev or {}).get("calibration_version"), artifact_id=aid)
    pit_qual = ("strict" if strict_feasible else ("non_strict" if any_feasible
                else ("insufficient" if any_pred else "none")))
    return {"model_name": model_name, "model_version": model_version, "artifact_id": aid,
            "feature_version": fv, "source": "prediction_event", "status": status,
            "horizons": horizons, "oos": oos0, "calibration": {"status": calib_used},
            "calibration_method": "split_conformal_time_split", "calibration_method_version": "v2",
            "pit_qualification": pit_qual, "decision_basis": "real_model"}


def _horizon_oos_mae(m, label):
    r = (((m.get("horizons") or {}).get(label) or {}).get("risk") or {}).get("mae")
    return None if r is None else float(r)


def _horizon_buy_attr(m, label, key):
    v = (((m.get("horizons") or {}).get(label) or {}).get("buy") or {}).get(key)
    return None if v is None else float(v)


def _horizon_adoption_key(m, label):
    """P1-01(26.3)：**单周期**评价键——只用该 horizon 自身的 [OOS MAE, net_rr, net_return]，
    绝不把不同周期指标拼接为同一模型评分。MAE 越低越好（缺→最差）=> net_rr 越高 => net_return（末位裁决）。"""
    mae = _horizon_oos_mae(m, label)
    mae_key = (mae is None, mae if mae is not None else 9e9)
    rr = _horizon_buy_attr(m, label, "net_rr")
    nr = _horizon_buy_attr(m, label, "net_return")
    return (mae_key, -(rr if rr is not None else -9e9), -(nr if nr is not None else -9e9))


def _horizon_qualified(m, label):
    """P1-01/P1-02(26.2/26.3)：该模型在该周期是否具备**真实前向 OOS 资格**——source=prediction_event、
    model 级 status=OK、该周期有 OOS MAE、且该周期 oos_provenance 通过**完整身份**校验（含 artifact_id/feature_version）；
    并交叉校验 identity.horizon/model_name/model_version 与该周期/模型一致，错配→不通过。"""
    if m.get("source") != "prediction_event" or m.get("status") != "OK":
        return False
    hd = (m.get("horizons") or {}).get(label) or {}
    if (hd.get("risk") or {}).get("mae") is None:
        return False
    prov = hd.get("oos_provenance") or {}
    try:
        from .evidence_grade import validate_oos_provenance as _v
    except Exception:
        return False
    if not _v(prov):
        return False
    ident = prov.get("identity") or {}
    if str(ident.get("horizon")) != str(label):
        return False
    if str(ident.get("model_name")) != str(m.get("model_name")):
        return False
    if str(ident.get("model_version")) != str(m.get("model_version")):
        return False
    # P1-02(26.3.1)：交叉核验制品/特征版本与当前模型一致，禁止跨制品/跨 feature_version 复用 OOS
    if str(ident.get("artifact_id")) != str(m.get("artifact_id")):
        return False
    if str(ident.get("feature_version")) != str(m.get("feature_version")):
        return False
    return True


def _model_has_valid_oos(m):
    """P1-01(26.2)/P1-02(26.3)：模型是否具备真实前向 OOS 验证资格（任一周期完整身份 OOS 证明）。"""
    return any(_horizon_qualified(m, l) for l, _ in HORIZONS)


def select_adopted_by_horizon(models, horizon_specs=None):
    """P1-01(26.3)：按 horizon 独立采纳——每个周期只在该周期合格模型里按同周期 MAE/net_rr/net_return 择优；
    不同周期互相隔离，绝不混用跨周期指标。返回 {label: model|None}。"""
    out = {}
    for label, _ in (horizon_specs or HORIZONS):
        cands = [m for m in models if _horizon_qualified(m, label)]
        out[label] = min(cands, key=lambda m: _horizon_adoption_key(m, label)) if cands else None
    return out


def select_adopted_model(models):
    """向后兼容：返回按 horizon 采纳后的“最佳周期”模型（可追溯到具体 horizon）；无合格→None（不伪造排名）。"""
    by_h = select_adopted_by_horizon(models)
    winners = [(label, m) for label, m in by_h.items() if m is not None]
    if not winners:
        return None

    def _nr(label, m):
        v = _horizon_buy_attr(m, label, "net_return")
        return v if v is not None else -9e9
    winners.sort(key=lambda lm: _nr(lm[0], lm[1]), reverse=True)
    return winners[0][1]


def normalize_center_horizons(horizon_ids=None):
    """Return validated (label, days) pairs; None preserves the original API default."""
    if horizon_ids is None:
        return list(HORIZONS)
    if isinstance(horizon_ids, str):
        raw = [x.strip() for x in horizon_ids.split(",") if x.strip()]
    else:
        raw = list(horizon_ids or [])
    if not raw:
        return list(HORIZONS)
    out=[]; seen=set()
    for item in raw:
        text=str(item).strip().upper()
        if text.startswith("T"):
            text=text[1:].strip()
            if text.startswith("+"):
                text=text[1:].strip()
        try:
            days=int(text)
        except Exception:
            raise ValueError("unsupported_horizon:%s" % item)
        if days not in SUPPORTED_CENTER_HORIZON_DAYS:
            raise ValueError("unsupported_horizon:%s" % item)
        label="T+%d" % days
        if label not in seen:
            out.append((label, days)); seen.add(label)
    return out


def build_center_payload(symbol="600000", capital=30000, history_days=120, mae_quantile=None,
                         base_date=None, horizon_ids=None):
    symbol = str(symbol or "").strip()
    try:
        capital = float(capital)
    except Exception:
        capital = 30000.0
    try:
        hzs = normalize_center_horizons(horizon_ids)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    df = em_client.kline(symbol, period="daily", adjust="qfq", beg="20220101", end="20500101")
    if df is None or len(df) < 60:
        return {"ok": False, "error": "行情样本不足(<60)，无法生成决策中心"}

    historical_as_of = bool(base_date)
    requested_base_date = str(base_date)[:10] if base_date else None
    if historical_as_of:
        try:
            dt.date.fromisoformat(requested_base_date)
        except Exception:
            return {"ok": False, "error": "invalid_base_date: expected YYYY-MM-DD"}
        df = df[df["date"].astype(str).str[:10] <= requested_base_date].copy()
        if df is None or len(df) < 60:
            return {"ok": False, "error": "base_date_history_insufficient(<60)"}
        last_date = str(df["date"].iloc[-1])[:10]
        if last_date != requested_base_date:
            return {"ok": False, "error": "base_date_not_available_or_not_trading",
                    "requested_base_date": requested_base_date,
                    "latest_available_on_or_before": last_date}
        current_price = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else current_price
        spot = {}
        quote_time = None
        name = str(df["name"].iloc[-1]) if "name" in df.columns and len(df) else symbol
        is_st = False
    else:
        last_date = str(df["date"].iloc[-1])[:10]
        last_close = float(df["close"].iloc[-1])
        secid = em_client.secid(symbol)
        spot = em_client.spot_by_code().get(symbol) or {}
        quote_time = _real_quote_time(symbol, secid)
        current_price = float(spot.get("price") or last_close)
        prev_close = float(spot.get("pre_close") or last_close)
        name = spot.get("name") or str(df["name"].iloc[-1])
        is_st = "ST" in str(name).upper()
    board = _board_of(symbol)
    cfg = _cost_cfg()
    rule, status_uncertain = _build_rule(symbol, last_date, current_price, board, is_st,
                                         st_known=not historical_as_of)
    risk_params = {"r_min": 0.005, "dd_max_ratio": 0.10, "rr_min": 1.0, "alpha": 1.5,
                   "gap_ratio": 0.01, "min_stop_dist": 0.005, "max_acceptable_loss_ratio": 0.08}
    # §三（本轮）：风险偏好显式输入——只有显式选定 p75/p90/p95 才使用真实 OOS MAE 分位（否则沿用均值，明确标注）。
    # 分位不可用/版本不一致/样本不足 → risk_analyzer 返回 INSUFFICIENT，绝不回退均值冒充分位。
    if mae_quantile in ("p75", "p90", "p95"):
        risk_params["mae_quantile"] = mae_quantile

    models = []
    stat_block = _statistical_block(df, symbol, current_price, prev_close, board, is_st, cfg,
                                    risk_params, capital, last_date, quote_time, rule, status_uncertain,
                                    horizon_specs=hzs)
    models.append(stat_block)
    try:
        from .. import prediction_events as pe
        all_events = [] if historical_as_of else (pe.list_prediction_events(symbol=symbol) or [])
    except Exception:
        all_events = []
    grouped = {}
    for ev in all_events:
        key = (str(ev.get("model_name")), str(ev.get("model_version")))
        grouped.setdefault(key, {}).setdefault(str(ev.get("horizon")), []).append(ev)
    for (mn, mv), byh in grouped.items():
        models.append(_event_model_block(mn, mv, byh, symbol, current_price, prev_close, board,
                                         is_st, cfg, risk_params, capital, last_date, quote_time, rule,
                                         horizon_specs=hzs))
    present = set(str(k[0]) for k in grouped.keys())
    for rm in REQUIRED_MODELS:
        if rm not in present:
            # INC27: 无事件时区分「无生产制品」与「有制品但无前向预测事件」（NO_PRODUCTION_ARTIFACT / NO_PREDICTION）
            _art = None
            try:
                from ..models import artifact_registry as _ar
                _art = _ar.find_artifact_by_model(rm, purpose="production")
            except Exception:
                _art = None
            if _art:
                _st = "NO_PREDICTION"; _rsn = "有生产制品但无该模型真实预测事件"
                _mv = _art.get("model_version"); _aid = _art.get("artifact_id")
            else:
                _st = "NO_PRODUCTION_ARTIFACT"; _rsn = "无生产模型制品（需先训练并登记生产制品）"
                _mv = None; _aid = None
            models.append({"model_name": rm, "model_version": _mv, "artifact_id": _aid,
                           "source": "prediction_event", "status": _st, "feature_version": None,
                           "horizons": {l: {"status": _st, "horizon_days": h, "quantiles": None,
                                            "buy": None, "sell": None, "capital_pnls": [], "risk": None,
                                            "reason": _rsn} for l, h in hzs},
                           "oos": {"status": _st, "sample_count": 0},
                           "calibration": {"status": "nominal_uncalibrated"}, "decision_basis": "none"})

    # P1-01(26.3)：按 horizon 独立采纳模型（每个周期只与同周期指标比较，绝不跨周期混合指标）
    adopted_by_h = select_adopted_by_horizon(models, horizon_specs=hzs)
    horizons = {}
    adopted_detail = {}
    real_any = False
    for label, _ in hzs:
        _m = adopted_by_h.get(label)
        if _m is not None:
            horizons[label] = (_m.get("horizons") or {}).get(label) or (stat_block["horizons"].get(label))
            adopted_detail[label] = {"model_name": _m.get("model_name"), "model_version": _m.get("model_version"),
                                     "artifact_id": _m.get("artifact_id"), "feature_version": _m.get("feature_version"),
                                     "source": "prediction_event"}
            real_any = True
        else:
            horizons[label] = stat_block["horizons"].get(label)
            adopted_detail[label] = {"model_name": "statistical_mc", "model_version": stat_block["model_version"],
                                     "artifact_id": None, "feature_version": None,
                                     "source": "computed_estimate_on_real_kline"}
    stat_feasible = any(((stat_block["horizons"].get(l) or {}).get("buy") or {}).get("feasible") for l, _ in hzs)
    if real_any:
        decision_basis = "real_model"
    elif stat_feasible:
        decision_basis = "statistical_baseline_only"
    else:
        decision_basis = "none"
    adopted_model = None  # est_best 确定后按具体 horizon 追溯设置

    ranking = []
    for label, h in hzs:
        b = (horizons.get(label) or {}).get("buy") or {}
        selected_hd = horizons.get(label) or {}
        if (selected_hd.get("tradable") is not False and selected_hd.get("date_match") is not False
                and b.get("feasible") and b.get("net_return") is not None):
            ranking.append({"horizon": label, "net_return": b.get("net_return")})
    ranking.sort(key=lambda x: x["net_return"], reverse=True)
    est_best = ranking[0]["horizon"] if ranking else None
    if decision_basis != "none" and est_best:
        adopted_model = adopted_detail.get(est_best)
    rec = horizons.get(est_best) or {}
    rbuy = rec.get("buy") or {}
    rsell = rec.get("sell") or {}

    hist = df.tail(int(history_days))
    history = [{"date": str(r["date"])[:10], "open": float(r["open"]), "close": float(r["close"]),
                "high": float(r["high"]), "low": float(r["low"])} for _, r in hist.iterrows()]

    if decision_basis == "none":
        decision_status = "NO_VALID_MODEL_DECISION"
    else:
        decision_status = rec.get("status") or "BLOCKED"
    overview = {
        "decision_basis": decision_basis,
        "adopted_model": adopted_model,
        "adopted_per_horizon": adopted_detail,
        "estimated_horizon_ranking": ranking,
        "estimated_best_horizon": est_best,
        "decision_status": decision_status,
        "buy_range_low": rbuy.get("reasonable_buy_low"),
        "buy_range_low_reason": (rbuy.get("reasonable_buy_low_reason") or
                                 ("no_entry_value_model: 缺经验证入场价值/成交概率模型，合理买入下限暂无模型依据"
                                  if rbuy.get("reasonable_buy_low") is None else None)),
        "buy_range_high": rbuy.get("max_acceptable_buy_price"),
        "max_acceptable_buy_price": rbuy.get("max_acceptable_buy_price"),
        "preferred_entry_price": rbuy.get("preferred_entry_price"),
        "legal_price_limit_low": rbuy.get("legal_price_limit_low"),
        "legal_price_limit_high": rbuy.get("legal_price_limit_high"),
        "expected_sell_price": rsell.get("preferred_sell_price"),
        "take_profit": rsell.get("take_profit_1"), "take_profit_2": rsell.get("take_profit_2"),
        "stop_loss": rsell.get("stop_loss_price") or rbuy.get("stop_ref"),
        "expected_net_return": rbuy.get("expected_net_return"),
        "expected_net_profit": rbuy.get("expected_net_profit"),
        "expected_return_status": ("ESTIMATED" if rbuy.get("expected_net_return") is not None
                                   else "BLOCKED"),
        "expected_return_reason": rbuy.get("expected_basis"),
        "p50_scenario_net_return": rbuy.get("net_return"),
        "p50_scenario_net_profit": ((rsell.get("scenario_pnl") or {}).get("p50") or {}).get("net_pnl"),
        "date_contract": rec.get("date_contract"),
        "field_status": rec.get("field_status") or {},
        "blocked_fields": rec.get("blocked_fields") or {},
        "potential_loss_rate": (None if not rbuy.get("loss_amt") or not capital else round(-abs(rbuy["loss_amt"]) / capital, 4)),
        "capital": capital,
        "note": "decision_basis=real_model 时为真实模型结论；statistical_baseline_only 仅为统计估算基线（非多模型结论）；none=无合格模型。周期排序为未验证估算排序。",
    }

    reliability = ({"status": "BLOCKED", "models": [],
                    "note": "历史基准日估算不接入基准日之后的 OOS 聚合；请查看下方独立 Walk-forward 历史验证。"}
                   if historical_as_of else _model_reliability(symbol))
    evidence = {
        "price_class": ("HISTORICAL_QFQ_CLOSE" if historical_as_of else
                         ("LATEST_MARKET_QUOTE" if quote_time else "UNKNOWN")),
        "quote_time_available": bool(quote_time),
        "rule_uncertain": bool(status_uncertain),
        "cost_status": cfg.cost_status,
        "cost_note": "server_managed_default 公开标准费率（程序内置估算，非 user_confirmed、非 broker_verified）",
        "oos_status": reliability.get("status"),
        "calibration_status": rec.get("calibration_status") or "nominal_uncalibrated",
        "grade": "ESTIMATE",
        "historical_as_of": historical_as_of,
        "pit_status": "HISTORICAL_QFQ_NOT_ARCHIVED_STRICT_PIT" if historical_as_of else "LATEST_ESTIMATE",
        "not_live_ready_reason": (("历史 qfq 截断估算，非归档 Strict PIT，不可当作当时可执行回放；" if historical_as_of else
                                   ("行情报价时间缺失(UNKNOWN)" if not quote_time else "最新行情非实时可执行盘口")) +
                                 " + 成本未券商核验 + 无匹配的 OOS/校准证据"),
        "block_reasons": ((["historical_qfq_not_archived_strict_pit", "historical_oos_not_joined"] if historical_as_of else
                           ([] if quote_time else ["quote_time=UNKNOWN"])) +
                         ["oos_sample=0", "cost=server_managed_default",
                          "price=" + ("HISTORICAL_QFQ_CLOSE" if historical_as_of else "LATEST_MARKET_QUOTE")] +
                         (["rule_uncertain"] if status_uncertain else [])),
    }

    calc_trace = {
        "input": {"current_price": current_price, "prev_close": prev_close, "quote_time": quote_time,
                  "base_date": requested_base_date,
                  "quote_time_source": ("HISTORICAL_QFQ_CUTOFF" if historical_as_of else
                                        ("eastmoney_f86" if quote_time else "UNKNOWN")),
                  "history_last_date": last_date, "history_bars": int(len(df))},
        "cost": {**cfg.to_dict(), "source": "server_managed_default(program_builtin)", "confirmed_at": None},
        "models": [{"model_name": m["model_name"], "model_version": m["model_version"],
                    "source": m["source"], "status": m["status"]} for m in models],
        "decision_basis": decision_basis,
        "formula": {"buy": "反向逐 tick 求解 净收益≥r_min / 最大亏损≤dd_max / 净RR≥rr_min / 止损可执行 / 整手资金 / 涨跌停 的最高买入价",
                    "sell": "build_exit_plan：止盈=P75/P90终点情景，首选卖出=P50，止损=stop_ref，保本价覆盖双边成本，时间退出用交易日历",
                    "net": "net_pnl = order_sell_proceeds - order_buy_cost",
                    "multi_day": "T+3/T+5 逐日路径模拟（每日按当日前收涨跌停约束），区分 intraday_path 与 close_path"},
        "block_reason_detail": "ESTIMATE 级：无真实 OOS/校准时如实标注；成本 server_managed_default、价格最新行情；非正式 OK / 非 LIVE_READY。",
    }

    return {
        "ok": True, "symbol": symbol, "name": name, "board": board, "is_st": is_st,
        "base_date": requested_base_date,
        "historical_as_of": historical_as_of,
        "requested_horizons": [l for l, _ in hzs],
        "quote": {"current_price": current_price, "prev_close": prev_close,
                  "quote_time": quote_time,
                  "quote_time_source": ("HISTORICAL_QFQ_CUTOFF" if historical_as_of else
                                        ("eastmoney_f86" if quote_time else "UNKNOWN")),
                  "price_class": ("HISTORICAL_QFQ_CLOSE" if historical_as_of else
                                  ("LATEST_MARKET_QUOTE" if quote_time else "UNKNOWN")),
                  "source": "qfq daily truncated at base_date" if historical_as_of else "eastmoney spot + qfq daily"},
        "cost": {**_cost_meta(cfg), "rates": cfg.to_dict()},
        "evidence": evidence,
        "overview": overview,
        "models": models,
        "horizons": horizons,
        "chart": {"history": history, "current_price": current_price,
                  "horizons": {k: {"target_date": v["target_date"], "close": (v.get("quantiles") or {}).get("close")}
                               for k, v in horizons.items()}},
        "model_reliability": reliability,
        "calc_trace": calc_trace,
    }
