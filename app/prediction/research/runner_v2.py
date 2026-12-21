"""Increment 16.1 — 研究编排 v2（RESEARCH / HISTORICAL_REPLAY）。

关键修正（相对 Increment 16）：
  - 预测/连续收益仍用 qfq；**成交用未复权原始 OHLC**（raw_data），两者用收益对齐、绝不混价；
  - 止盈/止损由**路径极值分位**（path_max_high / path_min_low）推导（statistical_mc_path），
    旧「终点 P10/P75」策略保留为 statistical_mc_heuristic_unvalidated；
  - 真实**组合权益曲线**（portfolio.py）：共享现金、整手、T+1、停牌、涨跌停、公司行为、每日 MTM；
  - 跨股票修正准确性（metrics_v2）；内容哈希数据快照（P1-5）。

Increment 16.1.1（本轮修正）
  - P0-01：raw 行情严格身份验证（raw_data.load_raw 返回 status）。**非 VERIFIED_RAW 不构建订单/不成交**。
  - P0-02：公司行为 fail-closed——CORPORATE_ACTIONS_UNVERIFIED 的股票**阻断成交模拟**（保留 qfq 准确性评价）。
  - P1-04：新增 MATCHED_ENTRY_HOLD 基准（复用 statistical_mc_path 入场候选，无止损止盈、持有到同 deadline），
          用于分别回答 A「入场过滤价值」(matched vs buy_and_hold) 与 B「止盈止损价值」(path vs matched)。
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict

import pandas as pd

from . import core, raw_data, portfolio, metrics_v2, store
from .execution import default_cfg, _rate_factors, R_MIN

STRATEGY_VERSION = "inc16_1_1_strat_v3"
SCHEMA = "inc16_1_1_research_v3"

# 本轮参与组合模拟/报告的全部策略（顺序即报告顺序）
ALL_STRATEGIES = ("statistical_mc_path", "MATCHED_ENTRY_HOLD",
                  "statistical_mc_heuristic_unvalidated", "buy_and_hold")


def _raw_verified(raw_q: dict) -> bool:
    """raw 行情是否已证明为未复权。优先用 status；无 status（旧调用/测试桩）回退 ok。"""
    st = raw_q.get("status")
    if st is not None:
        return st == raw_data.VERIFIED_RAW
    return bool(raw_q.get("ok"))


def _corp_verified(act_status: dict) -> bool:
    """公司行为是否已确认（成功且覆盖完整）。无 status 回退 ok。"""
    st = act_status.get("status")
    if st is not None:
        return st == raw_data.CORP_VERIFIED
    return bool(act_status.get("ok"))


def _content_hash(df, cols=("date", "open", "high", "low", "close", "volume")):
    use = [c for c in cols if c in df.columns]
    return hashlib.sha256(df[use].to_csv(index=False).encode()).hexdigest()[:16]


def _rawbydate(raw_df):
    return {str(pd.Timestamp(r["date"]))[:10]: r for _, r in raw_df.iterrows()}


def _mk_order(strat, s, entry_date, deadline_date, entry_open, tp, stop, entry_ok,
              pred_tp_prob=None, pred_sl_prob=None):
    return {"code": s["code"], "strategy": strat, "horizon": s["horizon"],
            "prediction_date": s["prediction_date"], "sample_id": s["sample_id"],
            "entry_date": entry_date, "deadline_date": deadline_date,
            "entry_open_raw": entry_open, "tp": tp, "stop": stop, "entry_ok": bool(entry_ok),
            "pred_tp_prob": pred_tp_prob, "pred_sl_prob": pred_sl_prob}


def _build_orders(s, d, n, rawbydate):
    """由单个 statistical_mc 样本构建 4 类策略订单：path / heuristic / buy_and_hold / matched_entry。"""
    t = s["t_index"]; h = s["horizon"]
    entry_idx = t + 1
    deadline_idx = max(t + h, t + 2)
    if deadline_idx >= n or entry_idx >= n:
        return []
    entry_date = str(d["date"].iloc[entry_idx])[:10]
    deadline_date = str(d["date"].iloc[deadline_idx])[:10]
    pred_date = s["prediction_date"]
    rb_pred = rawbydate.get(pred_date)
    rb_entry = rawbydate.get(entry_date)
    if rb_pred is None or rb_entry is None:
        return []                      # 原始行情缺失 → 该样本不可执行（不拿 qfq 冒充）
    cur_raw = float(rb_pred["close"]); cur_qfq = float(s["current_close"])
    entry_open = float(rb_entry["open"])
    tg = s["pred_targets"]; pf = s.get("pred_path_full")
    kb, ks = _rate_factors(default_cfg())
    # 入场过滤（策略A）：open ∈ [buy_low, max_buy]，用收益从 qfq 映射到 raw
    p10_ret = tg["close"]["p10"] / cur_qfq - 1.0
    p50_ret = tg["close"]["p50"] / cur_qfq - 1.0
    buy_low = cur_raw * (1 + p10_ret)
    max_buy = cur_raw * (1 + p50_ret) * (1 - ks) / (1 + R_MIN) / (1 + kb)
    entry_ok = (buy_low - 1e-9) <= entry_open <= (max_buy + 1e-9)

    orders = []
    # 1) path-based TP/SL（路径极值分位；预测触发概率由分位秩给出 ≈ 0.5）
    if pf:
        pmax_ret = pf["path_max_high"]["p50"] / cur_qfq - 1.0
        pmin_adv = 1.0 - pf["path_min_low"]["p50"] / cur_qfq
        tp = round(cur_raw * (1 + pmax_ret), 2); stop = round(cur_raw * (1 - pmin_adv), 2)
        orders.append(_mk_order("statistical_mc_path", s, entry_date, deadline_date, entry_open,
                                 tp, stop, entry_ok, pred_tp_prob=0.5, pred_sl_prob=0.5))
    # 2) heuristic：终点 P75 为止盈 / P10 为止损（旧逻辑，未经验证）
    tp_h = round(cur_raw * (1 + (tg["close"]["p75"] / cur_qfq - 1.0)), 2)
    stop_h = round(cur_raw * (1 - (1.0 - tg["close"]["p10"] / cur_qfq)), 2)
    orders.append(_mk_order("statistical_mc_heuristic_unvalidated", s, entry_date, deadline_date,
                             entry_open, tp_h, stop_h, entry_ok))
    # 3) buy_and_hold：总是入场、纯时间退出（被动基准；naive 退化为它）
    orders.append(_mk_order("buy_and_hold", s, entry_date, deadline_date, entry_open, None, None, True))
    # 4) MATCHED_ENTRY_HOLD（P1-04 匹配入场基准）：与 statistical_mc_path 完全相同的入场候选与过滤
    #    (entry_ok)、相同入场日/入场 open/资金/持仓上限/整手/成本/停牌涨跌停T+1/公司行为规则，
    #    但**无止损止盈**，持有到与 path 相同的 deadline。用于分离「入场过滤」与「止盈止损」价值。
    orders.append(_mk_order("MATCHED_ENTRY_HOLD", s, entry_date, deadline_date, entry_open,
                             None, None, entry_ok))
    return orders


def run_research_v2(codes, horizons=core.HORIZONS, mc_sims: int = 800, pred_n_dates: int = 120,
                    cash_scenarios=(10000, 30000, 50000), min_train: int | None = None,
                    max_positions: int = 5, write_db: bool = True, db_path: str | None = None,
                    progress=None) -> dict:
    run_id = core.new_run_id()
    cfg = default_cfg()
    all_samples = []
    dq = {}; skipped = []; snap_parts = []; snap_meta = {}
    raw_panel = {}; corp_actions = {}
    orders_by_sh = defaultdict(list)          # (strategy,horizon) -> orders
    algo_versions = set()

    for code in codes:
        dfq, q = core.load_history(code)
        if dfq is None or not getattr(q, "ok", False):
            dq[code] = {"qfq_ok": False, "reason": getattr(q, "reason", "?")}
            skipped.append({"code": code, "reason": getattr(q, "reason", "?")}); continue
        d = dfq.reset_index(drop=True); n = len(d)
        pred_start = max(0, n - 1 - int(pred_n_dates))
        samples = core.generate_samples(d, code, run_id, horizons=horizons,
                                        models=("statistical_mc", "naive"), mc_sims=mc_sims,
                                        min_train=min_train, pred_start=pred_start)
        all_samples.extend(samples)

        # ---- P0-01 raw 身份验证（非 VERIFIED_RAW 不入成交）----
        raw_df, raw_q = raw_data.load_raw(code)
        raw_verified = _raw_verified(raw_q)
        raw_status = raw_q.get("status")
        # ---- P0-02 公司行为 fail-closed（覆盖区间=raw 区间）----
        if raw_verified:
            acts, act_status = raw_data.load_corporate_actions(
                code, coverage_start=raw_q.get("date_min"), coverage_end=raw_q.get("date_max"))
        else:
            acts, act_status = [], {"status": raw_data.CORP_UNVERIFIED, "ok": False,
                                    "reason": "raw_not_verified", "n": 0}
        corp_verified = _corp_verified(act_status)

        qhash = _content_hash(dfq)
        rhash = _content_hash(raw_df) if raw_verified else "NA"
        dq[code] = {
            "qfq_ok": True, "qfq_rows": n, "qfq_src": getattr(q, "source", None),
            "qfq_adj": getattr(q, "adjust", None),
            "raw_ok": bool(raw_verified), "raw_status": raw_status,
            "raw_src": raw_q.get("source"), "raw_adj": raw_q.get("returned_adjust"),
            "raw_rows": raw_q.get("n"), "raw_verification_basis": raw_q.get("verification_basis"),
            "raw_reason": raw_q.get("reason"),
            "corp_ok": bool(corp_verified), "corp_status": act_status.get("status"),
            "corp_reason": act_status.get("reason"), "corp_actions": len(acts),
            "corp_source": act_status.get("source"), "corp_fetched_at": act_status.get("fetched_at"),
            "corp_content_hash": act_status.get("content_hash"),
            "corp_coverage_ok": act_status.get("coverage_ok"),
            "qfq_hash": qhash, "raw_hash": rhash}
        snap_meta[code] = dq[code]
        snap_parts.append(
            f"{code}:q={qhash}:r={rhash}:rs={raw_q.get('source')}:ra={raw_q.get('returned_adjust')}"
            f":n={n}:cn={len(acts)}:cs={act_status.get('status')}")
        if not raw_verified:
            skipped.append({"code": code, "reason": f"raw_{raw_status}:{raw_q.get('reason')}",
                            "stage": "execution"}); continue
        if not corp_verified:
            skipped.append({"code": code,
                            "reason": f"corporate_actions_unverified:{act_status.get('reason')}",
                            "stage": "execution"}); continue
        raw_panel[code] = raw_df
        corp_actions[code] = acts
        rbd = _rawbydate(raw_df)
        for s in samples:
            if not s.get("pred_targets") or s.get("model") != "statistical_mc":
                continue
            if s.get("algorithm_version"):
                algo_versions.add(s["algorithm_version"])
            for o in _build_orders(s, d, n, rbd):
                orders_by_sh[(o["strategy"], o["horizon"])].append(o)
        if progress:
            try: progress(code, n, len(samples))
            except Exception: pass

    # ---- 准确性 v2（qfq-based）----
    accuracy = metrics_v2.evaluate_accuracy_v2(all_samples)

    # ---- 组合模拟：strategy × horizon × cash ----
    portfolio_results = {}
    trigger_stats = {}
    trade_rows_for_db = []
    for (strat, h), orders in orders_by_sh.items():
        # 触发率统计（不受现金约束，按订单路径）
        trig = _trigger_stats(orders, portfolio.RawIndex(raw_panel), corp_actions, cfg)
        trigger_stats[f"{strat}|T+{h}"] = trig
        for cash in cash_scenarios:
            res = portfolio.simulate_portfolio(orders, raw_panel, corp_actions, cfg,
                                               initial_cash=float(cash), max_positions=max_positions)
            portfolio_results[f"{strat}|T+{h}|cash={int(cash)}"] = {
                "metrics": res["metrics"], "unfilled": res["unfilled"],
                "equity_curve": res["equity_curve"], "n_orders": len(orders),
            }
            if strat == "statistical_mc_path" and int(cash) == 30000:
                for t in res["trades"]:
                    trade_rows_for_db.append({**t, "algorithm_version": "", "tags": "RESEARCH,HISTORICAL_REPLAY",
                                              "cash_scenario": cash})

    snapshot_id = "snap_" + hashlib.sha256(
        ("|".join(sorted(snap_parts)) + "|algo:" + ",".join(sorted(algo_versions))
         + "|schema:" + SCHEMA).encode()).hexdigest()[:20]

    report = {
        "run_id": run_id, "created_at": time.time(), "schema_version": SCHEMA,
        "strategy_version": STRATEGY_VERSION, "cost_version": cfg.version,
        "algorithm_versions": sorted(algo_versions), "data_snapshot_id": snapshot_id,
        "universe": list(codes), "horizons": list(horizons),
        "mc_sims": mc_sims, "pred_n_dates": pred_n_dates, "cash_scenarios": list(cash_scenarios),
        "max_positions": max_positions, "strategies": list(ALL_STRATEGIES),
        "data_quality": dq, "snapshot_meta": snap_meta, "skipped": skipped,
        "n_samples": len(all_samples), "accuracy_v2": accuracy,
        "portfolio": portfolio_results, "trigger_stats": trigger_stats,
        "isolation": {"tags": [core.RESEARCH_TAG, core.HISTORICAL_REPLAY_TAG],
                      "writes_production": False, "strict_production": False, "oos_eligible": False,
                      "note": "研究样本，禁止计入正式 OOS/ELIGIBLE/STRICT_PRODUCTION"},
    }
    report["summary"] = build_summary_v2(report)

    if write_db:
        con = store.connect(db_path)
        meta = {"run_id": run_id, "schema_version": SCHEMA, "strategy_version": STRATEGY_VERSION,
                "algorithm_versions": sorted(algo_versions), "data_snapshot_id": snapshot_id,
                "cost_version": cfg.version, "universe": list(codes), "horizons": list(horizons),
                "models": list(ALL_STRATEGIES),
                "mc_sims": mc_sims, "summary": report["summary"], "status": "done"}
        store.save_run(con, meta, trade_rows_for_db)
        con.close()
    return report


def _trigger_stats(orders, idx, corp_actions, cfg):
    """按订单路径统计：TP/SL/时间退出频率、实际触发率 vs 预测触发概率、平均成交、时间退出收益。"""
    n = 0; tp = 0; sl = 0; time = 0; nofill = 0
    blocked_limitdown = 0; blocked_suspension = 0; delayed_fills = 0
    pred_tp = []; gross_rets = []
    for o in orders:
        if not o.get("entry_ok"):
            continue
        r = portfolio.resolve_order_exit(o, idx, corp_actions, cfg)
        if r.get("status") != "FILLED":
            nofill += 1; continue
        n += 1
        er = r["exit_reason"]
        if er == "TP": tp += 1
        elif er == "SL": sl += 1
        else: time += 1
        if r.get("blocked_reason") == "LIMITDOWN":
            blocked_limitdown += 1
        if r.get("blocked_reason") == "SUSPENSION":
            blocked_suspension += 1
        if r.get("delay_days", 0) > 0:
            delayed_fills += 1
        if o.get("pred_tp_prob") is not None:
            pred_tp.append(o["pred_tp_prob"])
        gross_rets.append(r.get("gross_return", 0.0))
    denom = n if n else 1
    import numpy as np
    return {"n_filled": n, "n_unfilled": nofill,
            "actual_tp_rate": round(tp / denom, 4), "actual_sl_rate": round(sl / denom, 4),
            "actual_time_rate": round(time / denom, 4),
            "blocked_limitdown": blocked_limitdown, "blocked_suspension": blocked_suspension,
            "delayed_stop_fills": delayed_fills,
            "pred_tp_prob_mean": round(float(np.mean(pred_tp)), 4) if pred_tp else None,
            "avg_gross_return": round(float(np.mean(gross_rets)), 6) if gross_rets else None}


def build_summary_v2(report: dict) -> dict:
    port = report["portfolio"]; acc = report["accuracy_v2"]; H = report["horizons"]
    strats = ("statistical_mc_path", "MATCHED_ENTRY_HOLD",
              "statistical_mc_heuristic_unvalidated", "buy_and_hold")
    out = {"q1_positive_after_path_fix": {}, "q2_raw_vs_qfq": {}, "q3_max_drawdown": {},
           "q4_cash_constraint": {}, "q5_mc_vs_naive": {}, "q6_ml_ready": {},
           "qA_entry_filter_value": {}, "qB_stoploss_value": {}}
    for h in H:
        for strat in strats:
            m = port.get(f"{strat}|T+{h}|cash=30000", {}).get("metrics", {})
            out["q1_positive_after_path_fix"][f"{strat}|T+{h}"] = {
                "cumulative_return": m.get("cumulative_return"), "n_trades": m.get("n_trades"),
                "positive": (m.get("cumulative_return") is not None and m.get("cumulative_return") > 0)}
        # Q3 真实组合最大回撤（path, 各资金）
        for cash in report["cash_scenarios"]:
            mm = port.get(f"statistical_mc_path|T+{h}|cash={int(cash)}", {}).get("metrics", {})
            out["q3_max_drawdown"][f"T+{h}|cash={int(cash)}"] = {
                "max_drawdown": mm.get("max_drawdown"), "max_drawdown_pct": mm.get("max_drawdown_pct"),
                "max_drawdown_duration_days": mm.get("max_drawdown_duration_days"),
                "cumulative_return": mm.get("cumulative_return"), "n_trades": mm.get("n_trades")}
        # Q4 资金约束运行情况（cash=10000，多股票同时信号）
        m10 = port.get(f"statistical_mc_path|T+{h}|cash=10000", {})
        out["q4_cash_constraint"][f"T+{h}"] = {
            "n_orders": m10.get("n_orders"), "n_trades": m10.get("metrics", {}).get("n_trades"),
            "unfilled": m10.get("unfilled"), "capital_utilization": m10.get("metrics", {}).get("capital_utilization")}
        # Q5 跨股票口径：mc vs naive
        mc = acc.get(f"statistical_mc|T+{h}", {}); nv = acc.get(f"naive|T+{h}", {})
        out["q5_mc_vs_naive"][f"T+{h}"] = {
            "mc_ew_mae": mc.get("stock_equal_weight_mae"), "naive_ew_mae": nv.get("stock_equal_weight_mae"),
            "mc_ew_dir": mc.get("stock_equal_weight_direction"), "naive_ew_dir": nv.get("stock_equal_weight_direction"),
            "mc_cov80": mc.get("coverage80"), "naive_cov80": nv.get("coverage80"),
            "mc_ew_mape": mc.get("stock_equal_weight_mape"), "naive_ew_mape": nv.get("stock_equal_weight_mape"),
            "mc_lower_mae": (mc.get("stock_equal_weight_mae") is not None and nv.get("stock_equal_weight_mae") is not None
                             and mc.get("stock_equal_weight_mae") < nv.get("stock_equal_weight_mae"))}
        # ---- Q-A 入场过滤价值 = MATCHED_ENTRY_HOLD vs buy_and_hold（都持有到 deadline）----
        mh = port.get(f"MATCHED_ENTRY_HOLD|T+{h}|cash=30000", {}).get("metrics", {})
        bh = port.get(f"buy_and_hold|T+{h}|cash=30000", {}).get("metrics", {})
        out["qA_entry_filter_value"][f"T+{h}"] = {
            "matched_entry_return": mh.get("cumulative_return"),
            "buy_and_hold_return": bh.get("cumulative_return"),
            "matched_minus_bh": (None if (mh.get("cumulative_return") is None or bh.get("cumulative_return") is None)
                                 else round(mh.get("cumulative_return") - bh.get("cumulative_return"), 6)),
            "n_matched": mh.get("n_trades"), "n_bh": bh.get("n_trades"),
            "note": "两者都持有到 deadline，差异=入场过滤(预测区间)价值（同资金/成本/约束）"}
        # ---- Q-B 止盈止损价值 = statistical_mc_path vs MATCHED_ENTRY_HOLD（同入场）----
        mp = port.get(f"statistical_mc_path|T+{h}|cash=30000", {}).get("metrics", {})
        out["qB_stoploss_value"][f"T+{h}"] = {
            "path_return": mp.get("cumulative_return"),
            "matched_entry_return": mh.get("cumulative_return"),
            "path_minus_matched": (None if (mp.get("cumulative_return") is None or mh.get("cumulative_return") is None)
                                   else round(mp.get("cumulative_return") - mh.get("cumulative_return"), 6)),
            "n_path": mp.get("n_trades"), "n_matched": mh.get("n_trades"),
            "note": "相同入场，差异=止盈止损 vs 简单持有价值"}
    # Q6 ML 就绪度
    n_ok = sum(1 for v in report["data_quality"].values() if v.get("raw_ok"))
    n_tot = len(report["universe"])
    out["q6_ml_ready"] = {
        "n_stocks_qfq": n_tot, "n_stocks_raw_executable": n_ok,
        "n_samples": report["n_samples"],
        "verdict": ("NOT_READY" if n_ok < 10 else "PRELIMINARY_ONLY"),
        "note": "研究可信度已修正，但样本/区间/股票数有限、方向准确率<50%、策略未稳定跑赢被动；"
                "可作为 ML 公平对比的基础，但结论仍属初步，需扩池扩历史并严格 OOS 选参。",
    }
    return out
