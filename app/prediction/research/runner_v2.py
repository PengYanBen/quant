"""Increment 16 — 研究编排 v2（RESEARCH / HISTORICAL_REPLAY）。

预测/连续收益用 qfq；成交用未复权原始 OHLC；路径止盈止损；真实组合权益曲线；跨股票修正评价。

Increment 16.1.2（本轮修正）
  - P0-03：区分「预测周期」与「从实际买入起算的持有周期」；逐单记录 预测标签日/最早成交日/最早退出日/deadline；
    T+1（预测目标 t+1 == 入场日、无法 t+1 卖出）明确标 `prediction_comparability=NOT_DIRECTLY_COMPARABLE`，
    不冒充 T+1 预测收益；T+3/T+5 退出于预测目标日 t+h（持有自成交日 h-1 交易日），报告中说明口径。
  - P1-04：新增**配对单笔评价**（paired，同入场/股数/成本，不重分配资金）+ **组合策略评价**（组合整体，含再投资），分别展示。
  - P1-05：`buy_and_hold` 更名为 `rolling_unconditional_hold`（滚动无条件持有）；新增**真正被动买入持有** `passive_buy_and_hold`
    （研究起点等权建仓、持有至期末、真实成本与公司行为），报告分列。
  - P1-06：snapshot_id 纳入**公司行为内容哈希**；交易明细 `algorithm_version`/model/strategy_version/cost_version/snapshot 正确落库（不再空串）。
  - P1-07：汇总 q5 使用**股票等权** coverage/width/pinball 口径（池化另列）。
  - §九：取消 `pred_tp_prob=0.5` 冒充校准概率，改为 `UNVALIDATED`（路径 P50 极值≠成交概率）。
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from . import core, raw_data, portfolio, metrics_v2, store
from .execution import default_cfg, _rate_factors, R_MIN, size_by_cash

STRATEGY_VERSION = "inc16_1_2_strat_v4"
SCHEMA = "inc16_1_2_research_v4"

# 参与组合模拟/报告的四类"策略"（顺序即报告顺序）
ALL_STRATEGIES = ("statistical_mc_path", "MATCHED_ENTRY_HOLD",
                  "statistical_mc_heuristic_unvalidated", "rolling_unconditional_hold")
PASSIVE_STRATEGY = "passive_buy_and_hold"   # 独立被动基准（非逐样本）
PAIR_NOTIONAL = 10000.0                       # 配对单笔评价的固定每笔名义资金


def _raw_verified(raw_q: dict) -> bool:
    st = raw_q.get("status")
    if st is not None:
        return st == raw_data.VERIFIED_RAW
    return bool(raw_q.get("ok"))


def _corp_verified(act_status: dict) -> bool:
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
              pred_tp_prob=None, pred_sl_prob=None, prob_status=None,
              prediction_label_date=None, earliest_exit_date=None, prediction_comparability=None,
              algorithm_version=""):
    return {"code": s["code"], "strategy": strat, "horizon": s["horizon"],
            "prediction_date": s["prediction_date"], "sample_id": s["sample_id"],
            "entry_date": entry_date, "deadline_date": deadline_date,
            "entry_open_raw": entry_open, "tp": tp, "stop": stop, "entry_ok": bool(entry_ok),
            "pred_tp_prob": pred_tp_prob, "pred_sl_prob": pred_sl_prob, "prob_status": prob_status,
            "prediction_label_date": prediction_label_date,
            "earliest_fill_date": entry_date, "earliest_exit_date": earliest_exit_date,
            "prediction_comparability": prediction_comparability,
            "algorithm_version": algorithm_version}


def _build_orders(s, d, n, rawbydate):
    """由单个 statistical_mc 样本构建 4 类策略订单（P0-03 逐单记录日期关系）。"""
    t = s["t_index"]; h = s["horizon"]
    entry_idx = t + 1
    deadline_idx = max(t + h, t + 2)      # 退出于 max(t+h,t+2)；T+1 因当天不可卖顺延至 t+2
    if deadline_idx >= n or entry_idx >= n:
        return []
    entry_date = str(d["date"].iloc[entry_idx])[:10]
    deadline_date = str(d["date"].iloc[deadline_idx])[:10]
    pred_label_date = s.get("label_date") or (str(d["date"].iloc[t + h])[:10] if t + h < n else None)
    earliest_exit_date = str(d["date"].iloc[entry_idx + 1])[:10] if entry_idx + 1 < n else None
    # 预测目标日 vs 计划退出日：h>=2 时 deadline==t+h==预测目标日（对齐）；h==1 时目标日=入场日(t+1)不可卖→退出顺延 t+2
    comparability = ("EXIT_AT_PREDICTION_TARGET" if pred_label_date == deadline_date
                     else "NOT_DIRECTLY_COMPARABLE")
    algo = s.get("algorithm_version") or ""
    pred_date = s["prediction_date"]
    rb_pred = rawbydate.get(pred_date)
    rb_entry = rawbydate.get(entry_date)
    if rb_pred is None or rb_entry is None:
        return []
    cur_raw = float(rb_pred["close"]); cur_qfq = float(s["current_close"])
    entry_open = float(rb_entry["open"])
    tg = s["pred_targets"]; pf = s.get("pred_path_full")
    kb, ks = _rate_factors(default_cfg())
    p10_ret = tg["close"]["p10"] / cur_qfq - 1.0
    p50_ret = tg["close"]["p50"] / cur_qfq - 1.0
    buy_low = cur_raw * (1 + p10_ret)
    max_buy = cur_raw * (1 + p50_ret) * (1 - ks) / (1 + R_MIN) / (1 + kb)
    entry_ok = (buy_low - 1e-9) <= entry_open <= (max_buy + 1e-9)

    common = dict(prediction_label_date=pred_label_date, earliest_exit_date=earliest_exit_date,
                  prediction_comparability=comparability, algorithm_version=algo)
    orders = []
    if pf:
        pmax_ret = pf["path_max_high"]["p50"] / cur_qfq - 1.0
        pmin_adv = 1.0 - pf["path_min_low"]["p50"] / cur_qfq
        tp = round(cur_raw * (1 + pmax_ret), 2); stop = round(cur_raw * (1 - pmin_adv), 2)
        orders.append(_mk_order("statistical_mc_path", s, entry_date, deadline_date, entry_open,
                                 tp, stop, entry_ok, pred_tp_prob=None, pred_sl_prob=None,
                                 prob_status="UNVALIDATED_P50_PATH_EXTREME", **common))
    tp_h = round(cur_raw * (1 + (tg["close"]["p75"] / cur_qfq - 1.0)), 2)
    stop_h = round(cur_raw * (1 - (1.0 - tg["close"]["p10"] / cur_qfq)), 2)
    orders.append(_mk_order("statistical_mc_heuristic_unvalidated", s, entry_date, deadline_date,
                             entry_open, tp_h, stop_h, entry_ok, **common))
    # 滚动无条件持有（原 buy_and_hold）：总是入场、纯时间退出
    orders.append(_mk_order("rolling_unconditional_hold", s, entry_date, deadline_date, entry_open,
                             None, None, True, **common))
    # 匹配入场持有：与 path 相同入场过滤，无止损止盈
    orders.append(_mk_order("MATCHED_ENTRY_HOLD", s, entry_date, deadline_date, entry_open,
                             None, None, entry_ok, **common))
    return orders


def _passive_buy_and_hold(raw_panel, corp_actions, cfg, initial_cash, buy_date, end_date):
    """真正被动买入持有：研究起点等权建仓全部可执行股票，持有至期末，真实成本+公司行为+MTM。"""
    orders = []
    for code, df in raw_panel.items():
        rb = _rawbydate(df).get(buy_date)
        if rb is None:
            continue
        orders.append({"code": code, "strategy": PASSIVE_STRATEGY, "horizon": 0,
                       "prediction_date": buy_date, "sample_id": f"passive_{code}",
                       "entry_date": buy_date, "deadline_date": end_date,
                       "entry_open_raw": float(rb["open"]), "tp": None, "stop": None,
                       "entry_ok": True, "algorithm_version": "passive_v1"})
    # P0-01：被动基准使用严格等权资金分配（专属模式，不改变其他策略行为）
    res = portfolio.simulate_portfolio(orders, raw_panel, corp_actions, cfg,
                                       initial_cash=float(initial_cash), max_positions=max(1, len(raw_panel)),
                                       allocation_mode="equal_weight_strict",
                                       equal_weight_targets=len({o["code"] for o in orders}))
    return res


def _paired_trade_eval(path_orders, matched_orders, idx, corp_actions, cfg, notional=PAIR_NOTIONAL):
    """配对单笔评价：相同入场/股数/成本，比较「路径止盈止损退出」vs「持有到目标日退出」。

    不重分配资金；仅计入双方都实际成交的样本（**两边样本数必然一致**）。
    """
    by_sid_m = {o["sample_id"]: o for o in matched_orders if o.get("entry_ok")}
    pairs = []
    for po in path_orders:
        if not po.get("entry_ok"):
            continue
        mo = by_sid_m.get(po["sample_id"])
        if mo is None:
            continue
        entry = float(po["entry_open_raw"])
        shares = size_by_cash(notional, entry, cfg)
        if shares <= 0:
            continue
        buy = float(F_buy(shares, entry, cfg))
        # P0-02：由成交模拟按公司行为返回调整后实际卖出股数（送股/转股后取整），配对不再用原始 shares
        rp = portfolio.resolve_order_exit(po, idx, corp_actions, cfg, shares=shares)
        rm = portfolio.resolve_order_exit(mo, idx, corp_actions, cfg, shares=shares)
        if rp.get("status") != "FILLED" or rm.get("status") != "FILLED":
            continue    # 配对数量一致：仅计双方都 FILLED
        ex_p = rp.get("exit_shares")
        ex_m = rm.get("exit_shares")
        if ex_p is None:
            ex_p = int(round(shares * float(rp.get("corp_mult", 1.0))))
        if ex_m is None:
            ex_m = int(round(shares * float(rm.get("corp_mult", 1.0))))
        sp = float(F_sell(ex_p, rp["exit_price"], cfg))
        sm = float(F_sell(ex_m, rm["exit_price"], cfg))
        # 现金分红按原始持股数（dividend_per_share 已含各除权日按当时股数累计的每股税后分红）
        divp = rp.get("dividend_per_share", 0.0) * shares
        divm = rm.get("dividend_per_share", 0.0) * shares
        nr_p = (sp - buy + divp) / buy
        nr_m = (sm - buy + divm) / buy
        pairs.append({"sample_id": po["sample_id"], "entry": entry, "shares": shares,
                      "exit_shares_path": int(ex_p), "exit_shares_hold": int(ex_m),
                      "corp_mult_path": rp.get("corp_mult"), "corp_mult_hold": rm.get("corp_mult"),
                      "path_net_return": nr_p, "hold_net_return": nr_m, "diff": nr_p - nr_m,
                      "path_exit_reason": rp["exit_reason"], "path_hold_days": rp["hold_days"],
                      "hold_hold_days": rm["hold_days"]})
    if not pairs:
        return {"n_pairs": 0, "status": "INSUFFICIENT",
                "note": "无双方均成交的可配对样本"}
    n = len(pairs)
    nrp = [p["path_net_return"] for p in pairs]; nrm = [p["hold_net_return"] for p in pairs]
    dp = [p["diff"] for p in pairs]
    def _wr(xs):
        return round(float(np.mean([1.0 if x > 0 else 0.0 for x in xs])), 4)
    return {"n_pairs": n, "status": "OK",
            "mean_path_net_return": round(float(np.mean(nrp)), 6),
            "mean_hold_net_return": round(float(np.mean(nrm)), 6),
            "mean_diff_path_minus_hold": round(float(np.mean(dp)), 6),
            "win_rate_path": _wr(nrp), "win_rate_hold": _wr(nrm), "win_rate_change": round(_wr(nrp) - _wr(nrm), 4),
            "max_loss_path": round(float(min(nrp)), 6), "max_loss_hold": round(float(min(nrm)), 6),
            "mean_path_hold_days": round(float(np.mean([p["path_hold_days"] for p in pairs])), 2),
            "mean_hold_hold_days": round(float(np.mean([p["hold_hold_days"] for p in pairs])), 2),
            "note": "配对评价：相同入场价/股数/入场成本，不因提前退出重分配资金；仅计双方都成交样本（数量一致）"}


def F_buy(shares, price, cfg):
    from app.prediction.decision import formulas as _F
    return _F.order_buy_cost(shares, price, cfg)["total_cost"]


def F_sell(shares, price, cfg):
    from app.prediction.decision import formulas as _F
    return _F.order_sell_proceeds(shares, price, cfg)["net_proceeds"]


def run_research_v2(codes, horizons=core.HORIZONS, mc_sims: int = 800, pred_n_dates: int = 120,
                    cash_scenarios=(10000, 30000, 50000), min_train: int | None = None,
                    max_positions: int = 5, write_db: bool = True, db_path: str | None = None,
                    progress=None) -> dict:
    run_id = core.new_run_id()
    cfg = default_cfg()
    all_samples = []
    dq = {}; skipped = []; snap_parts = []; snap_meta = {}
    raw_panel = {}; corp_actions = {}
    orders_by_sh = defaultdict(list)
    algo_versions = set()
    algo_version_by_code = {}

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

        raw_df, raw_q = raw_data.load_raw(code)
        raw_verified = _raw_verified(raw_q)
        raw_status = raw_q.get("status")
        if raw_verified:
            acts, act_status = raw_data.load_corporate_actions(
                code, coverage_start=raw_q.get("date_min"), coverage_end=raw_q.get("date_max"))
        else:
            acts, act_status = [], {"status": raw_data.CORP_UNVERIFIED, "ok": False, "reason": "raw_not_verified", "n": 0}
        corp_verified = _corp_verified(act_status)

        qhash = _content_hash(dfq)
        rhash = _content_hash(raw_df) if raw_verified else "NA"
        corp_hash = act_status.get("content_hash") or "NA"
        dq[code] = {
            "qfq_ok": True, "qfq_rows": n, "qfq_src": getattr(q, "source", None), "qfq_adj": getattr(q, "adjust", None),
            "raw_ok": bool(raw_verified), "raw_status": raw_status, "raw_src": raw_q.get("source"),
            "raw_adj": raw_q.get("returned_adjust"), "raw_rows": raw_q.get("n"),
            "raw_verification_basis": raw_q.get("verification_basis"), "raw_reason": raw_q.get("reason"),
            "corp_ok": bool(corp_verified), "corp_status": act_status.get("status"),
            "corp_reason": act_status.get("reason"), "corp_actions": len(acts),
            "corp_source": act_status.get("source"), "corp_fetched_at": act_status.get("fetched_at"),
            "corp_content_hash": corp_hash, "corp_coverage_ok": act_status.get("coverage_ok"),
            "qfq_hash": qhash, "raw_hash": rhash}
        snap_meta[code] = dq[code]
        # P1-06：snapshot 指纹纳入公司行为内容哈希（数量相同但内容不同 → 改号）
        snap_parts.append(
            f"{code}:q={qhash}:r={rhash}:rs={raw_q.get('source')}:ra={raw_q.get('returned_adjust')}"
            f":n={n}:cn={len(acts)}:cs={act_status.get('status')}:ch={corp_hash}")
        if not raw_verified:
            skipped.append({"code": code, "reason": f"raw_{raw_status}:{raw_q.get('reason')}", "stage": "execution"}); continue
        if not corp_verified:
            skipped.append({"code": code, "reason": f"corporate_actions_unverified:{act_status.get('reason')}", "stage": "execution"}); continue
        raw_panel[code] = raw_df
        corp_actions[code] = acts
        rbd = _rawbydate(raw_df)
        for s in samples:
            if not s.get("pred_targets") or s.get("model") != "statistical_mc":
                continue
            if s.get("algorithm_version"):
                algo_versions.add(s["algorithm_version"])
                algo_version_by_code[code] = s["algorithm_version"]
            for o in _build_orders(s, d, n, rbd):
                orders_by_sh[(o["strategy"], o["horizon"])].append(o)
        if progress:
            try: progress(code, n, len(samples))
            except Exception: pass

    # ---- 快照 ID（含公司行为内容哈希；在写库/组合模拟前确定）----
    snapshot_id = "snap_" + hashlib.sha256(
        ("|".join(sorted(snap_parts)) + "|algo:" + ",".join(sorted(algo_versions))
         + "|schema:" + SCHEMA).encode()).hexdigest()[:20]

    accuracy = metrics_v2.evaluate_accuracy_v2(all_samples)

    idx = portfolio.RawIndex(raw_panel)
    portfolio_results = {}; trigger_stats = {}; trade_rows_for_db = []
    paired_eval = {}
    for (strat, h), orders in orders_by_sh.items():
        trig = _trigger_stats(orders, idx, corp_actions, cfg)
        trigger_stats[f"{strat}|T+{h}"] = trig
        for cash in cash_scenarios:
            res = portfolio.simulate_portfolio(orders, raw_panel, corp_actions, cfg,
                                               initial_cash=float(cash), max_positions=max_positions)
            portfolio_results[f"{strat}|T+{h}|cash={int(cash)}"] = {
                "metrics": res["metrics"], "unfilled": res["unfilled"],
                "equity_curve": res["equity_curve"], "open_positions": res.get("open_positions", []),
                "n_orders": len(orders),
            }
            if strat == "statistical_mc_path" and int(cash) == 30000:
                for t in res["trades"]:
                    trade_rows_for_db.append({**t,
                        "model": "statistical_mc",
                        "algorithm_version": t.get("entry_algorithm_version") or algo_version_by_code.get(t["code"], ""),
                        "strategy_version": STRATEGY_VERSION, "cost_version": cfg.version,
                        "data_snapshot_id": snapshot_id,
                        "tags": "RESEARCH,HISTORICAL_REPLAY", "cash_scenario": cash})

    # ---- P1-04 配对单笔评价（每 horizon：path vs 持有到目标日）----
    for h in horizons:
        po = orders_by_sh.get(("statistical_mc_path", h), [])
        mo = orders_by_sh.get(("MATCHED_ENTRY_HOLD", h), [])
        paired_eval[f"T+{h}"] = _paired_trade_eval(po, mo, idx, corp_actions, cfg)

    # ---- P1-05 真正被动买入持有基准（独立于逐样本策略）----
    passive_benchmark = {}
    all_orders = [o for lst in orders_by_sh.values() for o in lst]
    if all_orders and raw_panel:
        buy_date = min(o["entry_date"] for o in all_orders)
        end_date = max(o["deadline_date"] for o in all_orders)
        for cash in cash_scenarios:
            pres = _passive_buy_and_hold(raw_panel, corp_actions, cfg, float(cash), buy_date, end_date)
            passive_benchmark[f"cash={int(cash)}"] = {
                "metrics": pres["metrics"], "allocation": pres.get("allocation"),
                "buy_date": buy_date, "end_date": end_date,
                "n_universe": len(raw_panel), "cash_scenario": cash,
                "note": "真正被动：研究起点等权建仓全部可执行股票，持有至期末；真实成本+公司行为+MTM"}

    report = {
        "run_id": run_id, "created_at": time.time(), "schema_version": SCHEMA,
        "strategy_version": STRATEGY_VERSION, "cost_version": cfg.version,
        "algorithm_versions": sorted(algo_versions), "data_snapshot_id": snapshot_id,
        "universe": list(codes), "horizons": list(horizons),
        "mc_sims": mc_sims, "pred_n_dates": pred_n_dates, "cash_scenarios": list(cash_scenarios),
        "max_positions": max_positions, "strategies": list(ALL_STRATEGIES) + [PASSIVE_STRATEGY],
        "strategy_definitions": {
            "statistical_mc_path": "模型择时：预测区间入场过滤 + 路径极值分位止盈止损；退出于 max(t+h,t+2)",
            "MATCHED_ENTRY_HOLD": "匹配入场持有：与 path 相同入场过滤，无止损止盈，持有到 deadline",
            "statistical_mc_heuristic_unvalidated": "终点 P10/P75 启发式止盈止损（未验证）",
            "rolling_unconditional_hold": "滚动无条件持有：每个样本无条件入场、纯时间退出（原 buy_and_hold 更名）",
            "passive_buy_and_hold": "真正被动买入持有：研究起点等权建仓全部可执行股票，持有至期末",
        },
        "time_semantics": {
            "prediction_label_date": "预测目标日 t+h（准确性评价用）",
            "entry_date": "实际成交日 t+1（次日开盘）",
            "earliest_exit_date": "T+1 最早可卖日 = 成交日次一交易日",
            "deadline_date": "计划退出日 = max(t+h, t+2)",
            "T+1_note": "T+1：预测目标日 t+1 == 入场日，当日不可卖 → 退出顺延 t+2；标记 NOT_DIRECTLY_COMPARABLE（不冒充 T+1 预测收益）",
            "T+3/T+5_note": "退出于预测目标日 t+h（自成交日 t+1 起持有 h-1 交易日）；与预测窗口差 1 日（执行滞后），报告已标注",
        },
        "data_quality": dq, "snapshot_meta": snap_meta, "skipped": skipped,
        "n_samples": len(all_samples), "accuracy_v2": accuracy,
        "portfolio": portfolio_results, "trigger_stats": trigger_stats,
        "paired_eval": paired_eval, "passive_benchmark": passive_benchmark,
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
                "models": list(ALL_STRATEGIES) + [PASSIVE_STRATEGY],
                "mc_sims": mc_sims, "summary": report["summary"], "status": "done"}
        store.save_run(con, meta, trade_rows_for_db)
        con.close()
    return report


def _trigger_stats(orders, idx, corp_actions, cfg):
    n = 0; tp = 0; sl = 0; time = 0; nofill = 0; open_end = 0
    blocked_limitdown = 0; blocked_suspension = 0; delayed_fills = 0
    pred_tp = []; gross_rets = []
    for o in orders:
        if not o.get("entry_ok"):
            continue
        r = portfolio.resolve_order_exit(o, idx, corp_actions, cfg)
        if r.get("status") == "OPEN_AT_END":
            open_end += 1; continue
        if r.get("status") != "FILLED":
            nofill += 1; continue
        n += 1
        er = r["exit_reason"]
        if er == "TP": tp += 1
        elif er == "SL": sl += 1
        else: time += 1
        if r.get("blocked_reason") == "LIMITDOWN": blocked_limitdown += 1
        if r.get("blocked_reason") == "SUSPENSION": blocked_suspension += 1
        if r.get("delay_days", 0) > 0: delayed_fills += 1
        if o.get("pred_tp_prob") is not None: pred_tp.append(o["pred_tp_prob"])
        gross_rets.append(r.get("gross_return", 0.0))
    denom = n if n else 1
    return {"n_filled": n, "n_unfilled": nofill, "n_open_at_end": open_end,
            "actual_tp_rate": round(tp / denom, 4), "actual_sl_rate": round(sl / denom, 4),
            "actual_time_rate": round(time / denom, 4),
            "blocked_limitdown": blocked_limitdown, "blocked_suspension": blocked_suspension,
            "delayed_stop_fills": delayed_fills,
            "pred_tp_prob_mean": (round(float(np.mean(pred_tp)), 4) if pred_tp else None),
            "pred_tp_prob_status": ("UNVALIDATED" if not pred_tp else "see_mean"),
            "avg_gross_return": round(float(np.mean(gross_rets)), 6) if gross_rets else None}


def build_summary_v2(report: dict) -> dict:
    port = report["portfolio"]; acc = report["accuracy_v2"]; H = report["horizons"]
    strats = list(ALL_STRATEGIES)
    out = {"q1_strategy_returns": {}, "q3_max_drawdown": {}, "q4_cash_constraint": {},
           "q5_mc_vs_naive": {}, "q6_ml_ready": {}, "qA_entry_filter_value": {},
           "qB_stoploss_value_portfolio": {}, "qPaired_stoploss_single_trade": {},
           "qPassive_buy_hold": {}}
    for h in H:
        for strat in strats:
            m = port.get(f"{strat}|T+{h}|cash=30000", {}).get("metrics", {})
            out["q1_strategy_returns"][f"{strat}|T+{h}"] = {
                "cumulative_return": m.get("cumulative_return"), "n_trades": m.get("n_trades"),
                "n_open_at_end": m.get("n_open_at_end"),
                "positive": (m.get("cumulative_return") is not None and m.get("cumulative_return") > 0)}
        for cash in report["cash_scenarios"]:
            mm = port.get(f"statistical_mc_path|T+{h}|cash={int(cash)}", {}).get("metrics", {})
            out["q3_max_drawdown"][f"T+{h}|cash={int(cash)}"] = {
                "max_drawdown": mm.get("max_drawdown"), "max_drawdown_pct": mm.get("max_drawdown_pct"),
                "max_drawdown_duration_days": mm.get("max_drawdown_duration_days"),
                "cumulative_return": mm.get("cumulative_return"), "n_trades": mm.get("n_trades"),
                "n_open_at_end": mm.get("n_open_at_end")}
        m10 = port.get(f"statistical_mc_path|T+{h}|cash=10000", {})
        out["q4_cash_constraint"][f"T+{h}"] = {
            "n_orders": m10.get("n_orders"), "n_trades": m10.get("metrics", {}).get("n_trades"),
            "unfilled": m10.get("unfilled"), "capital_utilization": m10.get("metrics", {}).get("capital_utilization")}
        # P1-07：q5 使用**股票等权**口径（池化另列）
        mc = acc.get(f"statistical_mc|T+{h}", {}); nv = acc.get(f"naive|T+{h}", {})
        out["q5_mc_vs_naive"][f"T+{h}"] = {
            "mc_ew_mae": mc.get("stock_equal_weight_mae"), "naive_ew_mae": nv.get("stock_equal_weight_mae"),
            "mc_ew_nmae": mc.get("stock_equal_weight_nmae"), "naive_ew_nmae": nv.get("stock_equal_weight_nmae"),
            "mc_ew_mape": mc.get("stock_equal_weight_mape"), "naive_ew_mape": nv.get("stock_equal_weight_mape"),
            "mc_ew_dir": mc.get("stock_equal_weight_direction"), "naive_ew_dir": nv.get("stock_equal_weight_direction"),
            "mc_ew_cov80": mc.get("stock_equal_weight_coverage80"), "naive_ew_cov80": nv.get("stock_equal_weight_coverage80"),
            "mc_ew_cov50": mc.get("stock_equal_weight_coverage50"), "naive_ew_cov50": nv.get("stock_equal_weight_coverage50"),
            "mc_ew_width80": mc.get("stock_equal_weight_width80"), "naive_ew_width80": nv.get("stock_equal_weight_width80"),
            "mc_ew_relwidth80": mc.get("stock_equal_weight_relwidth80"), "naive_ew_relwidth80": nv.get("stock_equal_weight_relwidth80"),
            "mc_ew_pinball": mc.get("stock_equal_weight_pinball"), "naive_ew_pinball": nv.get("stock_equal_weight_pinball"),
            "mc_pooled_cov80": mc.get("coverage80"), "naive_pooled_cov80": nv.get("coverage80"),
            "mc_lower_mae": (mc.get("stock_equal_weight_mae") is not None and nv.get("stock_equal_weight_mae") is not None
                             and mc.get("stock_equal_weight_mae") < nv.get("stock_equal_weight_mae")),
            "metric_basis": "stock_equal_weight (pooled coverage80 shown separately)"}
        # Q-A 入场过滤价值 = MATCHED_ENTRY_HOLD vs rolling_unconditional_hold（都持有到 deadline）
        mh = port.get(f"MATCHED_ENTRY_HOLD|T+{h}|cash=30000", {}).get("metrics", {})
        rh = port.get(f"rolling_unconditional_hold|T+{h}|cash=30000", {}).get("metrics", {})
        out["qA_entry_filter_value"][f"T+{h}"] = {
            "matched_entry_return": mh.get("cumulative_return"),
            "rolling_unconditional_return": rh.get("cumulative_return"),
            "matched_minus_rolling": (None if (mh.get("cumulative_return") is None or rh.get("cumulative_return") is None)
                                      else round(mh.get("cumulative_return") - rh.get("cumulative_return"), 6)),
            "n_matched": mh.get("n_trades"), "n_rolling": rh.get("n_trades"),
            "note": "两者都持有到 deadline，差异=入场过滤(预测区间)价值（组合口径）"}
        # Q-B 止盈止损价值（组合口径）= path vs MATCHED
        mp = port.get(f"statistical_mc_path|T+{h}|cash=30000", {}).get("metrics", {})
        out["qB_stoploss_value_portfolio"][f"T+{h}"] = {
            "path_return": mp.get("cumulative_return"), "matched_entry_return": mh.get("cumulative_return"),
            "path_minus_matched": (None if (mp.get("cumulative_return") is None or mh.get("cumulative_return") is None)
                                   else round(mp.get("cumulative_return") - mh.get("cumulative_return"), 6)),
            "note": "组合口径（共享现金，含提前退出释放资金再投资效应）；勿解释为纯止盈止损贡献"}
        # Q-Paired 单笔配对（干净回答止盈止损单笔价值）
        out["qPaired_stoploss_single_trade"][f"T+{h}"] = report.get("paired_eval", {}).get(f"T+{h}", {})
        # Q-Passive 真正被动买入持有
        pb = report.get("passive_benchmark", {}).get("cash=30000", {})
        _pa = pb.get("allocation", {}) or {}
        out["qPassive_buy_hold"][f"T+{h}"] = {
            "passive_buy_hold_return": (pb.get("metrics", {}) or {}).get("cumulative_return"),
            "passive_max_drawdown_pct": (pb.get("metrics", {}) or {}).get("max_drawdown_pct"),
            "allocation_status": _pa.get("allocation_status"),
            "n_built": _pa.get("n_built"), "n_target": _pa.get("n_target"),
            "uninvested_cash": _pa.get("uninvested_cash"),
            "note": "真正被动：研究起点等权建仓全部可执行股票、持有至期末"}

    n_ok = sum(1 for v in report["data_quality"].values() if v.get("raw_ok"))
    n_corp = sum(1 for v in report["data_quality"].values() if v.get("corp_ok"))
    out["q6_ml_ready"] = {
        "n_stocks_qfq": len(report["universe"]), "n_stocks_raw_executable": n_ok, "n_stocks_corp_verified": n_corp,
        "n_samples": report["n_samples"],
        "verdict": ("NOT_READY" if n_ok < 10 else "PRELIMINARY_ONLY"),
        "note": "口径/门禁已统一，可作 ML 受控对比基础；但样本/区间/股票数有限、方向<50%、策略未稳定跑赢被动，仍需扩池扩历史+严格 OOS 选参。"}
    return out
