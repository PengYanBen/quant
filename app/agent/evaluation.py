"""离线评估：walk-forward 回测 + 基准对比（Phase 3）。

对一个股票池，在历史多个 as-of 交易日：
  - ``composite``：Phase 1 ``score_rank`` 同款复合打分选 Top-N；
  - ``composite_signal``（**优化版**）：仅在有买入信号（net_score>0）的票中按复合分选 Top-N（信号门控）；
  - ``equal_weight``：等权全池基准；
  - ``strategy:*``：内置策略在同样 as-of 日的命中组合。
按持有期计算前向收益，输出指标 + Markdown 报告。纯 pandas 本地计算（缓存 kline），不依赖 LLM。
"""
import math
from statistics import mean

from .. import services, strategies, signals, chip


def _score_slice(slice_df):
    """返回 (score, net, profit, pct)，与 Phase 1 score_rank 口径一致。"""
    try:
        net = float((signals.evaluate(slice_df) or {}).get("net_score", 0) or 0)
    except Exception:
        net = 0.0
    try:
        profit = float(((chip.compute(slice_df, days=210) or {}).get("stats") or {}).get("profit_ratio") or 0)
    except Exception:
        profit = 0.0
    try:
        pct = float(slice_df["pct_chg"].iloc[-1])
    except Exception:
        pct = 0.0
    score = net * 8 + max(0.0, profit - 50) * 0.1 + pct
    return round(score, 3), net, profit, pct


def _load(codes, days):
    data = {}
    for c in codes:
        df = services.get_kline(c, days=days)
        if df is None or len(df) < 120 or "date" not in df.columns:
            continue
        df = df.reset_index(drop=True)
        df["date"] = df["date"].astype(str)
        data[str(c)] = df
    return data


def _common_dates(data):
    sets = [set(df["date"].tolist()) for df in data.values()]
    return sorted(set.intersection(*sets)) if sets else []


def _metrics(period_returns, pick_returns=None):
    rets = [r for r in period_returns if r is not None and not (isinstance(r, float) and math.isnan(r))]
    n = len(rets)
    if n == 0:
        return {"n_periods": 0, "avg_ret_pct": None, "win_rate_pct": None, "cum_ret_pct": None,
                "max_dd_pct": None, "hit_rate_pct": None}
    avg = mean(rets) * 100
    win = sum(1 for r in rets if r > 0) / n * 100
    eq = [1.0]
    for r in rets:
        eq.append(eq[-1] * (1 + r))
    peak = eq[0]; mdd = 0.0
    for v in eq:
        peak = max(peak, v); mdd = min(mdd, v / peak - 1)
    cum = (eq[-1] - 1) * 100
    hit = None
    if pick_returns:
        pr = [x for x in pick_returns if x is not None and not (isinstance(x, float) and math.isnan(x))]
        hit = (sum(1 for x in pr if x > 0) / len(pr) * 100) if pr else None
    return {"n_periods": n, "avg_ret_pct": round(avg, 2), "win_rate_pct": round(win, 1),
            "cum_ret_pct": round(cum, 2), "max_dd_pct": round(mdd * 100, 2),
            "hit_rate_pct": (round(hit, 1) if hit is not None else None)}


def eval_walkforward(codes=None, asof_step=20, hold=10, top_n=3, tail=260,
                     strategy_keys=None, days=400):
    codes = codes or ["600000", "600036", "600519", "601398", "601288", "000858"]
    data = _load(codes, days)
    usable = list(data.keys())
    if len(usable) < 2:
        return {"error": "可用K线股票不足（至少需2只）", "usable": usable}

    close_map, date_pos = {}, {}
    for c, df in data.items():
        close_map[c] = dict(zip(df["date"].tolist(), df["close"].astype(float).tolist()))
        date_pos[c] = {d: i for i, d in enumerate(df["date"].tolist())}

    common = _common_dates(data)
    n = len(common)
    asof_idx = list(range(max(120, n - tail), n - hold - 1, asof_step))
    if not asof_idx:
        return {"error": "历史长度不足以做 walk-forward", "len_common": n}

    strategy_keys = strategy_keys or ["ma_bull", "break_platform", "turtle", "low_atr_growth"]
    methods = ["composite", "composite_signal", "equal_weight"] + ["strategy:" + k for k in strategy_keys]
    period_ret = {m: [] for m in methods}
    pick_ret = {m: [] for m in methods}
    picks_cnt = {m: [] for m in methods}
    asof_records = []

    for i in asof_idx:
        asof_date, fwd_date = common[i], common[i + hold]
        info = {}; fwd = {}
        for c in usable:
            pos = date_pos[c].get(asof_date)
            if pos is None or pos < 110:
                continue
            score, net, profit, pct = _score_slice(data[c].iloc[: pos + 1])
            info[c] = {"score": score, "net": net}
            fwd[c] = ((close_map[c].get(fwd_date, float("nan")) / close_map[c].get(asof_date, float("nan")) - 1)
                      if close_map[c].get(asof_date) else float("nan"))

        def _picks(ranked_list):
            r = [fwd[c] for c, _ in ranked_list if not math.isnan(fwd.get(c, float("nan")))]
            return (mean(r) if r else None), r

        # composite：全部按分排序取 top_n
        ranked_all = sorted(info.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_n]
        pr, r = _picks(ranked_all); period_ret["composite"].append(pr); pick_ret["composite"].extend(r); picks_cnt["composite"].append(len(r))

        # composite_signal（优化版）：仅 net>0（有买入信号）的票，按分取 top_n
        sig_cands = [(c, v) for c, v in info.items() if v["net"] > 0]
        sig_cands.sort(key=lambda kv: kv[1]["score"], reverse=True)
        sig_cands = sig_cands[:top_n]
        pr2, r2 = _picks(sig_cands); period_ret["composite_signal"].append(pr2); pick_ret["composite_signal"].extend(r2); picks_cnt["composite_signal"].append(len(r2))

        # equal_weight
        ew = [v for v in fwd.values() if not math.isnan(v)]
        period_ret["equal_weight"].append(mean(ew) if ew else None); pick_ret["equal_weight"].extend(ew); picks_cnt["equal_weight"].append(len(ew))

        row = {"asof": asof_date,
               "composite_top": [(c, info[c]["score"]) for c, _ in ranked_all],
               "composite_signal_top": [c for c, _ in sig_cands],
               "equal_weight": (round(mean(ew), 4) if ew else None)}
        for k in strategy_keys:
            strat = strategies.REGISTRY.get(k); m = "strategy:" + k
            if strat is None:
                period_ret[m].append(None); continue
            matched = []
            for c in usable:
                pos = date_pos[c].get(asof_date)
                if pos is None or pos < 110:
                    continue
                try:
                    if strat.evaluate(data[c].iloc[: pos + 1]).get("matched"):
                        matched.append(c)
                except Exception:
                    pass
            mr = [fwd[c] for c in matched if not math.isnan(fwd.get(c, float("nan")))][:top_n]
            period_ret[m].append(mean(mr) if mr else None); pick_ret[m].extend(mr); picks_cnt[m].append(len(mr))
            row[k] = (round(mean(mr), 4) if mr else None)
        asof_records.append(row)

    results = {m: _metrics(period_ret[m], pick_ret[m]) for m in methods}
    for m in methods:
        cnts = [c for c in picks_cnt[m] if c]
        results[m]["avg_picks"] = round(mean(cnts), 2) if cnts else 0

    return {"universe": usable, "n_universe": len(usable), "asof_step": asof_step, "hold": hold,
            "top_n": top_n, "n_periods": len(asof_idx),
            "date_range": [common[asof_idx[0]], common[asof_idx[-1]]] if asof_idx else None,
            "results": results, "asof_records": asof_records}


def build_report(res):
    if res.get("error"):
        return "# Phase 3 评估\n\n评估失败：%s\n" % res["error"]
    r = res["results"]
    order = ["composite", "composite_signal", "equal_weight"] + [k for k in r if k.startswith("strategy:")]
    lines = ["# Phase 3 · 智能选股 walk-forward 评估报告", "",
             "- 池：%s（%d 只）" % (",".join(res["universe"]), res["n_universe"]),
             "- as-of 步长：%d 交易日；持有期：%d 交易日；Top-N：%d；期数：%d" % (
                 res["asof_step"], res["hold"], res["top_n"], res["n_periods"]),
             ("- 区间：%s ~ %s" % (res["date_range"][0], res["date_range"][1])) if res.get("date_range") else "",
             "", "## 指标对比", "",
             "| 方法 | 期数 | 每期均收益% | 胜率(期)% | 累计收益% | 最大回撤% | 命中率(个股)% | 平均持仓 |",
             "|---|---|---|---|---|---|---|---|"]
    for m in order:
        if m not in r:
            continue
        x = r[m]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            m, x.get("n_periods"), x.get("avg_ret_pct"), x.get("win_rate_pct"),
            x.get("cum_ret_pct"), x.get("max_dd_pct"), x.get("hit_rate_pct"), x.get("avg_picks")))
    lines += ["", "## 说明",
              "- `composite` = Phase 1 `score_rank` 同款复合打分选 Top-N。",
              "- `composite_signal` = **优化版**：仅在 `net_score>0`（有买入信号）的票中按复合分选 Top-N（信号门控，减少无信号选股）。",
              "- `equal_weight` = 全池等权（基准）。`strategy:*` = 内置策略命中组合。",
              "- 口径：日线收盘、前复权；仅评估选股相对强弱，非实盘建议；样本池较小、区间偏弱，结论以方法论演示为主。",
              ""]
    return "\n".join(lines)
