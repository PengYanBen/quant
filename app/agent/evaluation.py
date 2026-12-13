"""离线评估：walk-forward 回测 + 交易成本/滑点建模 + 基准对比（Phase 3 / Phase 5）。

对一个股票池，在历史多个 as-of 交易日：
  - ``composite``：Phase 1 ``score_rank`` 同款复合打分选 Top-N；
  - ``composite_signal``（**优化版**）：仅在有买入信号（net_score>0）的票中按复合分选 Top-N（信号门控）；
  - ``equal_weight``：等权全池基准；
  - ``strategy:*``：内置策略在同样 as-of 日的命中组合；
  - ``market``（可选）：市场基准（沪深300ETF 510300）在同样 as-of 日的前向收益。

**Phase 5 新增：交易成本 / 滑点建模（turnover-aware）**
  - ``cost_bps``：一次「买入+卖出」往返的综合成本（佣金+印花税+滑点），单位基点(1bp=0.01%)，默认 15bp。
  - 每期按「换手」计费：仅对当期新买入 / 上期持有本期卖出的仓位收费，买入与卖出各计 ``cost_bps/2``。
      buy_frac  = |本期新进| / |本期持仓|
      sell_frac = |上期持有本期卖出| / |上期持仓|
      period_cost = (cost_bps/2)/1e4 * (buy_frac + sell_frac)
  - 净收益 = 毛收益 − period_cost。首期无上期持仓 → buy_frac=1、sell_frac=0（仅计买入侧）。
  - 这样能真实反映「信号门控（composite_signal）换手更低 → 净收益受影响更小」的相对优势。

纯 pandas 本地计算（缓存 kline），**不依赖 LLM**。
"""
import math
from statistics import mean

from .. import services, strategies, signals, chip


# 默认股票池（Phase 5 扩充：覆盖 银行/保险/券商/白酒/家电/食品/医药，提升样本代表性）
DEFAULT_UNIVERSE = [
    "600000", "600036", "601398", "601288", "000001",  # 银行
    "600030", "601318",                                  # 券商 / 保险
    "600519", "000858",                                  # 白酒
    "000333", "000651", "600887",                       # 家电 / 食品
]
MARKET_PROXY = "510300"  # 沪深300ETF（市场基准，取不到则自动跳过）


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


def _load(codes, days, min_len=120):
    data = {}
    for c in codes:
        df = services.get_kline(c, days=days)
        if df is None or len(df) < min_len or "date" not in df.columns:
            continue
        df = df.reset_index(drop=True)
        df["date"] = df["date"].astype(str)
        data[str(c)] = df
    return data


def _common_dates(data):
    sets = [set(df["date"].tolist()) for df in data.values()]
    return sorted(set.intersection(*sets)) if sets else []


def _turnover_cost(buy_frac, sell_frac, cost_bps):
    """按换手计费：买入侧 + 卖出侧各计 cost_bps/2。返回收益口径的成本（小数）。"""
    if not cost_bps:
        return 0.0
    return (cost_bps / 2.0) / 10000.0 * (max(0.0, buy_frac) + max(0.0, sell_frac))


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
                     strategy_keys=None, days=400, cost_bps=15):
    """walk-forward 评估。``cost_bps``>0 时同时给出毛/净（扣交易成本）两套指标。"""
    codes = codes or list(DEFAULT_UNIVERSE)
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

    # 市场基准（沪深300ETF）：取不到就跳过，不影响其它方法
    market_series = None
    try:
        mdf = services.get_kline(MARKET_PROXY, days=days)
        if mdf is not None and len(mdf) >= 120 and "date" in mdf.columns:
            mdf = mdf.reset_index(drop=True); mdf["date"] = mdf["date"].astype(str)
            mclose = dict(zip(mdf["date"].tolist(), mdf["close"].astype(float).tolist()))
            market_series = mclose
    except Exception:
        market_series = None

    strategy_keys = strategy_keys or ["vol_up", "ma_bull", "tarmac", "pullback_ma250", "break_platform",
                                      "no_drawdown", "turtle", "high_narrow_flag", "vol_down",
                                      "low_atr_growth", "fundamental"]  # 全部 11 个内置策略
    methods = ["composite", "composite_signal", "equal_weight"] + ["strategy:" + k for k in strategy_keys]
    if market_series is not None:
        methods.append("market")

    period_ret = {m: [] for m in methods}      # 毛收益
    net_ret = {m: [] for m in methods}         # 净收益（扣成本）
    pick_ret = {m: [] for m in methods}
    picks_cnt = {m: [] for m in methods}
    period_cost = {m: [] for m in methods}
    prev_hold = {m: set() for m in methods}    # 上期持仓（换手计费）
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

        def _record(method, holdings):
            """holdings: 当期入选代码列表。记录毛收益、按换手计成本、净收益。"""
            holdings = [c for c in holdings if not math.isnan(fwd.get(c, float("nan")))]
            r = [fwd[c] for c in holdings]
            gross = mean(r) if r else None
            cur = set(holdings)
            prev = prev_hold[method]
            # 换手：新进 / 卖出 占比
            buy_frac = (len(cur - prev) / len(cur)) if cur else 0.0
            sell_frac = (len(prev - cur) / len(prev)) if prev else 0.0
            cost = _turnover_cost(buy_frac, sell_frac, cost_bps)
            prev_hold[method] = cur
            period_cost[method].append(cost)
            period_ret[method].append(gross)
            net_ret[method].append((gross - cost) if gross is not None else None)
            pick_ret[method].extend(r)
            picks_cnt[method].append(len(r))
            return gross

        # composite：全部按分排序取 top_n
        ranked_all = sorted(info.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_n]
        _record("composite", [c for c, _ in ranked_all])

        # composite_signal（优化版）：仅 net>0（有买入信号）的票，按分取 top_n
        sig_cands = [(c, v) for c, v in info.items() if v["net"] > 0]
        sig_cands.sort(key=lambda kv: kv[1]["score"], reverse=True)
        sig_cands = sig_cands[:top_n]
        _record("composite_signal", [c for c, _ in sig_cands])

        # equal_weight
        ew_codes = [c for c in fwd if not math.isnan(fwd[c])]
        ew_gross = _record("equal_weight", ew_codes)

        # market benchmark（沪深300ETF 前向收益）
        if market_series is not None:
            try:
                ma = market_series.get(asof_date); mf = market_series.get(fwd_date)
                mret = (mf / ma - 1) if (ma and mf) else None
            except Exception:
                mret = None
            period_ret["market"].append(mret)
            # ETF 视为单一持有标的：首期买入记一次成本，其后视为持有不计费
            if mret is not None:
                cost_m = _turnover_cost(1.0 if not prev_hold["market"] else 0.0, 0.0, cost_bps)
                prev_hold["market"] = {"mkt"}
                net_ret["market"].append(mret - cost_m)
                period_cost["market"].append(cost_m)
            else:
                net_ret["market"].append(None); period_cost["market"].append(0.0)
            pick_ret["market"].append(mret); picks_cnt["market"].append(1)

        row = {"asof": asof_date,
               "composite_top": [(c, info[c]["score"]) for c, _ in ranked_all],
               "composite_signal_top": [c for c, _ in sig_cands],
               "equal_weight": (round(ew_gross, 4) if ew_gross is not None else None)}
        for k in strategy_keys:
            strat = strategies.REGISTRY.get(k); m = "strategy:" + k
            if strat is None:
                period_ret[m].append(None); net_ret[m].append(None); period_cost[m].append(0.0); continue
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
            gross = _record(m, matched[:top_n])
            row[k] = (round(gross, 4) if gross is not None else None)
        asof_records.append(row)

    results = {m: _metrics(period_ret[m], pick_ret[m]) for m in methods}
    for m in methods:
        cnts = [c for c in picks_cnt[m] if c]
        results[m]["avg_picks"] = round(mean(cnts), 2) if cnts else 0
        # 净（扣成本）指标
        nm = _metrics(net_ret[m], pick_ret[m])
        results[m]["net_avg_ret_pct"] = nm["avg_ret_pct"]
        results[m]["net_cum_ret_pct"] = nm["cum_ret_pct"]
        results[m]["net_max_dd_pct"] = nm["max_dd_pct"]
        results[m]["net_win_rate_pct"] = nm["win_rate_pct"]
        costs = [c for c in period_cost[m] if c is not None]
        results[m]["avg_cost_bps"] = round(mean(costs) * 10000, 2) if costs else 0.0

    return {"universe": usable, "n_universe": len(usable), "asof_step": asof_step, "hold": hold,
            "top_n": top_n, "n_periods": len(asof_idx), "cost_bps": cost_bps,
            "market_benchmark": (MARKET_PROXY if market_series is not None else None),
            "date_range": [common[asof_idx[0]], common[asof_idx[-1]]] if asof_idx else None,
            "results": results, "asof_records": asof_records}


def build_report(res):
    if res.get("error"):
        return "# Phase 3/5 评估\n\n评估失败：%s\n" % res["error"]
    r = res["results"]
    order = ["composite", "composite_signal", "equal_weight"] + [k for k in r if k.startswith("strategy:")]
    if "market" in r:
        order.append("market")
    lines = ["# 智能选股 walk-forward 评估报告（含交易成本）", "",
             "- 池：%s（%d 只）" % (",".join(res["universe"]), res["n_universe"]),
             "- as-of 步长：%d 交易日；持有期：%d 交易日；Top-N：%d；期数：%d" % (
                 res["asof_step"], res["hold"], res["top_n"], res["n_periods"]),
             ("- 区间：%s ~ %s" % (res["date_range"][0], res["date_range"][1])) if res.get("date_range") else "",
             "- 交易成本：%s bp/往返（佣金+印花税+滑点；按换手计费，买/卖各半）" % res.get("cost_bps", 0),
             ("- 市场基准：%s（沪深300ETF）" % res["market_benchmark"]) if res.get("market_benchmark") else "- 市场基准：未取到（已跳过）",
             "", "## 指标对比（毛收益 vs 净收益）", "",
             "| 方法 | 期数 | 每期均收益%(毛) | 累计%(毛) | 最大回撤%(毛) | 换手成本bp | 每期均收益%(净) | 累计%(净) | 最大回撤%(净) | 命中率(个股)% | 平均持仓 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        if m not in r:
            continue
        x = r[m]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            m, x.get("n_periods"), x.get("avg_ret_pct"), x.get("cum_ret_pct"), x.get("max_dd_pct"),
            x.get("avg_cost_bps"), x.get("net_avg_ret_pct"), x.get("net_cum_ret_pct"),
            x.get("net_max_dd_pct"), x.get("hit_rate_pct"), x.get("avg_picks")))
    lines += ["", "## 说明",
              "- `composite` = Phase 1 `score_rank` 同款复合打分选 Top-N。",
              "- `composite_signal` = **优化版**：仅在 `net_score>0`（有买入信号）的票中按复合分选 Top-N（信号门控，换手更低）。",
              "- `equal_weight` = 全池等权（基准）。`strategy:*` = 内置策略命中组合。`market` = 沪深300ETF（市场基准）。",
              "- **净收益** = 毛收益 − 按换手计的交易成本（buy_frac+sell_frac 各计 cost_bps/2）；首期只计买入侧。",
              "- 口径：日线收盘、前复权；仅评估选股相对强弱，非实盘建议；样本池与区间有限，结论以方法论演示为主。",
              ""]
    return "\n".join(lines)
