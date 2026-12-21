#!/usr/bin/env python3
"""Increment 16.1.2 — 研究运行 v2（最终成交一致性 + 公司行为 Fail-Closed + 策略归因）。

用法（与 16.1.1 相同的研究配置，便于可比）：
  python scripts/research_walkforward_v2.py --limit 15 --pred-dates 60 --mc-sims 500 \
      --out-md docs/increment16/increment16_1_2_report.md --out-json docs/increment16/increment16_1_2_report.json \
      --old-report docs/increment16/increment16_1_report.json
RESEARCH / HISTORICAL_REPLAY，不写正式 production/OOS。
四策略：statistical_mc_path / MATCHED_ENTRY_HOLD / statistical_mc_heuristic_unvalidated / rolling_unconditional_hold
+ 独立被动基准 passive_buy_and_hold。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction.research import runner_v2  # noqa: E402

_STRATS = list(runner_v2.ALL_STRATEGIES)


def _f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _load_old(path):
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            return None
    return None


def build_markdown(rep, old=None):
    L = []
    L.append("# Increment 16.1.2 · 回测最终成交一致性 + 公司行为 Fail-Closed + 策略归因（RESEARCH / HISTORICAL_REPLAY）\n")
    L.append(f"- run_id: `{rep['run_id']}` | 快照: `{rep['data_snapshot_id']}` | 策略版本: `{rep['strategy_version']}` | 成本版本: `{rep['cost_version']}` | schema: `{rep['schema_version']}`")
    L.append(f"- 股票池: {len(rep['universe'])}（qfq {sum(1 for v in rep['data_quality'].values() if v.get('qfq_ok'))}，raw可成交 {sum(1 for v in rep['data_quality'].values() if v.get('raw_ok'))}，公司行为可验证 {sum(1 for v in rep['data_quality'].values() if v.get('corp_ok'))}）| 周期 {rep['horizons']} | mc_sims {rep['mc_sims']} | 资金 {rep['cash_scenarios']} | 持仓上限 {rep['max_positions']}")
    L.append(f"- 策略: {rep['strategies']}")
    L.append(f"- 隔离: {rep['isolation']['tags']} | 写正式库: {rep['isolation']['writes_production']} | OOS/ELIGIBLE: {rep['isolation']['oos_eligible']}\n")

    L.append("## 策略与时间口径定义\n")
    for k, v in rep.get("strategy_definitions", {}).items():
        L.append(f"- **{k}**：{v}")
    ts = rep.get("time_semantics", {})
    if ts:
        L.append("\n**时间口径**：")
        for k, v in ts.items():
            L.append(f"- {k}: {v}")

    L.append("\n## 一、数据质量（qfq / raw 身份 / 公司行为 Fail-Closed / 内容哈希）\n")
    L.append("| 代码 | qfq | raw状态 | raw源 | raw复权 | 公司行为状态 | 条数 | 覆盖OK | 公司行为内容哈希 | qfq哈希 | raw哈希 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c, v in rep["data_quality"].items():
        L.append(f"| {c} | {v.get('qfq_ok')} | {v.get('raw_status') or ('OK' if v.get('raw_ok') else 'NA')} | "
                 f"{v.get('raw_src')} | {v.get('raw_adj')} | {v.get('corp_status') or 'NA'} | {v.get('corp_actions')} | "
                 f"{v.get('corp_coverage_ok')} | {v.get('corp_content_hash')} | {v.get('qfq_hash')} | {v.get('raw_hash')} |")
    if rep.get("skipped"):
        L.append("\n**成交被阻断/跳过（raw 身份 / 公司行为 fail-closed）：**\n")
        L.append("| 代码 | 阶段 | 原因 |")
        L.append("|---|---|---|")
        for sk in rep["skipped"]:
            L.append(f"| {sk.get('code')} | {sk.get('stage', '-')} | {sk.get('reason')} |")

    L.append("\n## 二、预测准确性 v2（股票等权 MAE/方向/区间 + 池化覆盖）\n")
    L.append("| 模型\\周期 | n | 等权MAE | 等权方向 | 等权Cov80 | 池化Cov80 | 等权宽度 | 等权相对宽度 | 等权Pinball |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for model in ("statistical_mc", "naive"):
        for h in rep["horizons"]:
            e = rep["accuracy_v2"].get(f"{model}|T+{h}")
            if not e:
                continue
            L.append(f"| {model} T+{h} | {e.get('n')} | {_f(e.get('stock_equal_weight_mae'),5)} | "
                     f"{_f(e.get('stock_equal_weight_direction'))} | {_f(e.get('stock_equal_weight_coverage80'))} | "
                     f"{_f(e.get('coverage80'))} | {_f(e.get('stock_equal_weight_width80'),3)} | "
                     f"{_f(e.get('stock_equal_weight_relwidth80'),5)} | {_f(e.get('stock_equal_weight_pinball'),5)} |")

    L.append("\n## 三、策略触发率（订单路径，无资金约束；含期末未成交 OPEN_AT_END）\n")
    L.append("| 策略\\周期 | 成交单 | 实际TP率 | 实际SL率 | 时间退出率 | 期末未平仓 | 跌停阻断 | 停牌阻断 | 预测TP概率 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, t in rep["trigger_stats"].items():
        prob = "UNVALIDATED" if t.get("pred_tp_prob_mean") is None else _f(t.get("pred_tp_prob_mean"))
        L.append(f"| {k} | {t.get('n_filled')} | {_f(t.get('actual_tp_rate'))} | {_f(t.get('actual_sl_rate'))} | "
                 f"{_f(t.get('actual_time_rate'))} | {t.get('n_open_at_end')} | {t.get('blocked_limitdown')} | "
                 f"{t.get('blocked_suspension')} | {prob} |")

    L.append("\n## 四、组合策略评价（共享现金池、整手、T+1、停牌跌停、公司行为、每日 MTM；含提前释放资金再投资效应）\n")
    L.append("| 策略\\周期\\资金 | 成交笔 | 期末未平仓 | 成交率 | 累计净收益 | 最大回撤(元) | 回撤% | 回撤持续(日) | 胜率 | 盈亏比 | 资金利用 | 平均持仓 | 未成交 | 未成交原因 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in rep["portfolio"].items():
        m = r["metrics"]
        L.append(f"| {k} | {m.get('n_trades')} | {m.get('n_open_at_end')} | {_f(m.get('fill_rate'))} | "
                 f"{_f(m.get('cumulative_return'),4)} | {_f(m.get('max_drawdown'),2)} | {_f(m.get('max_drawdown_pct'),4)} | "
                 f"{m.get('max_drawdown_duration_days')} | {_f(m.get('win_rate'))} | {_f(m.get('profit_factor'))} | "
                 f"{_f(m.get('capital_utilization'))} | {_f(m.get('avg_positions'),2)} | {m.get('unfilled_total')} | "
                 f"{m.get('unfilled_by_reason')} |")

    L.append("\n## 五、配对单笔评价（P1-04：相同入场/股数/成本，不重分配资金；仅双方都成交样本→数量一致）\n")
    L.append("| 周期 | 配对数 | path均净收益 | 持有均净收益 | 均差(path-持有) | path胜率 | 持有胜率 | 胜率变化 | path最大亏损 | 持有最大亏损 | path持有日 | 持有持有日 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for h in rep["horizons"]:
        e = rep.get("paired_eval", {}).get(f"T+{h}", {})
        if not e or e.get("status") != "OK":
            L.append(f"| T+{h} | {e.get('n_pairs', 0)} | — | — | — | — | — | — | — | — | — | — |")
            continue
        L.append(f"| T+{h} | {e['n_pairs']} | {_f(e.get('mean_path_net_return'),6)} | {_f(e.get('mean_hold_net_return'),6)} | "
                 f"{_f(e.get('mean_diff_path_minus_hold'),6)} | {_f(e.get('win_rate_path'))} | {_f(e.get('win_rate_hold'))} | "
                 f"{_f(e.get('win_rate_change'))} | {_f(e.get('max_loss_path'),6)} | {_f(e.get('max_loss_hold'),6)} | "
                 f"{_f(e.get('mean_path_hold_days'),2)} | {_f(e.get('mean_hold_hold_days'),2)} |")

    L.append("\n## 六、真正被动买入持有基准（P1-05：研究起点等权建仓全部可执行股票、持有至期末）\n")
    L.append("| 资金 | 建仓日 | 期末日 | 股票数 | 累计净收益 | 最大回撤(元) | 回撤% | 期末未平仓 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, b in rep.get("passive_benchmark", {}).items():
        m = b.get("metrics", {})
        L.append(f"| {k} | {b.get('buy_date')} | {b.get('end_date')} | {b.get('n_universe')} | "
                 f"{_f(m.get('cumulative_return'),4)} | {_f(m.get('max_drawdown'),2)} | {_f(m.get('max_drawdown_pct'),4)} | "
                 f"{m.get('n_open_at_end')} |")

    s = rep["summary"]
    L.append("\n## 七、关键问题（自动汇总，诚实口径）\n")
    L.append("### 四策略累计净收益（cash=30000）\n")
    for k, v in s.get("q1_strategy_returns", {}).items():
        L.append(f"- {k}: 累计净收益 {_f(v.get('cumulative_return'),4)}, 成交笔 {v.get('n_trades')}, 期末未平仓 {v.get('n_open_at_end')}, 为正={v.get('positive')}")
    L.append("\n### Q-A 入场过滤价值（MATCHED_ENTRY_HOLD vs rolling_unconditional_hold，都持有到 deadline）\n")
    for k, v in s.get("qA_entry_filter_value", {}).items():
        L.append(f"- {k}: matched {_f(v.get('matched_entry_return'),4)} vs rolling {_f(v.get('rolling_unconditional_return'),4)} → 差 {_f(v.get('matched_minus_rolling'),4)}")
    L.append("\n### Q-B 止盈止损价值（**组合口径** path vs matched；含资金再投资效应，勿当纯止盈止损贡献）\n")
    for k, v in s.get("qB_stoploss_value_portfolio", {}).items():
        L.append(f"- {k}: path {_f(v.get('path_return'),4)} vs matched {_f(v.get('matched_entry_return'),4)} → 差 {_f(v.get('path_minus_matched'),4)}")
    L.append("\n### Q-Paired 止盈止损单笔价值（配对，干净口径）\n")
    for k, v in s.get("qPaired_stoploss_single_trade", {}).items():
        if not v or v.get("status") != "OK":
            L.append(f"- {k}: 配对数 {v.get('n_pairs', 0)}（不足）")
        else:
            L.append(f"- {k}: 配对数 {v['n_pairs']}; path 均净收益 {_f(v.get('mean_path_net_return'),6)} vs 持有 {_f(v.get('mean_hold_net_return'),6)}; 均差 {_f(v.get('mean_diff_path_minus_hold'),6)}; 胜率变化 {_f(v.get('win_rate_change'))}")
    L.append("\n### Q-Passive 真正被动买入持有（cash=30000）\n")
    for k, v in s.get("qPassive_buy_hold", {}).items():
        L.append(f"- {k}: passive 累计净收益 {_f(v.get('passive_buy_hold_return'),4)} (回撤 {_f(v.get('passive_max_drawdown_pct'),4)})")
    L.append("\n### Q5 跨股票口径修正后 statistical_mc vs naive（股票等权）\n")
    for k, v in s.get("q5_mc_vs_naive", {}).items():
        L.append(f"- {k}: mc等权MAE {_f(v.get('mc_ew_mae'),5)} vs naive {_f(v.get('naive_ew_mae'),5)}（mc更低={v.get('mc_lower_mae')}）; "
                 f"等权Cov80 mc {_f(v.get('mc_ew_cov80'))} vs naive {_f(v.get('naive_ew_cov80'))}; "
                 f"等权Pinball mc {_f(v.get('mc_ew_pinball'),5)} vs naive {_f(v.get('naive_ew_pinball'),5)}")
    L.append("\n### Q6 就绪度\n")
    q6 = s.get("q6_ml_ready", {})
    L.append(f"- 结论: **{q6.get('verdict')}** — {q6.get('note')}")
    L.append("\n---\n> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Increment 16.1.2 研究运行 v2")
    p.add_argument("--codes", default="")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--horizons", default="1,3,5")
    p.add_argument("--mc-sims", type=int, default=500)
    p.add_argument("--pred-dates", type=int, default=60)
    p.add_argument("--cash", default="10000,30000,50000")
    p.add_argument("--max-positions", type=int, default=5)
    p.add_argument("--out-json", default="")
    p.add_argument("--out-md", default="")
    p.add_argument("--old-report", default="")
    p.add_argument("--no-db", action="store_true")
    args = p.parse_args(argv)

    if args.codes.strip():
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    else:
        from app import services
        codes = list(services.UNIVERSE_CODES)[: args.limit]
    horizons = tuple(int(x) for x in args.horizons.split(","))
    cash = tuple(float(x) for x in args.cash.split(","))

    def prog(code, n, s):
        print(f"  [{code}] qfq_bars={n} samples={s}", flush=True)

    print(f"运行研究 v2(16.1.2)：{len(codes)} 只, horizons={horizons}, mc_sims={args.mc_sims}, pred_dates={args.pred_dates}")
    rep = runner_v2.run_research_v2(codes, horizons=horizons, mc_sims=args.mc_sims,
                                    pred_n_dates=args.pred_dates, cash_scenarios=cash,
                                    max_positions=args.max_positions, write_db=not args.no_db, progress=prog)
    print(f"\n完成 run_id={rep['run_id']} snapshot={rep['data_snapshot_id']} 样本={rep['n_samples']}")
    print("raw可成交股票:", sum(1 for v in rep['data_quality'].values() if v.get('raw_ok')), "/", len(rep['universe']))
    print("公司行为可验证股票:", sum(1 for v in rep['data_quality'].values() if v.get('corp_ok')), "/", len(rep['universe']))
    print("\n=== 组合权益(cash=30000) ===")
    for k, r in rep["portfolio"].items():
        if "cash=30000" in k:
            m = r["metrics"]
            print(f"  {k}: 笔={m.get('n_trades')} 未平仓={m.get('n_open_at_end')} 累计={m.get('cumulative_return')} "
                  f"最大回撤={m.get('max_drawdown')}({m.get('max_drawdown_pct')}) 胜率={m.get('win_rate')}")
    print("\n=== 被动买入持有(cash=30000) ===", {k: v.get('metrics', {}).get('cumulative_return') for k, v in rep.get('passive_benchmark', {}).items() if k=='cash=30000'})
    print("\n=== 配对单笔(T+1/3/5) ===", {h: (rep['paired_eval'].get(f"T+{h}") or {}).get('n_pairs') for h in rep['horizons']})

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print("JSON:", args.out_json)
    if args.out_md:
        os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
        old = _load_old(args.old_report)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(build_markdown(rep, old))
        print("Markdown:", args.out_md)
    return rep


if __name__ == "__main__":
    main()
