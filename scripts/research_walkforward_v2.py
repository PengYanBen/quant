#!/usr/bin/env python3
"""Increment 16.1.1 — 研究运行 v2（路径止盈止损 + 原始价成交 + 真实组合权益曲线 + 匹配入场基准）。

用法：
  python scripts/research_walkforward_v2.py --limit 6 --pred-dates 120 --mc-sims 800 \
      --out-md docs/increment16/increment16_1_1_report.md --out-json docs/increment16/increment16_1_1_report.json \
      --old-report docs/increment16/increment16_1_report.json
RESEARCH / HISTORICAL_REPLAY，不写正式 production/OOS。
四种策略：statistical_mc_path / MATCHED_ENTRY_HOLD / statistical_mc_heuristic_unvalidated / buy_and_hold。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction.research import runner_v2  # noqa: E402

_STRATS = ("statistical_mc_path", "MATCHED_ENTRY_HOLD",
           "statistical_mc_heuristic_unvalidated", "buy_and_hold")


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
    L.append("# Increment 16.1.1 · 回测成交门禁修正 + 匹配入场基准 + 研究可信度复验（RESEARCH / HISTORICAL_REPLAY）\n")
    L.append(f"- run_id: `{rep['run_id']}` | 快照: `{rep['data_snapshot_id']}` | 策略版本: `{rep['strategy_version']}` | 成本版本: `{rep['cost_version']}` | schema: `{rep['schema_version']}`")
    L.append(f"- 股票池: {len(rep['universe'])}（qfq可用 {sum(1 for v in rep['data_quality'].values() if v.get('qfq_ok'))}，raw可成交 {sum(1 for v in rep['data_quality'].values() if v.get('raw_ok'))}，公司行为可验证 {sum(1 for v in rep['data_quality'].values() if v.get('corp_ok'))}）| 周期 {rep['horizons']} | mc_sims {rep['mc_sims']} | 资金场景 {rep['cash_scenarios']} | 持仓上限 {rep['max_positions']}")
    L.append(f"- 策略: {rep['strategies']}")
    L.append(f"- 隔离: {rep['isolation']['tags']} | 写正式库: {rep['isolation']['writes_production']} | OOS/ELIGIBLE: {rep['isolation']['oos_eligible']}\n")

    L.append("## 一、数据质量（qfq 预测 / raw 成交身份验证 / 公司行为 fail-closed）\n")
    L.append("| 代码 | qfq | raw状态 | raw源 | raw复权 | 验证依据 | 公司行为状态 | 条数 | 覆盖OK | qfq哈希 | raw哈希 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c, v in rep["data_quality"].items():
        L.append(f"| {c} | {v.get('qfq_ok')} | {v.get('raw_status') or ('OK' if v.get('raw_ok') else 'NA')} | "
                 f"{v.get('raw_src')} | {v.get('raw_adj')} | {v.get('raw_verification_basis') or v.get('raw_reason') or '—'} | "
                 f"{v.get('corp_status') or ('OK' if v.get('corp_ok') else 'NA')} | {v.get('corp_actions')} | "
                 f"{v.get('corp_coverage_ok')} | {v.get('qfq_hash')} | {v.get('raw_hash')} |")
    if rep.get("skipped"):
        L.append("\n**成交被阻断/跳过的样本（P0-01 raw 身份 / P0-02 公司行为 fail-closed）：**\n")
        L.append("| 代码 | 阶段 | 原因 |")
        L.append("|---|---|---|")
        for sk in rep["skipped"]:
            L.append(f"| {sk.get('code')} | {sk.get('stage','-')} | {sk.get('reason')} |")

    L.append("\n## 二、预测准确性 v2（跨股票修正：股票等权 MAE / 方向 / 区间，含股票等权 Coverage/宽度/Pinball）\n")
    L.append("| 模型\\周期 | n | 股票等权MAE | 等权方向 | 池化方向 | 等权Cov80 | 池化Cov80 | 等权宽度 | 等权相对宽度 | 等权Pinball | 等权MAE 95%CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for model in ("statistical_mc", "naive"):
        for h in rep["horizons"]:
            e = rep["accuracy_v2"].get(f"{model}|T+{h}")
            if not e:
                continue
            ci = (e.get("bootstrap_ci_95") or {}).get("ew_mae")
            L.append(f"| {model} T+{h} | {e.get('n')} | {_f(e.get('stock_equal_weight_mae'),5)} | "
                     f"{_f(e.get('stock_equal_weight_direction'))} | {_f(e.get('pooled_direction'))} | "
                     f"{_f(e.get('stock_equal_weight_coverage80'))} | {_f(e.get('coverage80'))} | "
                     f"{_f(e.get('stock_equal_weight_width80'),3)} | {_f(e.get('stock_equal_weight_relwidth80'),5)} | "
                     f"{_f(e.get('stock_equal_weight_pinball'),5)} | {ci} |")
    # time-block (statistical_mc only, T+1)
    tb = (rep["accuracy_v2"].get("statistical_mc|T+1") or {}).get("by_time_block") or {}
    if tb:
        L.append("\n**按时间区块分组（statistical_mc T+1，股票等权区间指标；样本非独立，仅分期稳定性观察）：**\n")
        L.append("| 区块 | 起 | 止 | 股票数 | Cov80 | 宽度 | 相对宽度 | Pinball | 等权MAE |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for k, b in tb.items():
            L.append(f"| {k} | {b.get('date_min')} | {b.get('date_max')} | {b.get('n_stocks')} | "
                     f"{_f(b.get('stock_equal_weight_coverage80'))} | {_f(b.get('stock_equal_weight_width80'),3)} | "
                     f"{_f(b.get('stock_equal_weight_relwidth80'),5)} | {_f(b.get('stock_equal_weight_pinball'),5)} | "
                     f"{_f(b.get('stock_equal_weight_mae'),5)} |")

    L.append("\n## 三、策略触发率（订单路径、无资金约束；含跌停/停牌阻断统计）\n")
    L.append("| 策略\\周期 | 成交单 | 实际TP率 | 实际SL率 | 时间退出率 | 跌停阻断 | 停牌阻断 | 延迟止损成交 | 预测TP概率 | 平均毛收益 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, t in rep["trigger_stats"].items():
        L.append(f"| {k} | {t.get('n_filled')} | {_f(t.get('actual_tp_rate'))} | {_f(t.get('actual_sl_rate'))} | "
                 f"{_f(t.get('actual_time_rate'))} | {t.get('blocked_limitdown')} | {t.get('blocked_suspension')} | "
                 f"{t.get('delayed_stop_fills')} | {_f(t.get('pred_tp_prob_mean'))} | {_f(t.get('avg_gross_return'),6)} |")

    L.append("\n## 四、真实组合权益曲线（共享现金、整手、T+1、停牌、涨跌停、公司行为、每日 MTM）\n")
    L.append("| 策略\\周期\\资金 | 成交笔 | 成交率 | 累计净收益 | 最大回撤(元) | 回撤% | 回撤持续(日) | 胜率 | 盈亏比 | 年化 | 资金利用 | 平均持仓 | 未成交 | 未成交原因 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in rep["portfolio"].items():
        m = r["metrics"]
        L.append(f"| {k} | {m.get('n_trades')} | {_f(m.get('fill_rate'))} | {_f(m.get('cumulative_return'),4)} | "
                 f"{_f(m.get('max_drawdown'),2)} | {_f(m.get('max_drawdown_pct'),4)} | {m.get('max_drawdown_duration_days')} | "
                 f"{_f(m.get('win_rate'))} | {_f(m.get('profit_factor'))} | {_f(m.get('annualized_return'),4)} | "
                 f"{_f(m.get('capital_utilization'))} | {_f(m.get('avg_positions'),2)} | {m.get('unfilled_total')} | "
                 f"{m.get('unfilled_by_reason')} |")

    s = rep["summary"]
    L.append("\n## 五、关键问题（自动汇总，诚实口径）\n")
    L.append("### Q1 四种策略在 cash=30000 的累计净收益（含 MATCHED_ENTRY_HOLD 匹配入场基准）\n")
    for k, v in s["q1_positive_after_path_fix"].items():
        L.append(f"- {k}: 累计净收益 {_f(v.get('cumulative_return'),4)}, 笔数 {v.get('n_trades')}, 为正={v.get('positive')}")
    L.append("\n### Q-A 入场过滤是否有价值？（MATCHED_ENTRY_HOLD vs buy_and_hold，两者都持有到 deadline；差异=入场过滤）\n")
    for k, v in s.get("qA_entry_filter_value", {}).items():
        L.append(f"- {k}: matched(过滤入场) {_f(v.get('matched_entry_return'),4)} vs buy_and_hold(无条件) "
                 f"{_f(v.get('buy_and_hold_return'),4)} → 差 {_f(v.get('matched_minus_bh'),4)} (matched笔数 {v.get('n_matched')})")
    L.append("\n### Q-B 止盈止损是否有价值？（statistical_mc_path vs MATCHED_ENTRY_HOLD，相同入场；差异=止盈止损）\n")
    for k, v in s.get("qB_stoploss_value", {}).items():
        L.append(f"- {k}: path(含止盈止损) {_f(v.get('path_return'),4)} vs matched(纯持有) "
                 f"{_f(v.get('matched_entry_return'),4)} → 差 {_f(v.get('path_minus_matched'),4)}")
    L.append("\n### Q3 真实组合权益曲线最大回撤（statistical_mc_path，各资金）\n")
    for k, v in s["q3_max_drawdown"].items():
        L.append(f"- {k}: 最大回撤 {_f(v.get('max_drawdown'),2)} 元 ({_f(v.get('max_drawdown_pct'),4)}), "
                 f"持续 {v.get('max_drawdown_duration_days')} 日, 累计收益 {_f(v.get('cumulative_return'),4)}")
    L.append("\n### Q4 资金有限且多股同时信号时能否运行（cash=10000）\n")
    for k, v in s["q4_cash_constraint"].items():
        L.append(f"- {k}: 订单 {v.get('n_orders')}, 成交 {v.get('n_trades')}, 未成交 {v.get('unfilled')}, 资金利用 {_f(v.get('capital_utilization'))}")
    L.append("\n### Q5 跨股票口径修正后 statistical_mc 是否优于 naive\n")
    for k, v in s["q5_mc_vs_naive"].items():
        L.append(f"- {k}: mc等权MAE {_f(v.get('mc_ew_mae'),5)} vs naive {_f(v.get('naive_ew_mae'),5)}（mc更低={v.get('mc_lower_mae')}）; "
                 f"mc方向 {_f(v.get('mc_ew_dir'))} vs naive {_f(v.get('naive_ew_dir'))}; 覆盖 mc {_f(v.get('mc_cov80'))} vs naive {_f(v.get('naive_cov80'))}")
    L.append("\n### Q6 是否具备接入 ML 公平对比的基础\n")
    q6 = s["q6_ml_ready"]
    L.append(f"- 结论: **{q6['verdict']}** — {q6['note']}")
    L.append("\n---\n> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Increment 16.1.1 研究运行 v2")
    p.add_argument("--codes", default="")
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--horizons", default="1,3,5")
    p.add_argument("--mc-sims", type=int, default=800)
    p.add_argument("--pred-dates", type=int, default=120)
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

    print(f"运行研究 v2：{len(codes)} 只, horizons={horizons}, mc_sims={args.mc_sims}, pred_dates={args.pred_dates}")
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
            print(f"  {k}: 笔={m.get('n_trades')} 成交率={m.get('fill_rate')} 累计={m.get('cumulative_return')} "
                  f"最大回撤={m.get('max_drawdown')}({m.get('max_drawdown_pct')}) 胜率={m.get('win_rate')}")
    print("\n六问:", {k: (v.get('verdict') if isinstance(v, dict) and 'verdict' in v else 'see report') for k, v in rep['summary'].items() if k == 'q6_ml_ready'})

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
