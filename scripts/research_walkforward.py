#!/usr/bin/env python3
"""Increment 16 — 历史 Walk-forward 预测验证与交易策略收益研究 —— 运行入口。

用法示例：
  # 快速验证（前 3 只票，最近 60 个预测日）
  python scripts/research_walkforward.py --limit 3 --pred-dates 60 --mc-sims 500

  # 正式研究运行（前 8 只票，最近 120 个预测日，输出报告）
  python scripts/research_walkforward.py --limit 8 --pred-dates 120 --mc-sims 800 \
      --out-md docs/increment16/research_report.md --out-json docs/increment16/research_report.json

产出：控制台摘要 + 可选 JSON + 可选 Markdown 报告；并写入隔离的 data/research.db（--no-db 可关闭）。
RESEARCH / HISTORICAL_REPLAY，不写正式 production/OOS。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction.research import runner, core  # noqa: E402


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build_markdown(rep: dict) -> str:
    L = []
    L.append("# Increment 16 · 历史 Walk-forward 预测验证与交易策略收益研究（RESEARCH / HISTORICAL_REPLAY）\n")
    L.append(f"- run_id: `{rep['run_id']}`")
    L.append(f"- 数据快照: `{rep['data_snapshot_id']}`  |  策略版本: `{rep['strategy_version']}`  |  成本版本: `{rep['cost_version']}`")
    L.append(f"- 算法版本: {', '.join(rep['algorithm_versions']) or '—'}  |  schema: `{rep['schema_version']}`")
    L.append(f"- 股票池: {len(rep['universe'])} 只（有效 {sum(1 for v in rep['data_quality'].values() if v.get('ok'))}）"
             f"  |  周期: {rep['horizons']}  |  mc_sims: {rep['mc_sims']}  |  预测日数: {rep['pred_n_dates']}")
    L.append(f"- 隔离标记: {rep['isolation']['tags']}  |  写正式 production: {rep['isolation']['writes_production']}  |  计入 OOS/ELIGIBLE: {rep['isolation']['oos_eligible']}\n")

    L.append("## 数据质量\n")
    L.append("| 代码 | ok | 天数 | 来源 | 复权 | 区间 |")
    L.append("|---|---|---|---|---|---|")
    for code, v in rep["data_quality"].items():
        L.append(f"| {code} | {v.get('ok')} | {v.get('n')} | {v.get('source')} | {v.get('adjust')} | {v.get('range')} |")
    if rep["skipped"]:
        L.append(f"\n> 跳过（质量门禁拒绝）：{rep['skipped']}\n")

    L.append("\n## 一、预测准确性（按模型 × 周期）\n")
    L.append("| 模型\\周期 | n | close MAE | high MAE | low MAE | 方向准确率 | P10-P90覆盖 | 区间宽度 | 路径MAE偏差 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    acc = rep["accuracy"]
    for model in ("statistical_mc", "naive"):
        for h in rep["horizons"]:
            e = acc.get(f"{model}|T+{h}")
            if not e:
                continue
            path = e.get("path") or {}
            L.append(f"| {model} T+{h} | {e.get('n')} | {_fmt((e.get('close') or {}).get('mae'),5)} | "
                     f"{_fmt((e.get('high') or {}).get('mae'),5)} | {_fmt((e.get('low') or {}).get('mae'),5)} | "
                     f"{_fmt(e.get('direction_accuracy'))} | {_fmt(e.get('coverage80'))} | {_fmt(e.get('avg_width80'))} | "
                     f"{_fmt(path.get('mae_bias'),5)} |")

    L.append("\n## 二、交易策略净收益（扣双边成本；cash=30000 代表性）\n")
    L.append("| 策略\\周期 | 笔数 | 胜率 | 平均净收益率 | 盈亏比 | 累计净收益率 | 最大回撤(元) | 平均持有(日) |")
    L.append("|---|---|---|---|---|---|---|---|")
    strat = rep["strategies"]
    for kind in ("statistical_mc", "naive", "buy_and_hold"):
        for h in rep["horizons"]:
            a = strat.get(f"{kind}|T+{h}|cash=30000", {})
            L.append(f"| {kind} T+{h} | {a.get('n_trades')} | {_fmt(a.get('win_rate'))} | {_fmt(a.get('avg_net_return'),6)} | "
                     f"{_fmt(a.get('profit_factor'))} | {_fmt(a.get('sum_net_return'),4)} | {_fmt(a.get('max_drawdown'),2)} | "
                     f"{_fmt(a.get('avg_hold_days'),2)} |")

    s = rep["summary"]
    L.append("\n## 三、四个关键问题（自动汇总）\n")
    L.append("### Q1 statistical_mc 是否比 naive 更有预测价值？\n")
    L.append("| 周期 | mc close MAE | naive close MAE | mc MAE更小? | mc 方向 | naive 方向 | mc 覆盖80 | naive 覆盖80 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for h in rep["horizons"]:
        q = s["mc_vs_naive"].get(f"T+{h}", {})
        L.append(f"| T+{h} | {_fmt(q.get('mc_close_mae'),5)} | {_fmt(q.get('naive_close_mae'),5)} | {q.get('mc_lower_mae')} | "
                 f"{_fmt(q.get('mc_direction'))} | {_fmt(q.get('naive_direction'))} | {_fmt(q.get('mc_coverage80'))} | {_fmt(q.get('naive_coverage80'))} |")
    L.append("\n### Q2 策略扣成本后是否有正收益？(avg_net_return)\n")
    L.append("| 策略\\周期 | 笔数 | 平均净收益率 | 累计净收益率 | 是否为正 |")
    L.append("|---|---|---|---|---|")
    for h in rep["horizons"]:
        for kind in ("statistical_mc", "naive", "buy_and_hold"):
            q = s["strategy_net"].get(f"{kind}|T+{h}", {})
            L.append(f"| {kind} T+{h} | {q.get('n_trades')} | {_fmt(q.get('avg_net_return'),6)} | {_fmt(q.get('sum_net_return'),4)} | {q.get('positive')} |")
    L.append("\n### Q3 哪个周期更好？\n")
    for h in rep["horizons"]:
        q = s["best_horizon"].get(f"T+{h}", {})
        L.append(f"- T+{h}: 方向准确率 {_fmt(q.get('direction_accuracy'))}, 覆盖80 {_fmt(q.get('coverage80'))}, 平均净收益率 {_fmt(q.get('avg_net_return'),6)}")
    L.append(f"- **综合选择**: {s['best_horizon'].get('_selected')}\n")
    L.append("### Q4 数据是否足以支持真实交易决策？\n")
    ds = s["data_sufficiency"]
    L.append(f"- 有效股票 {ds['n_stocks_ok']}/{ds['n_stocks_total']}, 样本 {ds['n_samples']}, 周期 {ds['horizons']}, mc_sims {ds['mc_sims']}")
    L.append(f"- **结论: {ds['verdict']}** — {ds['note']}\n")
    L.append("---\n> 免责：本研究为历史回放，样本/区间有限，测试通过仅证明代码逻辑符合预期，**不代表模型预测准确或策略可盈利**。不构成投资建议。")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description="Increment 16 历史 walk-forward 研究运行")
    p.add_argument("--codes", default="", help="逗号分隔的 6 位代码；空则用自选池前 --limit 只")
    p.add_argument("--limit", type=int, default=6, help="股票数量（用自选池前 N 只）")
    p.add_argument("--horizons", default="1,3,5", help="预测周期，逗号分隔")
    p.add_argument("--mc-sims", type=int, default=800, help="Monte Carlo 模拟次数")
    p.add_argument("--pred-dates", type=int, default=120, help="每只票最近 N 个交易日作为预测窗口")
    p.add_argument("--cash", default="10000,30000,50000", help="资金情景，逗号分隔")
    p.add_argument("--out-json", default="", help="输出 JSON 报告路径")
    p.add_argument("--out-md", default="", help="输出 Markdown 报告路径")
    p.add_argument("--no-db", action="store_true", help="不写 research.db")
    args = p.parse_args(argv)

    if args.codes.strip():
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    else:
        from app import services
        codes = list(services.UNIVERSE_CODES)[: args.limit]
    horizons = tuple(int(x) for x in args.horizons.split(","))
    cash = tuple(float(x) for x in args.cash.split(","))

    t0 = time.time()
    def prog(code, n, s):
        print(f"  [{code}] bars={n} samples={s}", flush=True)
    print(f"运行研究：{len(codes)} 只票, horizons={horizons}, mc_sims={args.mc_sims}, pred_dates={args.pred_dates}")
    rep = runner.run_research(codes, horizons=horizons, mc_sims=args.mc_sims,
                              pred_n_dates=args.pred_dates, cash_scenarios=cash,
                              write_db=not args.no_db, progress=prog)
    dt = time.time() - t0

    print(f"\n完成：run_id={rep['run_id']} 用时 {dt:.1f}s  样本 {rep['n_samples']}")
    print("数据质量:", {c: ('OK' if v.get('ok') else 'SKIP') for c, v in rep['data_quality'].items()})
    print("\n=== 准确性(close MAE / 方向 / 覆盖80) ===")
    for k, e in rep["accuracy"].items():
        print(f"  {k}: n={e.get('n')} closeMAE={(e.get('close') or {}).get('mae')} dir={e.get('direction_accuracy')} cov80={e.get('coverage80')}")
    print("\n=== 策略净收益(cash=30000) ===")
    for k, a in rep["strategies"].items():
        if "cash=30000" in k:
            print(f"  {k}: n={a.get('n_trades')} win={a.get('win_rate')} avgNet={a.get('avg_net_return')} pf={a.get('profit_factor')}")
    print("\n=== 四问汇总 ===")
    print("  Q3 best horizon:", rep["summary"]["best_horizon"].get("_selected"))
    print("  Q4 data sufficiency:", rep["summary"]["data_sufficiency"]["verdict"])

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print("JSON 报告:", args.out_json)
    if args.out_md:
        os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(build_markdown(rep))
        print("Markdown 报告:", args.out_md)
    return rep


if __name__ == "__main__":
    main()
