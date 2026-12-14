# Phase 3 · 智能选股 walk-forward 评估报告

- 池：600000,600036,600519,601398,601288,000858（6 只）
- as-of 步长：20 交易日；持有期：10 交易日；Top-N：3；期数：13
- 区间：2025-11-18 ~ 2026-11-16

## 指标对比

| 方法 | 期数 | 每期均收益% | 胜率(期)% | 累计收益% | 最大回撤% | 命中率(个股)% | 平均持仓 |
|---|---|---|---|---|---|---|---|
| composite | 13 | -0.37 | 38.5 | -5.26 | -11.08 | 43.6 | 3 |
| composite_signal | 13 | -0.35 | 38.5 | -5.06 | -11.08 | 44.7 | 2.92 |
| equal_weight | 13 | -0.38 | 38.5 | -5.31 | -12.2 | 43.6 | 6 |
| strategy:ma_bull | 0 | None | None | None | None | None | 0 |
| strategy:break_platform | 13 | -0.06 | 38.5 | -1.3 | -10.04 | 48.7 | 3 |
| strategy:turtle | 2 | 0.28 | 50.0 | 0.53 | -1.45 | 66.7 | 3 |
| strategy:low_atr_growth | 0 | None | None | None | None | None | 0 |

## 说明
- `composite` = Phase 1 `score_rank` 同款复合打分选 Top-N。
- `composite_signal` = **优化版**：仅在 `net_score>0`（有买入信号）的票中按复合分选 Top-N（信号门控，减少无信号选股）。
- `equal_weight` = 全池等权（基准）。`strategy:*` = 内置策略命中组合。
- 口径：日线收盘、前复权；仅评估选股相对强弱，非实盘建议；样本池较小、区间偏弱，结论以方法论演示为主。
