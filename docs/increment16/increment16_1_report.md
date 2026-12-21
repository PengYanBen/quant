# Increment 16.1 · 研究可信度修正 + 真实组合权益曲线（RESEARCH / HISTORICAL_REPLAY）

- run_id: `rsrch_7bd2d2e062684e6a`  |  快照: `snap_0c865537e8e6c138b505`  |  策略版本: `inc16_1_strat_v2`  |  成本版本: `cn_a_share_v2`
- schema: `inc16_1_research_v2`  |  算法版本: mc_path_v2, mc_single_v1  |  资金: [10000.0, 30000.0, 50000.0]  |  持仓上限: 5
- 股票池: 20（qfq 可用 20，raw 可成交 20）| 周期 [1, 3, 5] | mc_sims 800
- 隔离: ['RESEARCH', 'HISTORICAL_REPLAY'] | 写正式库: False | OOS/ELIGIBLE: False

## 一、数据质量（qfq 预测 / raw 成交 / 公司行为）

| 代码 | qfq | qfq源 | raw可成交 | raw源 | raw复权 | 公司行为条数 | qfq哈希 | raw哈希 |
|---|---|---|---|---|---|---|---|---|
| 600000 | True | tencent | True | sina | none | 26 | 2a43f8c9caf907f0 | 8fc9f1ea2c2f6f2b |
| 600036 | True | tencent | True | sina | none | 26 | d246a2ee1f8edf15 | b1cf5ae103264dd6 |
| 600519 | True | tencent | True | sina | none | 28 | 82669ae0b6be1a79 | 7eaec188d0887f9a |
| 601398 | True | eastmoney | True | sina | none | 23 | 7d0237f55e6ca69e | c74fab99488d5fb8 |
| 601288 | True | eastmoney | True | sina | none | 19 | 1818f8d465e3709e | f5f369f4c14f5c94 |
| 601318 | True | eastmoney | True | sina | none | 39 | e90cdbd12cbf4368 | c9c6051f6b768180 |
| 600030 | True | eastmoney | True | sina | none | 27 | 538c2188f4022287 | faa9ac1ed28b586f |
| 601012 | True | eastmoney | True | sina | none | 13 | 93fedac3587e3846 | 34cfad1d075a87cb |
| 600276 | True | eastmoney | True | sina | none | 27 | 452f205ba197dd60 | ba22550d3569fc9b |
| 600887 | True | eastmoney | True | sina | none | 31 | c15d7e6fce038b26 | 47a744a95530c655 |
| 601088 | True | eastmoney | True | sina | none | 21 | 1e88daa7f491bbda | 79627e726e0a1769 |
| 600900 | True | eastmoney | True | sina | none | 25 | bf16dc5d63186136 | 9e62b8e8aaac0170 |
| 601899 | True | eastmoney | True | sina | none | 23 | 293cdf2527812ee2 | dd9f3454ecaec4ca |
| 600028 | True | eastmoney | True | sina | none | 50 | 407fe49af362b450 | 39610d6a5c4682ec |
| 601857 | True | eastmoney | True | sina | none | 38 | 73297a01c2ee7d6c | c46877198b28470b |
| 600585 | True | eastmoney | True | sina | none | 25 | 160591694bfc68c2 | abc6551b5c5daa44 |
| 000001 | True | eastmoney | True | sina | none | 29 | 7c5f561b2075267e | fd9619bf751c5ce1 |
| 000002 | True | eastmoney | True | sina | none | 33 | ccb1f506815fb376 | b55a2f40c12f077e |
| 000333 | True | eastmoney | True | sina | none | 15 | 106a9d3b914ac874 | 8ef2927d116635b0 |
| 000651 | True | eastmoney | True | sina | none | 36 | f8cf87f4a5b388a0 | 84020abf4cddb924 |

## 二、预测准确性 v2（跨股票修正：股票等权 MAE / 方向 / 覆盖 / MAPE）

| 模型\周期 | n | 股票等权MAE | 股票等权方向 | 池化方向 | 覆盖80 | 区间宽度 | 等权MAPE | 等权MAE 95%CI |
|---|---|---|---|---|---|---|---|---|
| statistical_mc T+1 | 2380 | 1.04999 | 0.3685 | 0.3685 | 0.8496 | 3.4756 | 0.01238 | [0.23415, 2.60701] |
| statistical_mc T+3 | 2360 | 1.77843 | 0.4602 | 0.4602 | 0.8852 | 6.4840 | 0.02085 | [0.39046, 4.41806] |
| statistical_mc T+5 | 2320 | 2.33633 | 0.4853 | 0.4853 | 0.8944 | 8.6860 | 0.02706 | [0.50397, 5.82313] |
| naive T+1 | 2380 | 1.03325 | 0.2979 | 0.2979 | 0.0223 | 0.0000 | 0.01233 | [0.23373, 2.55779] |
| naive T+3 | 2360 | 1.73515 | 0.1597 | 0.1597 | 0.0085 | 0.0000 | 0.02099 | [0.39094, 4.28299] |
| naive T+5 | 2320 | 2.24474 | 0.1289 | 0.1289 | 0.0060 | 0.0000 | 0.02716 | [0.50436, 5.54787] |

## 三、策略触发率（路径止盈止损 vs 终点启发式，订单路径、无资金约束）

| 策略\周期 | 成交单 | 实际TP率 | 实际SL率 | 时间退出率 | 预测TP概率 | 平均毛收益 |
|---|---|---|---|---|---|---|
| statistical_mc_path|T+1 | 274 | 0.2883 | 0.6825 | 0.0292 | 0.5000 | 0.005900 |
| statistical_mc_heuristic_unvalidated|T+1 | 274 | 0.3686 | 0.4453 | 0.1861 | — | 0.007072 |
| buy_and_hold|T+1 | 2360 | 0.0000 | 0.0000 | 1.0000 | — | 0.016374 |
| statistical_mc_path|T+3 | 394 | 0.2360 | 0.5406 | 0.2234 | 0.5000 | 0.017221 |
| statistical_mc_heuristic_unvalidated|T+3 | 394 | 0.2640 | 0.2284 | 0.5076 | — | 0.021788 |
| buy_and_hold|T+3 | 2360 | 0.0000 | 0.0000 | 1.0000 | — | 0.029683 |
| statistical_mc_path|T+5 | 465 | 0.2882 | 0.4753 | 0.2366 | 0.5000 | 0.022482 |
| statistical_mc_heuristic_unvalidated|T+5 | 465 | 0.3118 | 0.1978 | 0.4903 | — | 0.027071 |
| buy_and_hold|T+5 | 2320 | 0.0000 | 0.0000 | 1.0000 | — | 0.039122 |

## 四、真实组合权益曲线（共享现金、整手、T+1、停牌、涨跌停、公司行为）

| 策略\周期\资金 | 成交笔 | 累计净收益 | 最大回撤(元) | 回撤% | 回撤持续(日) | 胜率 | 盈亏比 | 年化 | 资金利用 | 未成交 |
|---|---|---|---|---|---|---|---|---|---|---|
| statistical_mc_path|T+1|cash=10000 | 190 | -0.2162 | 3608.13 | 0.3259 | 67 | 0.3526 | 0.6995 | -0.4031 | 0.5980 | 90 |
| statistical_mc_path|T+1|cash=30000 | 232 | -0.0753 | 4281.20 | 0.1351 | 94 | 0.3879 | 0.7897 | -0.1528 | 0.3698 | 48 |
| statistical_mc_path|T+1|cash=50000 | 247 | -0.0355 | 5621.74 | 0.1063 | 75 | 0.4049 | 0.8911 | -0.0736 | 0.3702 | 33 |
| statistical_mc_heuristic_unvalidated|T+1|cash=10000 | 191 | -0.1791 | 3862.83 | 0.3380 | 63 | 0.4503 | 0.7751 | -0.3416 | 0.6108 | 89 |
| statistical_mc_heuristic_unvalidated|T+1|cash=30000 | 234 | -0.0064 | 3731.02 | 0.1159 | 94 | 0.4786 | 0.9798 | -0.0135 | 0.3712 | 46 |
| statistical_mc_heuristic_unvalidated|T+1|cash=50000 | 247 | 0.0329 | 5274.59 | 0.0967 | 75 | 0.4980 | 1.0826 | 0.0709 | 0.3709 | 33 |
| buy_and_hold|T+1|cash=10000 | 542 | -0.2443 | 3894.40 | 0.3409 | 95 | 0.3856 | 0.7628 | -0.4474 | 0.8960 | 1838 |
| buy_and_hold|T+1|cash=30000 | 561 | 0.2738 | 5247.07 | 0.1364 | 71 | 0.4777 | 1.2746 | 0.6695 | 1.1674 | 1819 |
| buy_and_hold|T+1|cash=50000 | 595 | 0.2097 | 6510.00 | 0.1066 | 43 | 0.5025 | 1.2619 | 0.4965 | 0.9037 | 1785 |
| statistical_mc_path|T+3|cash=10000 | 182 | 0.0326 | 3604.26 | 0.2676 | 66 | 0.4396 | 1.0365 | 0.0702 | 0.9428 | 212 |
| statistical_mc_path|T+3|cash=30000 | 265 | 0.0589 | 3028.14 | 0.0888 | 94 | 0.4679 | 1.1210 | 0.1289 | 0.6168 | 129 |
| statistical_mc_path|T+3|cash=50000 | 290 | 0.1059 | 2950.83 | 0.0519 | 34 | 0.4759 | 1.2217 | 0.2375 | 0.6084 | 104 |
| statistical_mc_heuristic_unvalidated|T+3|cash=10000 | 182 | 0.3032 | 2402.43 | 0.1645 | 30 | 0.5549 | 1.4096 | 0.7522 | 1.0256 | 212 |
| statistical_mc_heuristic_unvalidated|T+3|cash=30000 | 241 | 0.1492 | 2376.84 | 0.0669 | 34 | 0.5602 | 1.3265 | 0.3425 | 0.6716 | 153 |
| statistical_mc_heuristic_unvalidated|T+3|cash=50000 | 260 | 0.1604 | 3156.42 | 0.0529 | 34 | 0.5808 | 1.3450 | 0.3704 | 0.6596 | 134 |
| buy_and_hold|T+3|cash=10000 | 293 | -0.1089 | 2183.51 | 0.1968 | 95 | 0.4471 | 0.8376 | -0.2166 | 0.9634 | 2067 |
| buy_and_hold|T+3|cash=30000 | 294 | 0.1688 | 2844.69 | 0.0792 | 71 | 0.5272 | 1.2841 | 0.3913 | 1.1174 | 2066 |
| buy_and_hold|T+3|cash=50000 | 295 | 0.1377 | 3925.19 | 0.0682 | 26 | 0.5390 | 1.2733 | 0.3141 | 0.8963 | 2065 |
| statistical_mc_path|T+5|cash=10000 | 176 | 0.1157 | 2108.50 | 0.1611 | 33 | 0.5341 | 1.1907 | 0.2610 | 1.0007 | 289 |
| statistical_mc_path|T+5|cash=30000 | 224 | 0.2107 | 2308.17 | 0.0615 | 16 | 0.5134 | 1.4618 | 0.4990 | 0.8111 | 241 |
| statistical_mc_path|T+5|cash=50000 | 238 | 0.2770 | 3570.22 | 0.0551 | 35 | 0.5294 | 1.6409 | 0.6784 | 0.8185 | 227 |
| statistical_mc_heuristic_unvalidated|T+5|cash=10000 | 131 | 0.0852 | 1908.29 | 0.1496 | 35 | 0.5725 | 1.1764 | 0.1889 | 1.0358 | 334 |
| statistical_mc_heuristic_unvalidated|T+5|cash=30000 | 169 | 0.1868 | 1776.52 | 0.0479 | 23 | 0.6154 | 1.5422 | 0.4372 | 0.8256 | 296 |
| statistical_mc_heuristic_unvalidated|T+5|cash=50000 | 167 | 0.1994 | 2718.93 | 0.0466 | 16 | 0.6108 | 1.6100 | 0.4696 | 0.8324 | 298 |
| buy_and_hold|T+5|cash=10000 | 133 | 0.0288 | 956.38 | 0.0851 | 49 | 0.4812 | 1.0696 | 0.0620 | 0.9976 | 2187 |
| buy_and_hold|T+5|cash=30000 | 142 | 0.1945 | 2227.01 | 0.0638 | 71 | 0.5282 | 1.6052 | 0.4569 | 1.0830 | 2178 |
| buy_and_hold|T+5|cash=50000 | 145 | 0.1352 | 3440.09 | 0.0592 | 51 | 0.5724 | 1.4710 | 0.3080 | 0.8806 | 2175 |

## 五、六个关键问题（自动汇总）

### Q1 修正止盈止损（路径分位）后 statistical_mc 策略是否仍正收益？（cash=30000 累计净收益）

- statistical_mc_path|T+1: 累计净收益 -0.0753, 笔数 232, 为正=False
- statistical_mc_heuristic_unvalidated|T+1: 累计净收益 -0.0064, 笔数 234, 为正=False
- buy_and_hold|T+1: 累计净收益 0.2738, 笔数 561, 为正=True
- statistical_mc_path|T+3: 累计净收益 0.0589, 笔数 265, 为正=True
- statistical_mc_heuristic_unvalidated|T+3: 累计净收益 0.1492, 笔数 241, 为正=True
- buy_and_hold|T+3: 累计净收益 0.1688, 笔数 294, 为正=True
- statistical_mc_path|T+5: 累计净收益 0.2107, 笔数 224, 为正=True
- statistical_mc_heuristic_unvalidated|T+5: 累计净收益 0.1868, 笔数 169, 为正=True
- buy_and_hold|T+5: 累计净收益 0.1945, 笔数 142, 为正=True

### Q2 使用真实原始成交价后收益是否明显变化？（对比旧 qfq 启发式）

- T+1: 旧(qfq启发式,逐笔累计收益率) sum_net_return=-0.7245 vs 新(raw启发式,组合累计) cumulative_return=-0.0064
- T+3: 旧(qfq启发式,逐笔累计收益率) sum_net_return=1.4585 vs 新(raw启发式,组合累计) cumulative_return=0.1492
- T+5: 旧(qfq启发式,逐笔累计收益率) sum_net_return=1.5382 vs 新(raw启发式,组合累计) cumulative_return=0.1868

### Q3 真实组合权益曲线最大回撤

- T+1|cash=10000: 最大回撤 3608.13 元 (0.3259), 持续 67 日, 累计收益 -0.2162
- T+1|cash=30000: 最大回撤 4281.20 元 (0.1351), 持续 94 日, 累计收益 -0.0753
- T+1|cash=50000: 最大回撤 5621.74 元 (0.1063), 持续 75 日, 累计收益 -0.0355
- T+3|cash=10000: 最大回撤 3604.26 元 (0.2676), 持续 66 日, 累计收益 0.0326
- T+3|cash=30000: 最大回撤 3028.14 元 (0.0888), 持续 94 日, 累计收益 0.0589
- T+3|cash=50000: 最大回撤 2950.83 元 (0.0519), 持续 34 日, 累计收益 0.1059
- T+5|cash=10000: 最大回撤 2108.50 元 (0.1611), 持续 33 日, 累计收益 0.1157
- T+5|cash=30000: 最大回撤 2308.17 元 (0.0615), 持续 16 日, 累计收益 0.2107
- T+5|cash=50000: 最大回撤 3570.22 元 (0.0551), 持续 35 日, 累计收益 0.2770

### Q4 资金有限且多股同时信号时是否仍能运行（cash=10000）

- T+1: 订单 2380, 成交 190, 未成交 {'insufficient_cash': 84, 'position_limit': 6}, 资金利用 0.5980
- T+3: 订单 2360, 成交 182, 未成交 {'insufficient_cash': 208, 'position_limit': 4}, 资金利用 0.9428
- T+5: 订单 2320, 成交 176, 未成交 {'insufficient_cash': 261, 'position_limit': 28}, 资金利用 1.0007

### Q5 跨股票口径修正后 statistical_mc 是否优于 naive

- T+1: mc等权MAE 1.04999 vs naive 1.03325（mc更低=False）; mc方向 0.3685 vs naive 0.2979; 覆盖 mc 0.8496 vs naive 0.0223
- T+3: mc等权MAE 1.77843 vs naive 1.73515（mc更低=False）; mc方向 0.4602 vs naive 0.1597; 覆盖 mc 0.8852 vs naive 0.0085
- T+5: mc等权MAE 2.33633 vs naive 2.24474（mc更低=False）; mc方向 0.4853 vs naive 0.1289; 覆盖 mc 0.8944 vs naive 0.0060

### Q6 是否具备接入 ML 公平对比的基础

- 结论: **PRELIMINARY_ONLY** — 研究可信度已修正，但样本/区间/股票数有限、方向准确率<50%、策略未稳定跑赢被动；可作为 ML 公平对比的基础，但结论仍属初步，需扩池扩历史并严格 OOS 选参。

---
> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。