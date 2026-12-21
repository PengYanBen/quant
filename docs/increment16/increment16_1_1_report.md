# Increment 16.1.1 · 回测成交门禁修正 + 匹配入场基准 + 研究可信度复验（RESEARCH / HISTORICAL_REPLAY）

- run_id: `rsrch_32b213bb817141fa` | 快照: `snap_03fedce079cbb8152464` | 策略版本: `inc16_1_1_strat_v3` | 成本版本: `cn_a_share_v2` | schema: `inc16_1_1_research_v3`
- 股票池: 15（qfq可用 15，raw可成交 15，公司行为可验证 13）| 周期 [1, 3, 5] | mc_sims 500 | 资金场景 [10000.0, 30000.0, 50000.0] | 持仓上限 5
- 策略: ['statistical_mc_path', 'MATCHED_ENTRY_HOLD', 'statistical_mc_heuristic_unvalidated', 'buy_and_hold']
- 隔离: ['RESEARCH', 'HISTORICAL_REPLAY'] | 写正式库: False | OOS/ELIGIBLE: False

## 一、数据质量（qfq 预测 / raw 成交身份验证 / 公司行为 fail-closed）

| 代码 | qfq | raw状态 | raw源 | raw复权 | 验证依据 | 公司行为状态 | 条数 | 覆盖OK | qfq哈希 | raw哈希 |
|---|---|---|---|---|---|---|---|---|---|---|
| 600000 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 26 | True | 0eaf4dd290c5a67c | 8fc9f1ea2c2f6f2b |
| 600036 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | CORPORATE_ACTIONS_UNVERIFIED | 25 | True | 1996f854d781eb7f | b1cf5ae103264dd6 |
| 600519 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 28 | True | b0162d427395dd85 | 9a3fb43753da72c8 |
| 601398 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 23 | True | c36185afba83754f | 4bce47171cce49a1 |
| 601288 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 19 | True | a43a5988e052bbd7 | 061dcff17907aa35 |
| 601318 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 39 | True | 08083a54502c287b | 9b08a4fcb5c55305 |
| 600030 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | CORPORATE_ACTIONS_UNVERIFIED | 26 | True | d48a47e878dfd420 | faa9ac1ed28b586f |
| 601012 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 13 | True | 9b712a9be0cbf543 | c19e74519bbbced3 |
| 600276 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 27 | True | 5bc0a5e46ebb24a4 | ba22550d3569fc9b |
| 600887 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 31 | True | 74514746ccfea8b4 | 47a744a95530c655 |
| 601088 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 21 | True | 25e5595a3a14091d | 79627e726e0a1769 |
| 600900 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 25 | True | ce1e158f2063bc71 | 9e62b8e8aaac0170 |
| 601899 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 23 | True | cdfcf4f439618080 | dd9f3454ecaec4ca |
| 600028 | True | VERIFIED_RAW | sina | none | sina_getkline_unadjusted_by_design | VERIFIED | 50 | True | 054125ba6f627b9d | 39610d6a5c4682ec |
| 601857 | True | VERIFIED_RAW | eastmoney |  | eastmoney_fqt0_unadjusted | VERIFIED | 38 | True | b1d3eb98b70658a7 | d31a3e1f3e6ba9d7 |

**成交被阻断/跳过的样本（P0-01 raw 身份 / P0-02 公司行为 fail-closed）：**

| 代码 | 阶段 | 原因 |
|---|---|---|
| 600036 | execution | corporate_actions_unverified:parse_errors:1 |
| 600030 | execution | corporate_actions_unverified:parse_errors:1 |

## 二、预测准确性 v2（跨股票修正：股票等权 MAE / 方向 / 区间，含股票等权 Coverage/宽度/Pinball）

| 模型\周期 | n | 股票等权MAE | 等权方向 | 池化方向 | 等权Cov80 | 池化Cov80 | 等权宽度 | 等权相对宽度 | 等权Pinball | 等权MAE 95%CI |
|---|---|---|---|---|---|---|---|---|---|---|
| statistical_mc T+1 | 885 | 1.34070 | 0.3537 | 0.3537 | 0.8034 | 0.8034 | 4.045 | 0.03882 | 0.47643 | [0.22906, 3.4897] |
| statistical_mc T+3 | 870 | 2.20252 | 0.4195 | 0.4195 | 0.8517 | 0.8517 | 7.537 | 0.07359 | 0.78132 | [0.3862, 5.71345] |
| statistical_mc T+5 | 840 | 3.01385 | 0.4333 | 0.4333 | 0.8429 | 0.8429 | 10.003 | 0.09650 | 1.05361 | [0.49675, 7.87777] |
| naive T+1 | 885 | 1.31195 | 0.2983 | 0.2983 | 0.0260 | 0.0260 | 0.000 | 0.00000 | 0.65597 | [0.22656, 3.40997] |
| naive T+3 | 870 | 2.08396 | 0.1747 | 0.1747 | 0.0103 | 0.0103 | 0.000 | 0.00000 | 1.04198 | [0.38331, 5.36201] |
| naive T+5 | 840 | 2.79620 | 0.1238 | 0.1238 | 0.0036 | 0.0036 | 0.000 | 0.00000 | 1.39810 | [0.49638, 7.22653] |

**按时间区块分组（statistical_mc T+1，股票等权区间指标；样本非独立，仅分期稳定性观察）：**

| 区块 | 起 | 止 | 股票数 | Cov80 | 宽度 | 相对宽度 | Pinball | 等权MAE |
|---|---|---|---|---|---|---|---|---|
| block_0 | 2026-09-18 | 2026-10-22 | 15 | 0.8316 | 3.755 | 0.03910 | 0.36742 | 1.06431 |
| block_1 | 2026-10-23 | 2026-11-19 | 15 | 0.7433 | 4.076 | 0.03857 | 0.60234 | 1.67750 |
| block_2 | 2026-11-20 | 2026-12-17 | 15 | 0.8367 | 4.288 | 0.03880 | 0.45408 | 1.26646 |

## 三、策略触发率（订单路径、无资金约束；含跌停/停牌阻断统计）

| 策略\周期 | 成交单 | 实际TP率 | 实际SL率 | 时间退出率 | 跌停阻断 | 停牌阻断 | 延迟止损成交 | 预测TP概率 | 平均毛收益 |
|---|---|---|---|---|---|---|---|---|---|
| statistical_mc_path|T+1 | 116 | 0.2500 | 0.7328 | 0.0172 | 0 | 0 | 0 | 0.5000 | 0.005550 |
| statistical_mc_heuristic_unvalidated|T+1 | 116 | 0.3017 | 0.5517 | 0.1466 | 0 | 0 | 0 | — | 0.005455 |
| buy_and_hold|T+1 | 760 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.033779 |
| MATCHED_ENTRY_HOLD|T+1 | 116 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.011497 |
| statistical_mc_path|T+3 | 156 | 0.2564 | 0.6667 | 0.0769 | 0 | 0 | 0 | 0.5000 | 0.005789 |
| statistical_mc_heuristic_unvalidated|T+3 | 156 | 0.2821 | 0.3333 | 0.3846 | 0 | 0 | 0 | — | 0.008268 |
| buy_and_hold|T+3 | 754 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.064118 |
| MATCHED_ENTRY_HOLD|T+3 | 156 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.015189 |
| statistical_mc_path|T+5 | 191 | 0.2827 | 0.6021 | 0.1152 | 0 | 0 | 0 | 0.5000 | 0.005797 |
| statistical_mc_heuristic_unvalidated|T+5 | 191 | 0.3298 | 0.3141 | 0.3560 | 0 | 0 | 0 | — | 0.011098 |
| buy_and_hold|T+5 | 728 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.072739 |
| MATCHED_ENTRY_HOLD|T+5 | 191 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | — | 0.016017 |

## 四、真实组合权益曲线（共享现金、整手、T+1、停牌、涨跌停、公司行为、每日 MTM）

| 策略\周期\资金 | 成交笔 | 成交率 | 累计净收益 | 最大回撤(元) | 回撤% | 回撤持续(日) | 胜率 | 盈亏比 | 年化 | 资金利用 | 平均持仓 | 未成交 | 未成交原因 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| statistical_mc_path|T+1|cash=10000 | 84 | 0.7179 | -0.2170 | 2693.27 | 0.2640 | 58 | 0.2619 | 0.4726 | -0.6483 | 0.6101 | 1.44 | 33 | {'insufficient_cash': 33} |
| statistical_mc_path|T+1|cash=30000 | 111 | 0.9487 | -0.0903 | 3377.32 | 0.1108 | 49 | 0.2973 | 0.4887 | -0.3325 | 0.3233 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| statistical_mc_path|T+1|cash=50000 | 111 | 0.9487 | -0.0639 | 4536.35 | 0.0894 | 49 | 0.3333 | 0.6118 | -0.2456 | 0.3391 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| statistical_mc_heuristic_unvalidated|T+1|cash=10000 | 81 | 0.6923 | -0.2631 | 3076.95 | 0.3016 | 58 | 0.3580 | 0.4349 | -0.7286 | 0.5858 | 1.39 | 36 | {'insufficient_cash': 36} |
| statistical_mc_heuristic_unvalidated|T+1|cash=30000 | 111 | 0.9487 | -0.0980 | 3521.53 | 0.1159 | 49 | 0.3874 | 0.5359 | -0.3562 | 0.3233 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| statistical_mc_heuristic_unvalidated|T+1|cash=50000 | 111 | 0.9487 | -0.0701 | 4917.47 | 0.0971 | 41 | 0.3964 | 0.6495 | -0.2668 | 0.3377 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| buy_and_hold|T+1|cash=10000 | 271 | 0.3533 | -0.1930 | 2566.45 | 0.2413 | 31 | 0.3653 | 0.6787 | -0.5938 | 0.9385 | 4.57 | 496 | {'insufficient_cash': 356, 'position_limit': 140} |
| buy_and_hold|T+1|cash=30000 | 295 | 0.3846 | 0.0975 | 2750.15 | 0.0774 | 21 | 0.5119 | 1.2949 | 0.4782 | 0.8262 | 5.00 | 472 | {'insufficient_cash': 59, 'position_limit': 413} |
| buy_and_hold|T+1|cash=50000 | 295 | 0.3846 | 0.1610 | 3988.08 | 0.0647 | 21 | 0.5492 | 1.4694 | 0.8720 | 0.9240 | 5.00 | 472 | {'insufficient_cash': 59, 'position_limit': 413} |
| MATCHED_ENTRY_HOLD|T+1|cash=10000 | 78 | 0.6667 | -0.0899 | 2147.60 | 0.2055 | 34 | 0.4487 | 0.7924 | -0.3313 | 0.6473 | 1.34 | 39 | {'insufficient_cash': 39} |
| MATCHED_ENTRY_HOLD|T+1|cash=30000 | 111 | 0.9487 | 0.0162 | 2318.24 | 0.0722 | 34 | 0.4775 | 1.0966 | 0.0710 | 0.3233 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| MATCHED_ENTRY_HOLD|T+1|cash=50000 | 111 | 0.9487 | 0.0438 | 3004.17 | 0.0562 | 34 | 0.4955 | 1.2778 | 0.2009 | 0.3414 | 1.90 | 6 | {'position_limit': 5, 'insufficient_cash': 1} |
| statistical_mc_path|T+3|cash=10000 | 92 | 0.5897 | -0.2737 | 3007.15 | 0.2943 | 57 | 0.3043 | 0.4045 | -0.7449 | 0.6029 | 1.90 | 64 | {'insufficient_cash': 61, 'position_limit': 3} |
| statistical_mc_path|T+3|cash=30000 | 133 | 0.8526 | -0.0483 | 2594.81 | 0.0844 | 45 | 0.3835 | 0.7959 | -0.1904 | 0.4732 | 2.78 | 23 | {'position_limit': 22, 'insufficient_cash': 1} |
| statistical_mc_path|T+3|cash=50000 | 133 | 0.8526 | -0.0189 | 3008.82 | 0.0589 | 45 | 0.3910 | 0.9166 | -0.0782 | 0.4904 | 2.78 | 23 | {'position_limit': 22, 'insufficient_cash': 1} |
| statistical_mc_heuristic_unvalidated|T+3|cash=10000 | 79 | 0.5064 | -0.1559 | 2065.11 | 0.2016 | 57 | 0.4937 | 0.6202 | -0.5150 | 0.7270 | 2.10 | 77 | {'insufficient_cash': 77} |
| statistical_mc_heuristic_unvalidated|T+3|cash=30000 | 124 | 0.7949 | -0.0281 | 3043.80 | 0.0971 | 44 | 0.5242 | 0.8897 | -0.1148 | 0.5649 | 3.31 | 32 | {'position_limit': 32} |
| statistical_mc_heuristic_unvalidated|T+3|cash=50000 | 124 | 0.7949 | 0.0092 | 4048.11 | 0.0775 | 44 | 0.5323 | 1.0361 | 0.0398 | 0.5882 | 3.31 | 32 | {'position_limit': 32} |
| buy_and_hold|T+3|cash=10000 | 145 | 0.1923 | -0.0655 | 1424.97 | 0.1323 | 31 | 0.4069 | 0.8020 | -0.2477 | 0.9550 | 4.83 | 609 | {'insufficient_cash': 116, 'position_limit': 493} |
| buy_and_hold|T+3|cash=30000 | 145 | 0.1923 | 0.0863 | 1808.55 | 0.0526 | 21 | 0.5448 | 1.4934 | 0.4158 | 0.8030 | 4.83 | 609 | {'insufficient_cash': 29, 'position_limit': 580} |
| buy_and_hold|T+3|cash=50000 | 145 | 0.1923 | 0.1256 | 2656.73 | 0.0452 | 21 | 0.5655 | 1.6809 | 0.6437 | 0.8942 | 4.83 | 609 | {'insufficient_cash': 29, 'position_limit': 580} |
| MATCHED_ENTRY_HOLD|T+3|cash=10000 | 62 | 0.3974 | 0.0354 | 1711.54 | 0.1472 | 31 | 0.5323 | 1.1081 | 0.1603 | 0.8582 | 2.14 | 94 | {'insufficient_cash': 89, 'position_limit': 5} |
| MATCHED_ENTRY_HOLD|T+3|cash=30000 | 108 | 0.6923 | 0.0473 | 2291.39 | 0.0692 | 34 | 0.5833 | 1.2515 | 0.2181 | 0.6276 | 3.69 | 48 | {'position_limit': 48} |
| MATCHED_ENTRY_HOLD|T+3|cash=50000 | 108 | 0.6923 | 0.0801 | 2800.51 | 0.0506 | 34 | 0.6019 | 1.4508 | 0.3896 | 0.6572 | 3.69 | 48 | {'position_limit': 48} |
| statistical_mc_path|T+5|cash=10000 | 99 | 0.5183 | -0.1207 | 1620.90 | 0.1578 | 40 | 0.3939 | 0.6678 | -0.4173 | 0.7806 | 2.90 | 92 | {'insufficient_cash': 78, 'position_limit': 14} |
| statistical_mc_path|T+5|cash=30000 | 129 | 0.6754 | -0.0414 | 3158.11 | 0.0999 | 36 | 0.4031 | 0.8598 | -0.1626 | 0.6375 | 3.75 | 62 | {'position_limit': 61, 'insufficient_cash': 1} |
| statistical_mc_path|T+5|cash=50000 | 129 | 0.6754 | -0.0078 | 4115.84 | 0.0775 | 36 | 0.4109 | 0.9726 | -0.0323 | 0.6869 | 3.75 | 62 | {'position_limit': 61, 'insufficient_cash': 1} |
| statistical_mc_heuristic_unvalidated|T+5|cash=10000 | 70 | 0.3665 | -0.0464 | 942.25 | 0.0909 | 44 | 0.5714 | 0.8427 | -0.1809 | 0.8070 | 3.00 | 121 | {'insufficient_cash': 108, 'position_limit': 13} |
| statistical_mc_heuristic_unvalidated|T+5|cash=30000 | 92 | 0.4817 | -0.0131 | 2962.59 | 0.0922 | 36 | 0.5435 | 0.9468 | -0.0539 | 0.7161 | 4.20 | 99 | {'position_limit': 99} |
| statistical_mc_heuristic_unvalidated|T+5|cash=50000 | 92 | 0.4817 | 0.0163 | 3814.58 | 0.0708 | 36 | 0.5543 | 1.0657 | 0.0702 | 0.7799 | 4.20 | 99 | {'position_limit': 99} |
| buy_and_hold|T+5|cash=10000 | 70 | 0.0962 | -0.0231 | 997.06 | 0.0926 | 31 | 0.4000 | 0.8803 | -0.0936 | 0.9302 | 4.67 | 658 | {'insufficient_cash': 56, 'position_limit': 602} |
| buy_and_hold|T+5|cash=30000 | 70 | 0.0962 | 0.0751 | 1331.91 | 0.0397 | 21 | 0.5571 | 1.7544 | 0.3555 | 0.7785 | 4.67 | 658 | {'insufficient_cash': 14, 'position_limit': 644} |
| buy_and_hold|T+5|cash=50000 | 70 | 0.0962 | 0.1011 | 1904.44 | 0.0335 | 21 | 0.5714 | 1.9788 | 0.4988 | 0.8683 | 4.67 | 658 | {'insufficient_cash': 14, 'position_limit': 644} |
| MATCHED_ENTRY_HOLD|T+5|cash=10000 | 55 | 0.2880 | -0.0901 | 1574.22 | 0.1478 | 34 | 0.4182 | 0.6398 | -0.3274 | 0.7751 | 3.67 | 136 | {'insufficient_cash': 56, 'position_limit': 80} |
| MATCHED_ENTRY_HOLD|T+5|cash=30000 | 65 | 0.3403 | -0.0460 | 4691.74 | 0.1422 | 34 | 0.4769 | 0.7826 | -0.1796 | 0.7452 | 4.33 | 126 | {'position_limit': 126} |
| MATCHED_ENTRY_HOLD|T+5|cash=50000 | 65 | 0.3403 | -0.0231 | 6864.55 | 0.1245 | 34 | 0.4923 | 0.8879 | -0.0936 | 0.7863 | 4.33 | 126 | {'position_limit': 126} |

## 五、关键问题（自动汇总，诚实口径）

### Q1 四种策略在 cash=30000 的累计净收益（含 MATCHED_ENTRY_HOLD 匹配入场基准）

- statistical_mc_path|T+1: 累计净收益 -0.0903, 笔数 111, 为正=False
- MATCHED_ENTRY_HOLD|T+1: 累计净收益 0.0162, 笔数 111, 为正=True
- statistical_mc_heuristic_unvalidated|T+1: 累计净收益 -0.0980, 笔数 111, 为正=False
- buy_and_hold|T+1: 累计净收益 0.0975, 笔数 295, 为正=True
- statistical_mc_path|T+3: 累计净收益 -0.0483, 笔数 133, 为正=False
- MATCHED_ENTRY_HOLD|T+3: 累计净收益 0.0473, 笔数 108, 为正=True
- statistical_mc_heuristic_unvalidated|T+3: 累计净收益 -0.0281, 笔数 124, 为正=False
- buy_and_hold|T+3: 累计净收益 0.0863, 笔数 145, 为正=True
- statistical_mc_path|T+5: 累计净收益 -0.0414, 笔数 129, 为正=False
- MATCHED_ENTRY_HOLD|T+5: 累计净收益 -0.0460, 笔数 65, 为正=False
- statistical_mc_heuristic_unvalidated|T+5: 累计净收益 -0.0131, 笔数 92, 为正=False
- buy_and_hold|T+5: 累计净收益 0.0751, 笔数 70, 为正=True

### Q-A 入场过滤是否有价值？（MATCHED_ENTRY_HOLD vs buy_and_hold，两者都持有到 deadline；差异=入场过滤）

- T+1: matched(过滤入场) 0.0162 vs buy_and_hold(无条件) 0.0975 → 差 -0.0813 (matched笔数 111)
- T+3: matched(过滤入场) 0.0473 vs buy_and_hold(无条件) 0.0863 → 差 -0.0390 (matched笔数 108)
- T+5: matched(过滤入场) -0.0460 vs buy_and_hold(无条件) 0.0751 → 差 -0.1211 (matched笔数 65)

### Q-B 止盈止损是否有价值？（statistical_mc_path vs MATCHED_ENTRY_HOLD，相同入场；差异=止盈止损）

- T+1: path(含止盈止损) -0.0903 vs matched(纯持有) 0.0162 → 差 -0.1065
- T+3: path(含止盈止损) -0.0483 vs matched(纯持有) 0.0473 → 差 -0.0955
- T+5: path(含止盈止损) -0.0414 vs matched(纯持有) -0.0460 → 差 0.0046

### Q3 真实组合权益曲线最大回撤（statistical_mc_path，各资金）

- T+1|cash=10000: 最大回撤 2693.27 元 (0.2640), 持续 58 日, 累计收益 -0.2170
- T+1|cash=30000: 最大回撤 3377.32 元 (0.1108), 持续 49 日, 累计收益 -0.0903
- T+1|cash=50000: 最大回撤 4536.35 元 (0.0894), 持续 49 日, 累计收益 -0.0639
- T+3|cash=10000: 最大回撤 3007.15 元 (0.2943), 持续 57 日, 累计收益 -0.2737
- T+3|cash=30000: 最大回撤 2594.81 元 (0.0844), 持续 45 日, 累计收益 -0.0483
- T+3|cash=50000: 最大回撤 3008.82 元 (0.0589), 持续 45 日, 累计收益 -0.0189
- T+5|cash=10000: 最大回撤 1620.90 元 (0.1578), 持续 40 日, 累计收益 -0.1207
- T+5|cash=30000: 最大回撤 3158.11 元 (0.0999), 持续 36 日, 累计收益 -0.0414
- T+5|cash=50000: 最大回撤 4115.84 元 (0.0775), 持续 36 日, 累计收益 -0.0078

### Q4 资金有限且多股同时信号时能否运行（cash=10000）

- T+1: 订单 767, 成交 84, 未成交 {'insufficient_cash': 33}, 资金利用 0.6101
- T+3: 订单 754, 成交 92, 未成交 {'insufficient_cash': 61, 'position_limit': 3}, 资金利用 0.6029
- T+5: 订单 728, 成交 99, 未成交 {'insufficient_cash': 78, 'position_limit': 14}, 资金利用 0.7806

### Q5 跨股票口径修正后 statistical_mc 是否优于 naive

- T+1: mc等权MAE 1.34070 vs naive 1.31195（mc更低=False）; mc方向 0.3537 vs naive 0.2983; 覆盖 mc 0.8034 vs naive 0.0260
- T+3: mc等权MAE 2.20252 vs naive 2.08396（mc更低=False）; mc方向 0.4195 vs naive 0.1747; 覆盖 mc 0.8517 vs naive 0.0103
- T+5: mc等权MAE 3.01385 vs naive 2.79620（mc更低=False）; mc方向 0.4333 vs naive 0.1238; 覆盖 mc 0.8429 vs naive 0.0036

### Q6 是否具备接入 ML 公平对比的基础

- 结论: **PRELIMINARY_ONLY** — 研究可信度已修正，但样本/区间/股票数有限、方向准确率<50%、策略未稳定跑赢被动；可作为 ML 公平对比的基础，但结论仍属初步，需扩池扩历史并严格 OOS 选参。

---
> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。