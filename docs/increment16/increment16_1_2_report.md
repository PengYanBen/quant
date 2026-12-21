# Increment 16.1.2 · 回测最终成交一致性 + 公司行为 Fail-Closed + 策略归因（RESEARCH / HISTORICAL_REPLAY）

- run_id: `rsrch_18c531d04fc943a6` | 快照: `snap_c993d9e4cb183573cd9f` | 策略版本: `inc16_1_2_strat_v4` | 成本版本: `cn_a_share_v2` | schema: `inc16_1_2_research_v4`
- 股票池: 15（qfq 15，raw可成交 15，公司行为可验证 11）| 周期 [1, 3, 5] | mc_sims 500 | 资金 [10000.0, 30000.0, 50000.0] | 持仓上限 5
- 策略: ['statistical_mc_path', 'MATCHED_ENTRY_HOLD', 'statistical_mc_heuristic_unvalidated', 'rolling_unconditional_hold', 'passive_buy_and_hold']
- 隔离: ['RESEARCH', 'HISTORICAL_REPLAY'] | 写正式库: False | OOS/ELIGIBLE: False

## 策略与时间口径定义

- **statistical_mc_path**：模型择时：预测区间入场过滤 + 路径极值分位止盈止损；退出于 max(t+h,t+2)
- **MATCHED_ENTRY_HOLD**：匹配入场持有：与 path 相同入场过滤，无止损止盈，持有到 deadline
- **statistical_mc_heuristic_unvalidated**：终点 P10/P75 启发式止盈止损（未验证）
- **rolling_unconditional_hold**：滚动无条件持有：每个样本无条件入场、纯时间退出（原 buy_and_hold 更名）
- **passive_buy_and_hold**：真正被动买入持有：研究起点等权建仓全部可执行股票，持有至期末

**时间口径**：
- prediction_label_date: 预测目标日 t+h（准确性评价用）
- entry_date: 实际成交日 t+1（次日开盘）
- earliest_exit_date: T+1 最早可卖日 = 成交日次一交易日
- deadline_date: 计划退出日 = max(t+h, t+2)
- T+1_note: T+1：预测目标日 t+1 == 入场日，当日不可卖 → 退出顺延 t+2；标记 NOT_DIRECTLY_COMPARABLE（不冒充 T+1 预测收益）
- T+3/T+5_note: 退出于预测目标日 t+h（自成交日 t+1 起持有 h-1 交易日）；与预测窗口差 1 日（执行滞后），报告已标注

## 一、数据质量（qfq / raw 身份 / 公司行为 Fail-Closed / 内容哈希）

| 代码 | qfq | raw状态 | raw源 | raw复权 | 公司行为状态 | 条数 | 覆盖OK | 公司行为内容哈希 | qfq哈希 | raw哈希 |
|---|---|---|---|---|---|---|---|---|---|---|
| 600000 | True | VERIFIED_RAW | sina | none | VERIFIED | 26 | True | d70b534855a5e3da | 0eaf4dd290c5a67c | 8fc9f1ea2c2f6f2b |
| 600036 | True | VERIFIED_RAW | sina | none | CORPORATE_ACTIONS_UNVERIFIED | 25 | True | f5a8848fddad97cc | 1996f854d781eb7f | b1cf5ae103264dd6 |
| 600519 | True | VERIFIED_RAW | eastmoney |  | CORPORATE_ACTIONS_UNVERIFIED | 28 | True | 5e6c7dfedbd7512b | b0162d427395dd85 | 9a3fb43753da72c8 |
| 601398 | True | VERIFIED_RAW | eastmoney |  | VERIFIED | 23 | True | daa030b04a34e5b7 | c36185afba83754f | 4bce47171cce49a1 |
| 601288 | True | VERIFIED_RAW | eastmoney |  | VERIFIED | 19 | True | f4de671df47980d5 | a43a5988e052bbd7 | 061dcff17907aa35 |
| 601318 | True | VERIFIED_RAW | eastmoney |  | VERIFIED | 39 | True | 6f9aa909e1def2dd | 08083a54502c287b | 9b08a4fcb5c55305 |
| 600030 | True | VERIFIED_RAW | sina | none | CORPORATE_ACTIONS_UNVERIFIED | 26 | True | d4911e824cfce7dc | d48a47e878dfd420 | faa9ac1ed28b586f |
| 601012 | True | VERIFIED_RAW | eastmoney |  | VERIFIED | 13 | True | acd22d06b448947c | 9b712a9be0cbf543 | c19e74519bbbced3 |
| 600276 | True | VERIFIED_RAW | sina | none | VERIFIED | 27 | True | c258242b8b8817a4 | 5bc0a5e46ebb24a4 | ba22550d3569fc9b |
| 600887 | True | VERIFIED_RAW | sina | none | VERIFIED | 31 | True | 1e8ee90377e1e67e | 74514746ccfea8b4 | 47a744a95530c655 |
| 601088 | True | VERIFIED_RAW | sina | none | VERIFIED | 21 | True | f9027f8af689c15a | 25e5595a3a14091d | 79627e726e0a1769 |
| 600900 | True | VERIFIED_RAW | sina | none | VERIFIED | 25 | True | 3f67c007b22082a9 | ce1e158f2063bc71 | 9e62b8e8aaac0170 |
| 601899 | True | VERIFIED_RAW | sina | none | CORPORATE_ACTIONS_UNVERIFIED | 23 | True | 20756091591cfa51 | cdfcf4f439618080 | dd9f3454ecaec4ca |
| 600028 | True | VERIFIED_RAW | sina | none | VERIFIED | 50 | True | 616f136c49125654 | 054125ba6f627b9d | 39610d6a5c4682ec |
| 601857 | True | VERIFIED_RAW | eastmoney |  | VERIFIED | 38 | True | a4323b34cee5bc96 | b1d3eb98b70658a7 | d31a3e1f3e6ba9d7 |

**成交被阻断/跳过（raw 身份 / 公司行为 fail-closed）：**

| 代码 | 阶段 | 原因 |
|---|---|---|
| 600036 | execution | corporate_actions_unverified:parse_errors:1 |
| 600519 | execution | corporate_actions_unverified:parse_errors:1 |
| 600030 | execution | corporate_actions_unverified:parse_errors:1 |
| 601899 | execution | corporate_actions_unverified:parse_errors:1 |

## 二、预测准确性 v2（股票等权 MAE/方向/区间 + 池化覆盖）

| 模型\周期 | n | 等权MAE | 等权方向 | 等权Cov80 | 池化Cov80 | 等权宽度 | 等权相对宽度 | 等权Pinball |
|---|---|---|---|---|---|---|---|---|
| statistical_mc T+1 | 885 | 1.34070 | 0.3537 | 0.8034 | 0.8034 | 4.045 | 0.03882 | 0.47643 |
| statistical_mc T+3 | 870 | 2.20252 | 0.4195 | 0.8517 | 0.8517 | 7.537 | 0.07359 | 0.78132 |
| statistical_mc T+5 | 840 | 3.01385 | 0.4333 | 0.8429 | 0.8429 | 10.003 | 0.09650 | 1.05361 |
| naive T+1 | 885 | 1.31195 | 0.2983 | 0.0260 | 0.0260 | 0.000 | 0.00000 | 0.65597 |
| naive T+3 | 870 | 2.08396 | 0.1747 | 0.0103 | 0.0103 | 0.000 | 0.00000 | 1.04198 |
| naive T+5 | 840 | 2.79620 | 0.1238 | 0.0036 | 0.0036 | 0.000 | 0.00000 | 1.39810 |

## 三、策略触发率（订单路径，无资金约束；含期末未成交 OPEN_AT_END）

| 策略\周期 | 成交单 | 实际TP率 | 实际SL率 | 时间退出率 | 期末未平仓 | 跌停阻断 | 停牌阻断 | 预测TP概率 |
|---|---|---|---|---|---|---|---|---|
| statistical_mc_path|T+1 | 91 | 0.2527 | 0.7253 | 0.0220 | 1 | 0 | 0 | UNVALIDATED |
| statistical_mc_heuristic_unvalidated|T+1 | 91 | 0.3297 | 0.5385 | 0.1319 | 1 | 0 | 0 | UNVALIDATED |
| rolling_unconditional_hold|T+1 | 643 | 0.0000 | 0.0000 | 1.0000 | 6 | 0 | 0 | UNVALIDATED |
| MATCHED_ENTRY_HOLD|T+1 | 91 | 0.0000 | 0.0000 | 1.0000 | 1 | 0 | 0 | UNVALIDATED |
| statistical_mc_path|T+3 | 124 | 0.2903 | 0.6371 | 0.0726 | 1 | 0 | 0 | UNVALIDATED |
| statistical_mc_heuristic_unvalidated|T+3 | 124 | 0.3145 | 0.3145 | 0.3710 | 1 | 0 | 0 | UNVALIDATED |
| rolling_unconditional_hold|T+3 | 632 | 0.0000 | 0.0000 | 1.0000 | 6 | 0 | 0 | UNVALIDATED |
| MATCHED_ENTRY_HOLD|T+3 | 123 | 0.0000 | 0.0000 | 1.0000 | 2 | 0 | 0 | UNVALIDATED |
| statistical_mc_path|T+5 | 155 | 0.3097 | 0.5677 | 0.1226 | 0 | 0 | 0 | UNVALIDATED |
| statistical_mc_heuristic_unvalidated|T+5 | 155 | 0.3742 | 0.2839 | 0.3419 | 0 | 0 | 0 | UNVALIDATED |
| rolling_unconditional_hold|T+5 | 610 | 0.0000 | 0.0000 | 1.0000 | 6 | 0 | 0 | UNVALIDATED |
| MATCHED_ENTRY_HOLD|T+5 | 155 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 | 0 | UNVALIDATED |

## 四、组合策略评价（共享现金池、整手、T+1、停牌跌停、公司行为、每日 MTM；含提前释放资金再投资效应）

| 策略\周期\资金 | 成交笔 | 期末未平仓 | 成交率 | 累计净收益 | 最大回撤(元) | 回撤% | 回撤持续(日) | 胜率 | 盈亏比 | 资金利用 | 平均持仓 | 未成交 | 未成交原因 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| statistical_mc_path|T+1|cash=10000 | 68 | 1 | 0.7500 | -0.0837 | 1451.61 | 0.1379 | 47 | 0.2647 | 0.5554 | 0.4638 | 1.19 | 23 | {'insufficient_cash': 23} |
| statistical_mc_path|T+1|cash=30000 | 88 | 1 | 0.9674 | -0.0434 | 2092.61 | 0.0683 | 46 | 0.3182 | 0.5938 | 0.2594 | 1.52 | 3 | {'position_limit': 3} |
| statistical_mc_path|T+1|cash=50000 | 88 | 1 | 0.9674 | -0.0197 | 3049.72 | 0.0590 | 30 | 0.3636 | 0.7603 | 0.2758 | 1.52 | 3 | {'position_limit': 3} |
| statistical_mc_heuristic_unvalidated|T+1|cash=10000 | 67 | 1 | 0.7391 | -0.0654 | 1191.45 | 0.1146 | 47 | 0.3582 | 0.6794 | 0.4546 | 1.17 | 24 | {'insufficient_cash': 24} |
| statistical_mc_heuristic_unvalidated|T+1|cash=30000 | 88 | 1 | 0.9674 | -0.0503 | 2283.36 | 0.0746 | 39 | 0.4091 | 0.6340 | 0.2594 | 1.52 | 3 | {'position_limit': 3} |
| statistical_mc_heuristic_unvalidated|T+1|cash=50000 | 88 | 1 | 0.9674 | -0.0256 | 2928.00 | 0.0571 | 39 | 0.4091 | 0.7751 | 0.2755 | 1.52 | 3 | {'position_limit': 3} |
| rolling_unconditional_hold|T+1|cash=10000 | 268 | 3 | 0.4176 | -0.1930 | 2566.45 | 0.2413 | 31 | 0.3657 | 0.6827 | 0.9385 | 4.57 | 378 | {'insufficient_cash': 273, 'position_limit': 105} |
| rolling_unconditional_hold|T+1|cash=30000 | 290 | 5 | 0.4545 | 0.0975 | 2750.15 | 0.0774 | 21 | 0.5103 | 1.2936 | 0.8262 | 5.00 | 354 | {'position_limit': 354} |
| rolling_unconditional_hold|T+1|cash=50000 | 290 | 5 | 0.4545 | 0.1610 | 3988.08 | 0.0647 | 21 | 0.5483 | 1.4607 | 0.9240 | 5.00 | 354 | {'position_limit': 354} |
| MATCHED_ENTRY_HOLD|T+1|cash=10000 | 69 | 1 | 0.7609 | 0.0882 | 664.73 | 0.0600 | 34 | 0.4493 | 1.2933 | 0.5241 | 1.20 | 22 | {'insufficient_cash': 22} |
| MATCHED_ENTRY_HOLD|T+1|cash=30000 | 88 | 1 | 0.9674 | 0.0608 | 1240.03 | 0.0381 | 34 | 0.5114 | 1.5927 | 0.2594 | 1.52 | 3 | {'position_limit': 3} |
| MATCHED_ENTRY_HOLD|T+1|cash=50000 | 88 | 1 | 0.9674 | 0.0849 | 1511.02 | 0.0277 | 30 | 0.5227 | 1.8859 | 0.2758 | 1.52 | 3 | {'position_limit': 3} |
| statistical_mc_path|T+3|cash=10000 | 73 | 1 | 0.5920 | -0.0575 | 904.74 | 0.0876 | 55 | 0.3151 | 0.7755 | 0.5006 | 1.49 | 51 | {'insufficient_cash': 49, 'position_limit': 2} |
| statistical_mc_path|T+3|cash=30000 | 108 | 1 | 0.8720 | 0.0022 | 1323.33 | 0.0424 | 45 | 0.3889 | 1.0092 | 0.3821 | 2.25 | 16 | {'position_limit': 16} |
| statistical_mc_path|T+3|cash=50000 | 108 | 1 | 0.8720 | 0.0259 | 1943.04 | 0.0368 | 21 | 0.3981 | 1.1637 | 0.3980 | 2.25 | 16 | {'position_limit': 16} |
| statistical_mc_heuristic_unvalidated|T+3|cash=10000 | 64 | 1 | 0.5200 | 0.0011 | 796.83 | 0.0757 | 51 | 0.5156 | 1.0044 | 0.6152 | 1.80 | 60 | {'insufficient_cash': 60} |
| statistical_mc_heuristic_unvalidated|T+3|cash=30000 | 100 | 1 | 0.8080 | 0.0225 | 1622.15 | 0.0511 | 35 | 0.5300 | 1.1296 | 0.4557 | 2.68 | 24 | {'position_limit': 24} |
| statistical_mc_heuristic_unvalidated|T+3|cash=50000 | 100 | 1 | 0.8080 | 0.0502 | 2491.19 | 0.0466 | 35 | 0.5400 | 1.3052 | 0.4787 | 2.68 | 24 | {'position_limit': 24} |
| rolling_unconditional_hold|T+3|cash=10000 | 145 | 0 | 0.2273 | -0.0655 | 1424.97 | 0.1323 | 31 | 0.4069 | 0.8020 | 0.9550 | 4.83 | 493 | {'insufficient_cash': 87, 'position_limit': 406} |
| rolling_unconditional_hold|T+3|cash=30000 | 145 | 0 | 0.2273 | 0.0863 | 1808.55 | 0.0526 | 21 | 0.5448 | 1.4934 | 0.8030 | 4.83 | 493 | {'position_limit': 493} |
| rolling_unconditional_hold|T+3|cash=50000 | 145 | 0 | 0.2273 | 0.1256 | 2656.73 | 0.0452 | 21 | 0.5655 | 1.6809 | 0.8942 | 4.83 | 493 | {'position_limit': 493} |
| MATCHED_ENTRY_HOLD|T+3|cash=10000 | 56 | 1 | 0.4560 | 0.1317 | 620.86 | 0.0526 | 17 | 0.5536 | 1.8889 | 0.7362 | 1.95 | 68 | {'insufficient_cash': 65, 'position_limit': 3} |
| MATCHED_ENTRY_HOLD|T+3|cash=30000 | 87 | 2 | 0.7120 | 0.1154 | 1084.10 | 0.0320 | 13 | 0.6207 | 2.0900 | 0.5180 | 3.05 | 36 | {'position_limit': 36} |
| MATCHED_ENTRY_HOLD|T+3|cash=50000 | 87 | 2 | 0.7120 | 0.1432 | 1650.59 | 0.0291 | 13 | 0.6437 | 2.4179 | 0.5446 | 3.05 | 36 | {'position_limit': 36} |
| statistical_mc_path|T+5|cash=10000 | 82 | 0 | 0.5290 | 0.0005 | 1269.08 | 0.1140 | 38 | 0.4634 | 1.0020 | 0.6722 | 2.30 | 73 | {'insufficient_cash': 72, 'position_limit': 1} |
| statistical_mc_path|T+5|cash=30000 | 110 | 0 | 0.7097 | -0.0102 | 3126.73 | 0.0963 | 35 | 0.4273 | 0.9545 | 0.5514 | 3.25 | 45 | {'position_limit': 45} |
| statistical_mc_path|T+5|cash=50000 | 110 | 0 | 0.7097 | 0.0246 | 4208.64 | 0.0766 | 35 | 0.4273 | 1.1131 | 0.5910 | 3.25 | 45 | {'position_limit': 45} |
| statistical_mc_heuristic_unvalidated|T+5|cash=10000 | 62 | 0 | 0.4000 | 0.1519 | 753.03 | 0.0621 | 20 | 0.6452 | 2.2134 | 0.7840 | 2.68 | 93 | {'insufficient_cash': 88, 'position_limit': 5} |
| statistical_mc_heuristic_unvalidated|T+5|cash=30000 | 83 | 0 | 0.5355 | 0.0349 | 2457.24 | 0.0744 | 37 | 0.5904 | 1.2012 | 0.6450 | 3.78 | 72 | {'position_limit': 72} |
| statistical_mc_heuristic_unvalidated|T+5|cash=50000 | 83 | 0 | 0.5355 | 0.0689 | 3409.99 | 0.0609 | 17 | 0.5904 | 1.4089 | 0.6956 | 3.78 | 72 | {'position_limit': 72} |
| rolling_unconditional_hold|T+5|cash=10000 | 70 | 0 | 0.1136 | -0.0231 | 997.06 | 0.0926 | 31 | 0.4000 | 0.8803 | 0.9302 | 4.67 | 546 | {'insufficient_cash': 42, 'position_limit': 504} |
| rolling_unconditional_hold|T+5|cash=30000 | 70 | 0 | 0.1136 | 0.0751 | 1331.91 | 0.0397 | 21 | 0.5571 | 1.7544 | 0.7785 | 4.67 | 546 | {'position_limit': 546} |
| rolling_unconditional_hold|T+5|cash=50000 | 70 | 0 | 0.1136 | 0.1011 | 1904.44 | 0.0335 | 21 | 0.5714 | 1.9788 | 0.8683 | 4.67 | 546 | {'position_limit': 546} |
| MATCHED_ENTRY_HOLD|T+5|cash=10000 | 60 | 0 | 0.3871 | -0.0520 | 1471.02 | 0.1352 | 37 | 0.4667 | 0.7372 | 0.7784 | 4.00 | 95 | {'insufficient_cash': 27, 'position_limit': 68} |
| MATCHED_ENTRY_HOLD|T+5|cash=30000 | 62 | 0 | 0.4000 | -0.0024 | 3439.72 | 0.1036 | 34 | 0.4839 | 0.9851 | 0.7221 | 4.13 | 93 | {'position_limit': 93} |
| MATCHED_ENTRY_HOLD|T+5|cash=50000 | 62 | 0 | 0.4000 | 0.0196 | 5378.46 | 0.0961 | 34 | 0.4839 | 1.1266 | 0.7543 | 4.13 | 93 | {'position_limit': 93} |

## 五、配对单笔评价（P1-04：相同入场/股数/成本，不重分配资金；仅双方都成交样本→数量一致）

| 周期 | 配对数 | path均净收益 | 持有均净收益 | 均差(path-持有) | path胜率 | 持有胜率 | 胜率变化 | path最大亏损 | 持有最大亏损 | path持有日 | 持有持有日 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T+1 | 91 | -0.002191 | 0.004886 | -0.007077 | 0.3516 | 0.5385 | -0.1869 | -0.077320 | -0.059024 | 1.00 | 1.00 |
| T+3 | 123 | -0.000258 | 0.007240 | -0.007498 | 0.3902 | 0.6098 | -0.2196 | -0.077320 | -0.098892 | 1.22 | 2.00 |
| T+5 | 155 | 0.000912 | 0.007096 | -0.006184 | 0.4387 | 0.5935 | -0.1548 | -0.078318 | -0.155525 | 1.82 | 4.00 |

## 六、真正被动买入持有基准（P1-05：研究起点等权建仓全部可执行股票、持有至期末）

| 资金 | 建仓日 | 期末日 | 股票数 | 累计净收益 | 最大回撤(元) | 回撤% | 期末未平仓 |
|---|---|---|---|---|---|---|---|
| cash=10000 | 2026-09-21 | 2026-12-21 | 11 | 0.1497 | 759.00 | 0.0632 | 1 |
| cash=30000 | 2026-09-21 | 2026-12-21 | 11 | 0.0374 | 2760.00 | 0.0816 | 3 |
| cash=50000 | 2026-09-21 | 2026-12-21 | 11 | 0.1023 | 2457.40 | 0.0430 | 6 |

## 七、关键问题（自动汇总，诚实口径）

### 四策略累计净收益（cash=30000）

- statistical_mc_path|T+1: 累计净收益 -0.0434, 成交笔 88, 期末未平仓 1, 为正=False
- MATCHED_ENTRY_HOLD|T+1: 累计净收益 0.0608, 成交笔 88, 期末未平仓 1, 为正=True
- statistical_mc_heuristic_unvalidated|T+1: 累计净收益 -0.0503, 成交笔 88, 期末未平仓 1, 为正=False
- rolling_unconditional_hold|T+1: 累计净收益 0.0975, 成交笔 290, 期末未平仓 5, 为正=True
- statistical_mc_path|T+3: 累计净收益 0.0022, 成交笔 108, 期末未平仓 1, 为正=True
- MATCHED_ENTRY_HOLD|T+3: 累计净收益 0.1154, 成交笔 87, 期末未平仓 2, 为正=True
- statistical_mc_heuristic_unvalidated|T+3: 累计净收益 0.0225, 成交笔 100, 期末未平仓 1, 为正=True
- rolling_unconditional_hold|T+3: 累计净收益 0.0863, 成交笔 145, 期末未平仓 0, 为正=True
- statistical_mc_path|T+5: 累计净收益 -0.0102, 成交笔 110, 期末未平仓 0, 为正=False
- MATCHED_ENTRY_HOLD|T+5: 累计净收益 -0.0024, 成交笔 62, 期末未平仓 0, 为正=False
- statistical_mc_heuristic_unvalidated|T+5: 累计净收益 0.0349, 成交笔 83, 期末未平仓 0, 为正=True
- rolling_unconditional_hold|T+5: 累计净收益 0.0751, 成交笔 70, 期末未平仓 0, 为正=True

### Q-A 入场过滤价值（MATCHED_ENTRY_HOLD vs rolling_unconditional_hold，都持有到 deadline）

- T+1: matched 0.0608 vs rolling 0.0975 → 差 -0.0367
- T+3: matched 0.1154 vs rolling 0.0863 → 差 0.0291
- T+5: matched -0.0024 vs rolling 0.0751 → 差 -0.0775

### Q-B 止盈止损价值（**组合口径** path vs matched；含资金再投资效应，勿当纯止盈止损贡献）

- T+1: path -0.0434 vs matched 0.0608 → 差 -0.1043
- T+3: path 0.0022 vs matched 0.1154 → 差 -0.1131
- T+5: path -0.0102 vs matched -0.0024 → 差 -0.0078

### Q-Paired 止盈止损单笔价值（配对，干净口径）

- T+1: 配对数 91; path 均净收益 -0.002191 vs 持有 0.004886; 均差 -0.007077; 胜率变化 -0.1869
- T+3: 配对数 123; path 均净收益 -0.000258 vs 持有 0.007240; 均差 -0.007498; 胜率变化 -0.2196
- T+5: 配对数 155; path 均净收益 0.000912 vs 持有 0.007096; 均差 -0.006184; 胜率变化 -0.1548

### Q-Passive 真正被动买入持有（cash=30000）

- T+1: passive 累计净收益 0.0374 (回撤 0.0816)
- T+3: passive 累计净收益 0.0374 (回撤 0.0816)
- T+5: passive 累计净收益 0.0374 (回撤 0.0816)

### Q5 跨股票口径修正后 statistical_mc vs naive（股票等权）

- T+1: mc等权MAE 1.34070 vs naive 1.31195（mc更低=False）; 等权Cov80 mc 0.8034 vs naive 0.0260; 等权Pinball mc 0.47643 vs naive 0.65597
- T+3: mc等权MAE 2.20252 vs naive 2.08396（mc更低=False）; 等权Cov80 mc 0.8517 vs naive 0.0103; 等权Pinball mc 0.78132 vs naive 1.04198
- T+5: mc等权MAE 3.01385 vs naive 2.79620（mc更低=False）; 等权Cov80 mc 0.8429 vs naive 0.0036; 等权Pinball mc 1.05361 vs naive 1.39810

### Q6 就绪度

- 结论: **PRELIMINARY_ONLY** — 口径/门禁已统一，可作 ML 受控对比基础；但样本/区间/股票数有限、方向<50%、策略未稳定跑赢被动，仍需扩池扩历史+严格 OOS 选参。

---
> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。