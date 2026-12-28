# 核心交易字段诊断与历史验证记录

- 更新日期：2026-12-28
- 适用代码基线：`main`，本轮日期契约/字段诊断修复
- 真实回放：`hist_oos_20261228T091157Z/600000`
- 对照回放：`hist_oos_20261228T051214Z/600000`

> 本文只解释后端已有结果为何缺失，以及历史数据能否补证。诊断层不计算买价、卖价、股数或收益；所有数值仍来自模型、买卖求解器、费用公式和真实回放。状态含义：`VERIFIED` 已通过规定验证；`ESTIMATED` 有后端估算值但不是保证；`BLOCKED` 当前不能作为正式建议；`NOT_AVAILABLE` 确实没有数据；`INSUFFICIENT_EVIDENCE` 样本或证据不足。

## 1. 十五个核心字段诊断表

下表“当前计数”来自 600000 的 21,545 条决策（4,309 个样本 × 5 个风险口径）。不同决策可能同时有多个独立阻断；首道批准门计数与字段原因计数不能直接相加。

| 字段 | 上游来源 | 当前状态 / reason_code | 缺失或阻断位置 | 能否用历史 Walk-forward 验证 | 解锁所需证据 |
|---|---|---|---|---|---|
| `reasonable_buy_low` | `decision_builder.build_buy` 的 `buy_low`；入场规则验证结果 | 19,035 条可行买入为 `INSUFFICIENT_EVIDENCE / ENTRY_LOW_NOT_VALIDATED`；2,510 条风险失败分别继承 MAE 原因 | 入场下限独立验证门禁；不是 UI 推算 | 可以，正在使用候选价触达、次日开盘成交、MAE/MFE、费用后净收益做时间分段验证 | 前 60% selection 选规则，后 40% holdout 满足成交数、事件数、正收益、相对最高买价改善和 MAE 约束；正式写入还必须是 raw 口径 |
| `max_acceptable_buy_price` | `formulas` 买入求解器 `buy_high` | 19,035 条风险 OK 且买入可行的决策有后端估算值（含 6,390 条 T+1，其卖出另被阻断）；2,510 条因 MAE 证据缺失阻断：1,824 `MAE_SAMPLE_INSUFFICIENT`、502 `MAE_EVIDENCE_MISSING`、184 `MAE_VERSION_INCONSISTENT` | 风险样本门禁先于求解器；求解器 trace 记录候选价约束 | 可回放其成交率、MAE、净收益，但“最高可接受”是求解结果，不等于已验证可盈利买价 | 同模型/周期/制品/MAE 版本的成熟样本；若求解失败还需 `solve_trace.rejection_counts` 中的具体约束解除 |
| `preferred_entry_price` | 已验证入场区间/首选价；当前没有 `validated_entry_low` | 19,035 条为 `ENTRY_LOW_NOT_VALIDATED`；2,510 条继承 MAE 原因 | 依赖已验证买入下限，禁止从最高价或区间中点编造 | 可以，必须随入场规则一起验证 | 已验证的区间与首选挂单规则；不能由浏览器取整或自行折价 |
| `order_shares` | 后端按计划资金、买价、整手和费用求解 | 批准决策有估算股数；2,510 条继承 MAE 阻断 | 风险门禁，其后才是资金/整手/费用约束 | 可通过组合回放核对实际委托、成交和资金占用 | 可行买价、合法 100 股整数手、足够资金和订单成本校验 |
| `take_profit_1` | `formulas.build_exit_plan`，P75 终点情景与风险参数 | T+2/T+3 批准决策为 `ESTIMATED / TP1_SCENARIO_UNVERIFIED`；T+1 为 `BLOCKED_HORIZON_T1`；上游风险失败为 `BLOCKED_BY_ENTRY`，并保留 `upstream_reason_code` | 先过买入与日期契约，再谈止盈；TP1 数值存在不代表盘中触达 | 可以验证触达率、成交率、同 bar 止损优先的路径假设和净收益 | 独立样本中的路径触达/成交证据；当前只作为后端情景价，不宣称已验证成交 |
| `take_profit_2` | `build_exit_plan` 的 P90 终点情景 | 12,645 条保留专业审计数值但普通模式隐藏：`BLOCKED / TP2_TOUCH_EVIDENCE_INSUFFICIENT`；T+1/上游失败另有对应阻断 | TP2 独立触达与净收益验证，不能因数值非空就展示为正式建议 | 可以；本轮已比较整仓 TP1/TP2、50/50、50/30/20 | 独立 Holdout 的 TP2 触达、成交、路径顺序、净收益优势；当前未激活 |
| `stop_loss_price` | 后端风险模型/`stop_ref` | T+2/T+3 批准决策为 `ESTIMATED / STOP_LOSS_RISK_ESTIMATE`；T+1 与上游失败分别阻断 | 风险估计和买入成本必须先存在 | 可验证止损触发、跳空、滑点和最大不利路径 | 同身份 MAE/MFE 与真实路径；跳空/跌停时仍可能无法按止损价成交 |
| `time_exit_date` | 预测目标日、入场日和交易日历 | T+2/T+3 对齐时为 `ESTIMATED / EXIT_DATE_FROM_MATCHING_DISTRIBUTION`；T+1 为 `BLOCKED_HORIZON_T1`；日期不一致为 `EXIT_DISTRIBUTION_MISMATCH` | `estimate_service` / `historical_oos` 日期契约；拒绝借用其他目标日分布 | 可以用成熟 K 线核对目标日、停牌和实际退出 | 计划退出日必须等于预测目标日；实际提前止损与到期退出分开记录 |
| `exit_tranches.recommended_ratio` | `build_exit_plan.exit_tranches`；历史分批策略验证 | 21,545 条均为 `BLOCKED / EXIT_RATIO_NOT_VALIDATED`，`recommended_ratio=null` | 卖出方式独立 Holdout 验证及“对应入场规则也已验证”联动门禁 | 可以；本轮已实现 selection/Holdout 比较，但未达到正式激活条件 | 前 60% 选策略、后 40% 确认正收益和相对整仓 TP1 优势；raw 口径、足够成交样本、对应入场规则通过验证 |
| `scenario_pnl` | `build_exit_plan` 的 P10/P50/P90 终点情景、股数和费用 | 有买入且日期匹配时为 `ESTIMATED / SCENARIO_PNL_WITH_MODEL_COSTS`；T+1 为 `BLOCKED_HORIZON_T1`；1,710 条上游失败为 `BLOCKED_BY_ENTRY` | 买入股数/成本、匹配目标日分布；不是概率加权期望 | 可用实际路径评价情景兑现，但不能把终点情景当作真实成交 | 可行买入、匹配退出分布、完整费用与股数；无成交历史不代表这些情景已实现 |
| `net_profit_breakdown` | `formulas.order_buy_cost/order_sell_proceeds` | 与 `scenario_pnl` 相同：日期匹配且买入存在时估算；T+1 7,190 条、上游失败 1,710 条阻断 | 费用配置、双边订单和股数；费用缺失时不能给可靠净收益 | 可用回放真实订单复核佣金、印花税、过户费、滑点 | 明确费用版本与双边订单；估算成本必须标记 `estimated_default`，不能冒充券商实际交割单 |
| `expected_net_return` | 需要完整预测分布或已验证情景概率 | 21,545 条均为 `BLOCKED / EXPECTED_RETURN_DISTRIBUTION_INSUFFICIENT` | 只有 P10/P50/P90，没有完整概率分布/可靠权重；P50 被改标为“中性情景”，不再冒充期望 | 只有积累校准和样本外分布后才可能验证 | 完整分布或经独立验证的情景概率；不能把 P50 净收益、胜率或历史平均收益直接当作期望收益 |
| `risk.mae` | 因果历史路径统计，按模型/周期/制品/风险分位和版本绑定 | 1,824 `MAE_SAMPLE_INSUFFICIENT`；502 `MAE_EVIDENCE_MISSING`；184 `MAE_VERSION_INCONSISTENT` | `historical_oos` 风险样本身份、版本和最小样本数 20 | 本身就是历史路径证据，但必须严格按预测日之前已成熟标签计算 | 至少 20 个同身份、同周期、同计算版本样本；缺失数量见 `sample_count` |
| `oos.sample_count` | 生产/OOS 证据聚合；历史 replay 单独计数 | 21,545 条为 `INSUFFICIENT_EVIDENCE / OOS_SAMPLE_INSUFFICIENT`；`historical_replay_sample_count` 另列 | 历史 replay 不自动升级为生产前向 OOS | Walk-forward 可提供研究证据，但不能冒充生产前向 OOS | 同模型、周期、制品且标签成熟的严格 PIT 前向样本 |
| `calibration.status` | 校准器/制品状态 | 21,545 条为 `INSUFFICIENT_EVIDENCE / CALIBRATION_NOT_VALIDATED`；当前为未校准历史回放 | 独立校准证据门禁；名义 P10–P90 不保证 80% 覆盖 | 可用独立时间 Holdout 检查覆盖率和区间宽度 | 同身份、同周期、未过期的独立校准结果；不能用同一批样本拟合又宣称验证 |

完整机器可读结构在每个周期响应的 `field_status` 与 `blocked_fields` 中。每项至少包含 `status`、`reason_code`、`message_zh`、`required_evidence`，部分还包含 `upstream_reason_code`、`sample_count`、日期契约和 `value_visible_simple`。

## 2. A 股日期与 T+1/T+2/T+3 的正确含义

设基准预测日为 `T`：

| 预测周期 | 预测目标日 | 计划入场 | 最早可卖 | 计划退出与预测分布 | 持有期口径 |
|---|---|---|---|---|---|
| T+1 | 下一交易日 | T+1 | **T+2** | T+1 收盘预测不能作为 T+2 卖出分布；当前阻断 | 同日买入不可卖，不能把 T+1 当退出日 |
| T+2 | T+2 | T+1 | T+2 | 计划退出 T+2，与目标日一致 | 约 1 个交易日 |
| T+3 | T+3 | T+1 | T+2 | 计划退出 T+3，与目标日一致 | 约 2 个交易日 |

这里的 `holding_horizon` 是可交易退出序号差（`horizon - 1`），不是自然日，也不等于每笔实际持仓天数。实际交易可能因止损、跳空或提前退出而早于计划日期。

旧样本缓存缺少 `prediction_target_date`，曾导致 T+2/T+3 的计划退出日与目标日无法核对。本轮加入 `hist_sample_date_contract_v2`；旧缓存会自动重新 enrich，决策缓存 key 也加入日期契约与诊断版本。

## 3. 600000 为什么旧回放是 0 批准

旧运行：`hist_oos_20261228T051214Z`。首道终止门分布：

| 首道原因 | 决策数 | 真实含义 |
|---|---:|---|
| `EXIT_DISTRIBUTION_MISMATCH` | 12,645 | 旧缓存的 `prediction_target_date=None`，并非卖出分布本身一定无效 |
| `BLOCKED_HORIZON_T1` | 6,390 | T+1 买入后不能同日卖出，属于正确阻断 |
| `MAE_SAMPLE_INSUFFICIENT` | 1,824 | 同身份/版本风险样本不足 |
| `MAE_EVIDENCE_MISSING` | 502 | 没有可用历史风险证据 |
| `MAE_VERSION_INCONSISTENT` | 184 | MAE 计算版本不一致 |
| **批准** | **0** | 12,645 个本可匹配的 T+2/T+3 全被旧日期缓存误阻断 |


### 3.1 按模型统计首道批准门

| 模型 | 批准 | BLOCKED_HORIZON_T1 | MAE_SAMPLE_INSUFFICIENT | MAE_EVIDENCE_MISSING | MAE_VERSION_INCONSISTENT |
|---|---:|---:|---:|---:|---:|
| lightgbm | 3075 | 1600 | 1824 | 502 | 184 |
| naive | 4785 | 2395 | 0 | 0 | 0 |
| statistical_mc | 4785 | 2395 | 0 | 0 | 0 |

### 3.2 按预测周期统计首道批准门

| 周期 | 批准 | BLOCKED_HORIZON_T1 | MAE_SAMPLE_INSUFFICIENT | MAE_EVIDENCE_MISSING | MAE_VERSION_INCONSISTENT |
|---|---:|---:|---:|---:|---:|
| T+1 | 0 | 6390 | 608 | 160 | 32 |
| T+2 | 6350 | 0 | 608 | 167 | 60 |
| T+3 | 6295 | 0 | 608 | 175 | 92 |

### 3.3 按 MAE 风险分位统计首道批准门

| 风险分位 | 批准 | BLOCKED_HORIZON_T1 | MAE_SAMPLE_INSUFFICIENT | MAE_EVIDENCE_MISSING | MAE_VERSION_INCONSISTENT |
|---|---:|---:|---:|---:|---:|
| mean | 2529 | 1278 | 0 | 502 | 0 |
| p50 | 2529 | 1278 | 456 | 0 | 46 |
| p75 | 2529 | 1278 | 456 | 0 | 46 |
| p90 | 2529 | 1278 | 456 | 0 | 46 |
| p95 | 2529 | 1278 | 456 | 0 | 46 |

其中 12,645 条日期不匹配全部归因于 `prediction_target_date_null_in_stale_sample_cache`。当时有 19,035 条风险状态 OK 且买入求解可行，2,510 条风险证据不足；没有证据表明“净收益、止损或 RR 无解”是 0 批准主因。

修复后运行：`hist_oos_20261228T091157Z`，固定 `--end 2026-12-25`：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 决策总数 | 21,545 | 21,545 |
| 风险 OK / 买入可行 | 19,035 | 19,035 |
| 日期分布不匹配 | 12,645 | **0** |
| 正确 T+1 阻断 | 6,390 | 6,390 |
| MAE 三类阻断 | 2,510 | 2,510 |
| 批准进入模拟 | **0** | **12,645** |
| 求解器无可行买价拒绝计数 | 无记录 | **0 / 空** |

这不是放宽门禁：风险阈值、买入公式、费用和成交假设均未放宽；修复的是缓存日期契约与诊断传递。

## 4. 修复后的真实成交与收益评价

新 600000 raw + 公司行为账本中，45 个独立“模型 × 周期 × 风险分位”策略组合有：

- 14 个策略组合各发生 1 笔入场，共 **14 笔策略范围内入场**；
- **14 笔已平仓，0 笔期末未平仓**；
- 其中 1 个策略的已平仓交易盈利，13 个亏损；
- 其余 31 个策略组合没有入场；
- 上述 14 笔来自不同独立账户/策略，**不能相加称为“一个账户的 14 笔交易”，也不能把净盈亏求和后当成组合累计收益**。

无成交策略的现金账本仍可能显示 `final_equity=100000`、`total_realized_pnl=0`、`max_drawdown=0`，但这些只表示全程空仓。UI 投影使用：

- `NO_FILLED_TRADES`：无成交，收益和胜率不可评价；
- `NO_CLOSED_TRADES`：有入场但未平仓，已平仓胜率/已实现收益不可评价；
- `EVALUATED`：有完整平仓，才显示已评价净盈亏、胜率和最大回撤。

`performance_evaluable=false` 时，`evaluated_net_pnl`、`evaluated_max_drawdown` 保持 `null`，不显示成“0 元收益、0% 胜率”。

600036 的 24 笔旧 qfq 模拟成交是另一来源、另一执行口径的档案；不得与 600000 合并计算胜率、净收益、成交率或最大回撤。

## 5. 本轮入场与退出验证结果

机器可读完整报告：[`600000_rule_validation.json`](600000_rule_validation.json)。

本次使用 p75、现有 600000 决策、qfq 预测路径和 raw OHLC；共 2,841 个成熟 T+2/T+3 事件，排除 1,438 个 T+1 事件和 30 个 raw 缺失/公司行为转换不稳定窗口。

### 5.1 入场价格下限

候选包括 P10/P25/P50/P75/P90、最高可接受买价，以及最高买价向下 1%/2%/3%/5%。统计严格区分：

- 盘中最低价触达；
- 次日开盘价不高于限价的保守开盘成交；
- 盘中触达但开盘高于限价时，不假设成交；
- 成交后的 MAE/MFE、费用后固定目标日收盘退出净收益。

时间顺序前 60% 为 selection，后 40% 为 holdout。6 个“模型 × T+2/T+3”组均没有候选通过 selection 的最低成交数与正中位净收益要求；最高可接受买价在这些组的 selection/holdout 中均为 0 次次日开盘成交。因此：

```text
validated_entry_rule = null
validated_entry_low  = null
ENTRY_LOW_NOT_VALIDATED 继续保留
```

没有为了让 UI 出现买入下限而指定固定价格。

### 5.2 TP2 与分批卖出

比较了整仓 TP1、整仓 TP2、50/50、50/30/20（剩余 20% 时间退出），并按 `max_acceptable`、P25、P50、P75、P90 入场候选分别成组。

- 前段 selection 选择退出方式，后段 holdout 只做确认，避免在同一批数据上选策略又证明策略。
- 部分整仓 TP1 组合出现条件性优势，但对应入场规则尚未通过独立验证，所以只记录 `conditional_research_ratio`。
- TP2、50/50、50/30/20 未获得可正式启用的稳定独立 Holdout 优势。
- 所有组的 `recommended_ratio` 仍为 `null`，`production_activation_allowed=false`。

该事件研究不是共享现金组合账本；其中的收益、MAE 和持有期不能冒充同一账户的组合最大回撤。

## 6. 复现命令

在项目根目录执行：

```powershell
# 从真实 details.json 重新生成紧凑阻断统计
.\.venv\Scripts\python.exe scripts\summarize_decision_blockers.py `
  --details data\research\historical_oos\hist_oos_20261228T091157Z\600000\details.json `
  --output docs\historical_oos\diagnostics\600000_after_blockers.json `
  --label after-cache-contract-and-structured-reasons

# 若旧 details 仅缺最新字段级诊断元数据，可从已存 risk/buy/sell 结果重投影；
# 不重算价格、批准门、订单、成交或盈亏。
.\.venv\Scripts\python.exe scripts\summarize_decision_blockers.py `
  --details <details.json> `
  --output <diagnostics.json> `
  --reproject-fields

# 入场/退出独立 Holdout 验证；--raw-csv 用于 raw 开盘成交口径
.\.venv\Scripts\python.exe scripts\validate_decision_rules.py `
  --details data\research\historical_oos\hist_oos_20261228T091157Z\600000\details.json `
  --qfq-csv data\research\historical_oos\hist_oos_20261228T091157Z\600000\qfq.csv `
  --raw-csv data\ui_audit\600000_raw_2020_20261225.csv `
  --risk-quantile p75 `
  --output docs\historical_oos\diagnostics\600000_rule_validation.json
```

不传 `--raw-csv` 时只能得到 qfq 预研究结果，不能写入正式 raw 入场验证。raw CSV 应包含 `date,open,high,low,close`，且不得把 qfq 价格改名成 raw。
