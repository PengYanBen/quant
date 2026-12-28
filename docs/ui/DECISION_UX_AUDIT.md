# 预测决策工作台 UI 审查与改造记录

日期：2026-12-28  
基线：`main` / `2434fbe`  
范围：`/prediction` 预测页、决策中心、历史 Walk-forward 验证区及其只读投影 API。

> 本页是 UI/数据来源审计，不是投资建议。页面中的“实际买入/卖出”在历史区均指**回放模拟成交**，不是用户券商账户成交。

## 1. 原 UI 的具体问题

改造前截图：

- [修改前：预测与多周期区域](before/01-prediction-full.png)
- [修改前：专业决策中心](before/02-decision-center.png)

审查发现：

1. **任务顺序与用户决策顺序不一致**：多股票、模型参数、预测记录、评估和工程诊断同时铺开，普通用户需要自行寻找股票、日期、周期、资金和买卖结论。
2. **输入分散**：预测条件与决策中心各有一套代码/日期/资金输入，用户难以确认两处是否使用同一基准日、周期和资金。
3. **结论层级不突出**：最高买价、止盈、止损、退出日、收益、风险和 OOS/PIT 等大量字段混在长页面中，缺少“先看能不能买，再看怎么买/卖”的层级。
4. **专业缩写缺少就地解释**：P10/P50/P90、MAE、OOS、PIT、qfq、覆盖率、滑点等直接展示，且没有统一术语入口。
5. **预测与实际的视觉区分不足**：原有专业图表主要服务多模型诊断，没有把最近历史收盘、未来 P10/P50/P90 和历史预测对照组织成普通用户能读懂的说明。
6. **历史回测偏研究报表**：策略 key、样本计数和日志较多，缺少逐笔预测买价、模拟实际买价/股数、卖出价/股数、费用和净盈亏的交易视图。
7. **预测准确率与策略盈亏容易被混读**：页面没有在同一视觉层级明确说明 MAE、覆盖率、胜率和净收益的不同含义。
8. **缺失值容易被误读**：旧界面没有把“未验证买入下限、未验证卖出比例、无成交时胜率”统一标记为 BLOCKED / NOT_AVAILABLE。
9. **长表格和窄屏可读性不足**：缺少搜索、状态筛选、分页以及表格自身的横向滚动约束。

## 2. 数据来源审计

普通模式没有新增预测或交易公式，也没有在浏览器计算买价、股数、费用、收益、胜率、回撤或误差。

| UI 区块 | 后端来源 | 主要字段/口径 | 状态说明 |
|---|---|---|---|
| 股票、基准日、资金、MAE 风险口径 | `GET /api/prediction/available-dates`；`GET /api/prediction/decision/center` | `symbol`、`base_date`、`capital`、`mae_quantile`、`horizons=T+1,T+2,T+3` | 基准日留空为最新行情；历史日仅截断当前 qfq 数据，不是归档 Strict PIT |
| 当前决策与理由 | decision center `overview`、`evidence`、`horizons.<周期>.status/buy/sell` | `decision_status`、`buy.reason`、`verification_grade`、`oos_status`、`calibration_status` | 原样区分 ESTIMATE、BLOCKED、INSUFFICIENT_EVIDENCE 等；前端只做中文映射 |
| 买入计划 | `horizons.<周期>.buy` | `reasonable_buy_low`、`max_acceptable_buy_price`、`reasonable_buy_high`、`order_shares`、`loss_amt` | 买入下限为 `null` 时显示 BLOCKED；最高买价和股数可显示为估算值 |
| 卖出计划 | `horizons.<周期>.sell` | `take_profit_1`、`take_profit_2`、`stop_loss_price`、`time_exit_date`、`exit_tranches` | TP2 没有 VERIFIED 验证状态时不展示数值；卖出比例只有后端明确 VERIFIED 才作为正式建议 |
| 收益、风险、情景和费用 | `sell.scenario_pnl`、`sell.net_profit_breakdown`、`buy.loss_amt`、`risk` | P10/P50/P90 的 `terminal_price/net_pnl/net_return`，佣金、印花税、过户费、滑点等 | 缺字段就显示 BLOCKED / NOT_AVAILABLE；成本是服务器默认估算，不是券商实际账单 |
| 未来预测图 | `horizons.<周期>.quantiles`、`chart.history`、`target_date` | `close/high/low` 的 P10/P50/P90，最近 qfq 历史 OHLC 中的收盘价 | 历史实际线与预测散点分开；不把单点分位连成未来路径 |
| Walk-forward 汇总 | `GET /api/prediction/walkforward/report?code=...` | `strategies`、`trade_details.<key>.metrics` | 直接投影回放指标；`win_rate=null` 时不写成 0% 或 100% |
| 历史预测对照 | 报告中的 `validation_series` | 已有 `decisions.pred_close` 与 `label_date` 对应 qfq 实际收盘 | 只做预测记录和实际日期的连接/去重，不在前端重算 MAE 或覆盖率 |
| 误差和区间覆盖图 | `accuracy.<model|T+n>.close`、`target_intervals.close` | `mae`、`rmse`、`direction_accuracy`、`coverage80` | 图表直接使用后端汇总；覆盖率不是胜率 |
| 逐笔模拟交易 | `trade_details.<strategy>.trades` | 预测日、模型/版本、周期、预测买价、实际成交日期/价格/股数、费用、净盈亏、状态、退出原因 | 旧记录缺少真实入场股数字段时，以退出股数回退并明确标记 `legacy_fallback_equal_to_exit_shares` |
| 专业分析模式 | 原 `/api/prediction/multi-horizon*`、`/evaluation/*`、`/outcomes`、decision center、模型/OOS/trace 区域 | 多股票预测、六周期、原始模型结果、风险统计、OOS/PIT、制品、记录、兑现与评估 | 原 DOM 和交互完整保留，只是默认放入专业模式 |

### 2.1 已真实存在的数据

- 最近 qfq 历史行情、目标日、收盘/最高/最低预测分位。
- 后端求解的最高可接受买价、估算参考买价、整手股数、止损、TP1、时间退出日。
- P10/P50/P90 情景盈亏、收益率和成本分项；其证据等级仍为估算。
- 已提交的真实 walk-forward 汇总、45 个策略 key 的投影，以及部分策略的模拟成交/未成交原因。
- 600036 旧回放中的 24 条跨策略成交记录；600000 新 raw 账本回放当前为 0 笔成交。
- 每个模型/周期 479 个左右的历史预测点及 qfq 实际收盘对照。

### 2.2 目前不能可靠提供、必须保留缺失或阻断的字段

| 字段/能力 | 当前状态 | UI 处理 |
|---|---|---|
| 经验证的买入下限 `reasonable_buy_low` | 缺少 `validated_entry_low`，后端为 `null`，原因通常为 `entry_lower_bound_not_established` | `BLOCKED · 未验证`，不拿跌停价、P10 或最高买价冒充下限 |
| 第二止盈价的触达/分批验证 | 有估算 P90 情景价，但没有 `take_profit_2_verified` 或等价 VERIFIED 证据 | 隐藏 TP2 数值，显示 `BLOCKED · 未验证不展示` |
| 推荐卖出股数/比例 | `exit_tranches.recommended_ratio=null`，原因是没有真实 OOS 路径验证 | 显示 BLOCKED/证据不足；不默认 50/50。若未来后端给出 VERIFIED 比例，UI 才显示 |
| 券商实际成交和实际费用 | 不连接券商；回放使用日线、模拟成交和默认成本 | 明确标为“回放模拟”和“服务器默认估算费率” |
| 完整 Archived Strict PIT 数据版本 | 当前 qfq 是事后下载的复权历史，缺少当时数据快照和供应商可用时间戳 | 历史基准日标记 `HISTORICAL_QFQ_CLOSE` 和 `HISTORICAL_QFQ_NOT_ARCHIVED_STRICT_PIT` |
| 与当前预测身份匹配的 OOS/校准证据 | 当前最新估算通常没有匹配的 OOS/校准；历史基准日也不接入未来 OOS 聚合 | OOS BLOCKED、校准“未校准”、验证等级 INSUFFICIENT_EVIDENCE/ESTIMATE，不伪装 VERIFIED_OOS |
| 旧 600036 记录的 raw 预测买价 | 旧订单缺少 `qfq_to_raw_conv` 等换算信息 | raw 显示 NOT_AVAILABLE，只保留 qfq 预测买价，不反推 |
| 期末未平仓的最终卖出价/净盈亏 | 尚未平仓 | 卖出字段为 `null`，状态 OPEN_AT_END；只展示已有未实现估值，不当作最终利润 |
| 盘口排队、市场冲击、涨跌停封单和完整公司行为 | 日线研究数据无法完整模拟 | 在研究限制中保留，不承诺可按止盈/止损价成交 |

## 3. 新页面结构与交互

### 普通模式（默认）

1. **统一分析条件**：股票代码、预测基准日、T+1/T+2/T+3、计划资金、MAE 风险口径和“生成决策计划”。
2. **当前决策英雄卡**：状态、中文理由、基准日、目标日、价格口径、模型/版本、OOS、校准、成本和阻断原因。
3. **买入 / 卖出 / 收益风险三卡**：按交易任务排列；缺失值就地阻断。
4. **三情景与费用明细**：P10 悲观、P50 中性、P90 乐观，明确不是概率加权收益，也不是最差/最好情况。
5. **未来价格图**：最近 90 根日 K 的 qfq 实际收盘 + 目标日 P10/P50/P90 单点；最高/收盘/最低分位分布图；T+1/T+2/T+3 同步切换。
6. **历史 Walk-forward**：模型、周期、风险口径联动；汇总、预测误差、覆盖率、历史预测对照图、误差/覆盖图和逐笔交易表。
7. **交易表工具**：日期/模型/状态搜索，已平仓/期末持仓筛选，每页 8 条分页，费用明细弹窗。
8. **术语词典与字段来源**：指标旁的“?”解释术语，“来源：后端字段”展示实际 JSON 值和 API 路径；词典支持搜索。

### 专业模式

原预测页的多股票选择、基准日/模式、六周期、任务进度、结果矩阵、专业图表、决策中心、OOS/PIT、证据、模型制品、trace、预测记录、实际兑现和周期评估均保留。普通模式与专业模式的选择记录在浏览器 `localStorage`，默认首次进入为普通模式。

### 状态与可访问性

- 成功、警告、阻断、信息分别使用绿/黄/红/蓝，并保留文字，不只依赖颜色。
- 表单、加载、成功、失败和空数据均有反馈；请求失败不会填示例数字。
- 桌面为宽容器和多列卡片；1050px 以下降为单列，760/480px 以下重排表单和指标。
- 交易宽表在自身容器中横向滚动，不造成整页横向溢出。
- 弹窗支持 Esc 关闭，术语按钮带 `aria-label`。

## 4. 术语解释清单

统一词典位于 `web/static/js/ux_glossary.js`，当前包含 40 个条目：

| 分类 | 术语 |
|---|---|
| 预测分布 | P10、P50（中位数）、P90、预测周期 T+N、持有周期、方向准确率、区间覆盖率 |
| 误差与验证 | MAE、RMSE、OOS、OOS 样本外验证、PIT、Walk-forward、校准、模型制品、样本外验证依据 |
| 价格口径 | qfq（前复权）、Raw（未复权）、预测买入价/决策买价、实际买入/卖出 |
| 交易执行 | 买入价下限、最高可接受买价、建议买入股数、第一/第二止盈价、止损价、计划退出日期、建议卖出股数/比例、买入触达率、成交率、滑点、交易费用 |
| 收益风险 | 预计净利润、预计净收益率、最终净盈亏、胜率、最大回撤、悲观/中性/乐观情景、历史验证依据、决策状态、模型/版本 |

P10/P50/P90 的解释明确为预测分布分位数，**不是价格触达概率**；P90 也不表示“90% 概率上涨到该价格”。覆盖率是实际值落入预测区间的样本比例，不是胜率；胜率只统计已平仓交易的盈利占比。

## 5. 修改后截图

- [01 工作台顶部与分析条件](after/01-workbench-top.png)
- [02 买入、卖出、收益风险](after/02-buy-sell-return.png)
- [03 未来预测图表](after/03-forecast-charts.png)
- [04a Walk-forward 汇总指标](after/04a-walkforward-summary.png)
- [04b 历史预测对照与误差/覆盖图](after/04b-validation-charts.png)
- [04c Walk-forward 逐笔交易](after/04-walkforward-trades.png)
- [05 保留的专业分析模式](after/05-professional-mode.png)
- [06 390px 移动端顶部](after/06-mobile-top.png)

新增历史预测对照和误差/覆盖图位于 Walk-forward 汇总下方，随模型/周期选择联动。

## 6. 验证记录

- 决策中心、历史基准日、周期归一化、交易明细/预测序列投影和只读 Walk-forward API：`45 passed`（含本轮新增 5 项）。
- JavaScript：`simple_decision.js`、`ux_glossary.js`、`prediction.js`、`decision_center.js` 均通过 `node --check`。
- 本项目没有 `package.json`、Vite 或 Webpack 前端构建链，因此不存在可执行的 `npm run build`；前端验证采用 Jinja 页面 HTTP 200、JS 语法检查和 Chrome DevTools 交互验收。
- 全量 `pytest tests` 本次未取得完整通过结果：Windows 运行早期被 `KeyboardInterrupt` 中断，并观察到既有 `time.tzset` 平台兼容失败；因此本记录只把已完整通过的相关 45 项测试作为本轮验收依据，不宣称全量套件通过。
- 浏览器自动化验证：T+1/T+2/T+3 切换、600036 真实交易行、术语弹窗、字段来源弹窗、专业模式切换、历史对照图和误差覆盖图均正常；控制台无 JS 异常。
- 390px 视口下 `document.documentElement.scrollWidth=390`，无页面级横向溢出；交易表在 `.table-wrap` 内滚动。

## 7. 明确未做的事情

- 未修改预测模型、特征、训练、校准或买卖求解公式。
- 未把 BLOCKED / INSUFFICIENT_EVIDENCE 改成正常买入信号。
- 未删除专业诊断，也未把研究回测包装成实盘业绩。
- 未新增分支、PR 或 force push。
- 未连接券商、未自动下单。


## 8. 字段级阻断与历史结果补强（2026-12-28 续）

本轮没有改变上一轮的信息架构，而是修复“只显示英文状态或笼统未验证”的问题：

- 每个核心字段读取后端 `field_status` / `blocked_fields`，在指标下方显示中文 `message_zh`、`reason_code` 和 `required_evidence`；来源弹窗展示实际状态 JSON。
- 上游 MAE 风险失败会保留 `upstream_reason_code`，不再把卖出对象缺失简单归为普通 `NOT_AVAILABLE`。
- T+1 明确显示“T 日预测、T+1 入场、最早 T+2 卖出”，并隐藏不能作为正式建议的 T+1 卖出数值。
- 计划入场日、最早可卖日、预测目标日和持有期进入决策摘要；T+2/T+3 日期不匹配显示 `EXIT_DISTRIBUTION_MISMATCH`。
- TP2 未验证时普通模式继续隐藏数值，专业模式保留审计值；卖出比例读取后端验证状态，不用前端固定比例替代。
- P50 收益改标为“中性情景，非概率加权期望”；概率加权期望收益缺少完整分布时单独阻断。
- Walk-forward 汇总区分 `NO_FILLED_TRADES`、`NO_CLOSED_TRADES` 和 `EVALUATED`。无成交/无平仓时不把空仓现金曲线的 0 元与 0% 胜率当作交易绩效。
- Walk-forward 增加当前报告的首道批准门、模型/周期/风险分位阻断统计；600000 与 600036 的来源和执行口径继续分开。

真实数据修复前后：600000 旧缓存日期缺失导致 12,645 条 T+2/T+3 被误判为退出分布不匹配、批准数为 0；日期契约修复后批准数为 12,645，T+1 的 6,390 条和 MAE 的 2,510 条阻断保持不变。新 raw 账本的 45 个独立策略中 14 个各有 1 笔已平仓交易，不与 600036 的 24 笔旧 qfq 模拟成交混算。

详细字段原因和验证计数见 [`../historical_oos/DECISION_FIELD_DIAGNOSTICS.md`](../historical_oos/DECISION_FIELD_DIAGNOSTICS.md)。

验证：相关决策、API、缓存、MAE 接线、历史闭环和退出批次测试共 **61 passed**；`node --check web/static/js/simple_decision.js` 与 `git diff --check` 通过。项目仍无 npm/Webpack 构建链，因此没有可执行的 `npm run build`；未宣称全量 Windows 测试套件通过。
