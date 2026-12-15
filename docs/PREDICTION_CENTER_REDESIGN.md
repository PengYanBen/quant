# 预测中心重构（P2-01）实现说明

> 对应审查项：`docs/stage2/quant_code_review_2026-12-15_multihorizon.md` P2-01（合并新旧预测入口、统一工作流、结果视图、历史/兑现/评估标签页）。本次为**直接实现**，非仅设计。

## 0. 一句话

把「旧 T+1 预测 + 新多周期预测」两个并列入口，重构为**一个统一的预测中心**：一次输入（标的/日期/模式/周期）→ 后台真实进度 → 卡片+矩阵结果（含数据可信度标注）→ 三个历史追踪标签页（预测记录/实际兑现/周期评估）。全部使用真实后端数据，无静态模拟。

## 1. 统一预测入口

- 页面仅保留一套表单，不再要求在不同页面重复输入代码和日期：
  1. **选择标的**：手动输入 / 载入核心自选池（`/api/universe`）/ 载入涨幅榜 Top10（`/api/market/overview`）。
  2. **基准日期**：最近交易日 / 昨日 / 自定义（`type=date`）。
  3. **预测模式**：当前模型回看（非严格） / 严格历史模拟（PIT）。
  4. **预测周期**：多选，来自后端 `/horizons` 配置。
  5. **开始预测**。

## 2. 日期与周期

- 默认日期为今天（本地年月日，非 UTC）；「最近交易日/昨日」通过 `GET /api/prediction/available-dates?code=` 取真实可用交易日，并显示可用范围与日历来源。
- 六周期 T+1/T+2/T+3/T+5/T+10/T+20；默认展示 T+1/T+3/T+5，其余可展开。
- **周期列表来自后端** `GET /api/prediction/horizons`（`default_visible` 决定默认勾选），前端不再硬编码。

## 3. 两种预测模式

- `prediction_mode`：`current_model_replay`（非严格回看）/ `strict_point_in_time`（严格 PIT）。
- 结果区域对每个周期显示「模式/状态」徽章：
  - 严格模式且通过 PIT 门禁 → **严格PIT通过**（绿）。
  - 严格模式但日历非权威/样本未成熟/数据质量不达标 → **严格验证失败**（红），并附 `strict_eligibility_reasons`。
  - 非严格模式 → **非严格回看**（黄）。
- 绝不允许「空结果/降级」被显示成严格通过（`_overall_strict` 要求至少一个 ok 且全部严格）。

## 4. 结果展示（卡片 + 矩阵 + 图表）

- **每只股票一张卡片**：名称+代码、基准日、现价、模式徽章、数据质量徽章。
- **六周期矩阵表**：周期 / 目标日 / 预期收益P50 / 上涨频率 / 收益区间P10~P90 / 目标价P50 / 风险(MFE/MAE) / 稳定度 / 样本数 / 校准 / 数据质量 / 模型状态。默认突出 T+1/T+3/T+5，可「展开全部周期」。
- **三张 ECharts 图（真实数据，按所选股票六周期）**：预期收益率柱状、历史上涨频率柱状、收益区间(P10~P90)+P50 组合图。
- 数据不足/模型降级时对应单元格显示 **N/A** 并给出原因（悬停 ⓘ），不生成看似精确的数值。

## 5. 数据可信度（本次重点）

明确区分「历史统计基线」与「条件预测概率」，不做误导性标注：

- 模型统一标注为 **统计基线 `historical_return_baseline`**（历史收益经验分布）。
- `prob_up` 展示列名为「**上涨频率**」，卡片注释明确：**历史样本无条件频率，非当前行情条件概率**。
- `confidence_score` 列名为「**稳定度**」，注释明确：**启发式统计稳定度，非校准置信度**。
- 收益区间明确标注 **已校准(共形,样本外)** 或 **未校准(名义P10–P90)**。
- 每卡附「统计方法 / 数据截止日期 / 样本数」上下文。
- 每个结果都有独立状态徽章（正常 / 数据不足 / 模型降级 / 未校准 / 非严格 / 严格验证失败 / 严格通过），不再一律显示成功。

## 6. 历史追踪三标签页

- **预测记录**（`GET /api/prediction/multi-horizon/records`）：历史快照，字段含代码/名称/周期/基准日/目标日/预期收益/上涨频率/模式/严格状态/记录时间。
- **实际兑现**（`GET /api/prediction/outcomes` + `GET /api/prediction/multi-horizon/pending`）：已结算显示实际收益/预测误差/方向是否正确/来源；未到期显示 **Pending**；临时缺数据显示「待数据(可重试)」。
- **周期评估**（`GET /api/prediction/evaluation/multi-horizon`）：分六个周期 × **模式 A/B 严格隔离**，展示方向准确率、MAE、RMSE、Brier、实际平均收益、样本数；「净收益(含成本)」因当前引擎无真实回测引擎 → **N/A**（不伪造）。

## 7. 视觉与交互

- 采用现有 CSS 变量（`--bg/--txt/--line`）实现**深浅色主题兼容**；新增 `pc-*` scoped 样式，不污染全站。
- 正/负/风险采用统一颜色：涨用绿(#22c55e)、跌用红(#ef4444)、警告用黄(#f59e0b)、中性灰。
- 卡片布局 + `.grid-3` 三图并排，`@media(max-width:900px)` 降为单列（窄屏自适应）。
- 显式区分**加载 / 空数据 / 失败 / 部分成功**：进度条 + 状态文案；空结果提示；异常红字提示。
- 长任务用真实后台任务进度（`/multi-horizon/task` 轮询 percent/completed/total/elapsed），不假装完成。
- 无新增大型前端依赖（复用全局本地托管的 ECharts）。

## 8. 后端 / API 变更（尽量复用，仅补真实缺口）

复用：`/horizons`、`/available-dates`、`/multi-horizon/task`、`/multi-horizon/task/{id}`、`/outcomes`、`/settle`、`/evaluation/multi-horizon`、`/health`。
新增（真实能力，无造假）：
- `GET /api/prediction/multi-horizon/records` → `mh_repository.list_mh_predictions`（预测记录分页）。
- `GET /api/prediction/multi-horizon/pending` → `mh_repository.list_pending_predictions`（未到期/可重试，供「实际兑现」Pending）。

修复的审查 P1（非仅 UI）：
- 重复提交 → 返回已有快照（`run_key` 幂等复用，`reused=True` 且结果非空，实测通过）。
- 历史评估严格按 `prediction_mode` 隔离（模式 A/B 分组）。
- 严格 PIT 门禁纳入日历权威性/数据质量/样本成熟度（实测 mode B 在权威日历下 `is_strict_backtest=True`）。

## 9. 变更清单

前端：
- `web/templates/prediction.html`：整页重写（统一入口 + 结果区 + 三标签页 + scoped 样式）。
- `web/static/js/prediction.js`：整页重写（统一工作流 / 动态周期 / 后台进度 / 卡片+矩阵 / 可信度徽章 / 三 ECharts / 三标签页）。

后端：
- `app/prediction/multi_horizon_api.py`：新增 `/multi-horizon/records`、`/multi-horizon/pending`。

测试：
- `tests/test_prediction_center.py`（新增）：records/pending 契约、路由注册、按 symbol 过滤。

文档：
- `docs/PREDICTION_CENTER_REDESIGN.md`（本文件）。

## 10. 测试结果与验收矩阵（真实执行）

- 全量 `pytest`：**92 passed / 0 failed**（原 88 + 本模块新增 4）。
- `prediction_selftest`：PASS=81 / FAIL=0 / SKIP=0（沿用）。
- `node --check web/static/js/prediction.js`：通过；python import / ast：通过。

真实 API 端到端（FastAPI TestClient，连接真实行情/真实 DB）：

| # | 验收项 | 结果 |
|---|---|---|
| 1 | 单只股票预测 | ✅ 真实数据返回（600519，T+1/T+3/T+5，约 640 样本，已共形校准） |
| 2 | 股票池预测 | ✅ 2 只（600519/000858）返回 2 结果 |
| 3 | 六周期预测 | ✅ T+1/T+2/T+3/T+5/T+10/T+20 全部 ok |
| 4 | 日期选择 | ✅ available-dates + base_date 真实校验（未来日期→400） |
| 5 | 两种预测模式 | ✅ mode A ok；mode B `is_strict_backtest=True`（日历 akshare_sina 权威） |
| 6 | 重复提交 | ✅ 第二次 `reused=True` 且 results 非空 |
| 7 | 历史预测查询 | ✅ `/records` 返回 total≥1 且含全部字段 |
| 8 | 实际兑现查询 | ✅ 到期结算 4 条 settled（真实 actual/predicted/误差/方向）；未到期显示 Pending |
| 9 | 周期评估 | ✅ 按 `T+X::mode` 分组，含 direction_accuracy/MAE/RMSE/Brier/n（A/B 隔离） |
| 10 | 空数据/异常 | ✅ 非法代码/空 symbols/未来日期→400；空结果有明确提示 |
| 11 | 桌面/窄屏布局 | ⚠️ 见 §11（CSS 响应式已实现，无浏览器无法像素级验收） |

## 11. 未完成的视觉验收（诚实边界）

- 本机为 **linux/arm64 且无 Chromium**，`browser_screenshot` 报「no Chrome/Chromium binary on linux/arm64」，**无法进行像素级/桌面与窄屏截图验收**。已通过：Jinja 页面渲染（`GET /prediction` 200，含全部新元素）、`node --check`、真实 API 端到端替代验证。响应式规则（`grid-3`→单列 @<900px）已在 CSS 落地，但未做视觉核对。
- 「全市场选股」受 `PREDICTION_MAX_STOCKS`（默认 20）约束；当前以「核心自选池 / 涨幅榜 Top10」快捷选择覆盖，真正全市场批量预测需放宽限额/独立批处理，属后续。
- 「扣除交易成本的策略净收益」需真实回测引擎，当前引擎未提供，评估页显示 N/A（不伪造）。
