# InStock 项目文档总览 · 阶段时间线

> 本文件是项目的**总入口 / 总时间线 / 总概括**。记录每个阶段开发的任务与功能、进度、遇到的问题及处理状态，方便人和 Agent 快速掌握「现在开发到哪、哪个阶段遇到过什么问题、哪些还没解决」。

## 一、文档组织约定

文档按**阶段（stage）**归档，每个阶段一个目录：

```
docs/
├── README.md                 # 本文件：总时间线 / 总概括（先看这里）
├── stage1/                   # 阶段1（当前已有功能）的文档
│   ├── README.md             #   阶段1 索引：任务、进度、验收、文档清单、已知限制
│   ├── feature-manual.md     #   阶段1 功能规范手册（各功能规格）
│   ├── architecture.md       #   架构设计与实施方案
│   ├── usage.md              #   使用 / 运维手册
│   └── progress/             #   阶段1 开发进度记录（phase0~5：问题、方案、验收）
└── stage2/                   # 阶段2（新功能）用；尚未开始
    └── README.md             #   阶段2 开发约定 + stage2.md 模板 + 问题记录规范
```

**新增功能的工作流（约定）：**
1. 在 `docs/stage2/` 新建 `stage2.md` 作为**开发任务文件**（目标 / 范围 / 关键文件 / 验收）。
2. 开发过程中把**遇到的问题、解决方案、涉及的关键文件**都记录在 `docs/stage2/`（可统一记在 `stage2.md` 的「问题与解决」表，或按主题追加 `problem-*.md`）。
3. 完成后：更新本文件的时间线表 + 更新 `docs/stage2/README.md` 的状态。
4. 下一个阶段依此类推（stage3 / stage4 …）。

## 二、阶段总时间线

| 阶段 | 状态 | 主要任务 / 功能 | 文档入口 |
|---|---|---|---|
| **Stage 1** | ✅ 已完成 | A股智能分析系统（仪表盘 / K线技术分析 / 智能选股 / 策略回测 / 每日数据 / 模拟交易）+ 智能选股 Agent（Phase 0–5）+ 运行期 bug 修复 | [docs/stage1/](./stage1/README.md) |
| **Stage 2** | 🚧 进行中（迭代7） | T+1 次日价格概率预测：架构+数据/特征+统计基准+ARIMA/GARCH/HMM+LightGBM/XGBoost分位+静态融合+扩展回测指标+actuals+样本外对比数据裁定+前端ECharts图表化(预测区间/回测对比)+真实数据对比报告(8票×15日)（详见 stage2.md 与 comparison-report.md）；Stacking/动态权重/校准/更长窗口待后续 | [docs/stage2/](./stage2/README.md) · [进度](./stage2/stage2.md) · [历史OOS回测指南](./historical_oos/README.md) |

## 三、Stage 1 里程碑（时间线）

| 日期 | 里程碑 | 说明 |
|---|---|---|
| 2026-12-12 | 主系统建成 | FastAPI + akshare/东财 + SQLite 缓存，6 大页面；32 指标 / 61 形态 / 筹码 / 11 策略 / 模拟交易 / 每日数据 |
| 2026-12-12 | Agent Phase 0 | 工具层 grounding 校验 PASS，单票 LLM 报告跑通 |
| 2026-12-12 | Agent Phase 1 | MVP 选股主链 + `/api/agent/select`(+SSE)，无 LLM 降级 |
| 2026-12-12 | Agent Phase 2 | Deep Agents 深度研究 + `/agent` 页面 + `/api/agent/research` |
| 2026-12-12 | Agent Phase 3 | walk-forward 离线评估 + 基准对比 + 评估报告 |
| 2026-12-12 | Agent Phase 4 | 并发 / 限流 / 预算 / 审计 / 灰度 / 健康 + 使用运维手册 |
| 2026-12-12 | Agent Phase 5 | 交易成本建模 + 多策略交叉 narrow + 无 LLM 自检 |
| 2026-12-14 | 运行期修复 | ① K线切换股票卡加载（ECharts 实例未 dispose）② Agent 深度研究缺 `langchain_openai`（装依赖 + 优雅降级） |
| 2026-12-14 | 环境完善 | 安装 TA-Lib（补齐 61 形态识别）；预热自选池 40 只票 K 线缓存 |

> 逐阶段的问题、方案与验收明细见 [docs/stage1/progress/](./stage1/progress/README.md)；阶段总览见 [docs/stage1/README.md](./stage1/README.md)。

## 四、当前状态速览

- **代码主干**：`main` 分支，最新提交含 K线卡加载 + Agent 缺模块两处运行期修复。
- **功能**：主系统 6 页面 + 智能选股 Agent 全部可用；TA-Lib 已装（形态识别完整）；自选池 K 线已预热。
- **已知外部限制**（非 bug，环境/数据源侧）：东财实时快照 `push2 clist` 在本环境不可达 → 仪表盘涨跌家数/涨幅榜、个股实时 PE/PB 可能显示"缓存未就绪"；K线走 `push2his` 正常，快照恢复后自动可用。
- **历史 OOS 研究回放**：支持因果 MAE 分位、raw 成交账本（新运行）、成本与共用现金组合；结果隔离于生产 Forward OOS。使用方法见 [历史 OOS 回测与历史数据预测指南](./historical_oos/README.md)。当前提交包中的 600036 旧记录仍为 qfq 组合执行口径，已逐报告标注。
- **预测决策工作台**：`/prediction` 默认提供普通用户决策流程，专业模式完整保留诊断；支持 T+1/T+2/T+3、历史 qfq 基准日、P10/P50/P90 解释、历史预测对照和逐笔模拟交易。审查、字段来源与修改前后截图见 [UI 改造记录](./ui/DECISION_UX_AUDIT.md)。
- **Agent 开关**：`.env` 中 `AGENT_ENABLED=1` 才挂载 `/agent` 与 `/api/agent/*`。

## 五、免责声明

本系统及文档涉及的指标、信号、策略、回测、Agent 报告均仅供研究与学习，**不构成任何投资建议**；模拟交易不对接真实券商、不产生真实委托与资金变动。据此操作风险自负。
