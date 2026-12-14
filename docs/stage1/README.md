# Stage 1 · A股智能分析系统 + 智能选股 Agent

> 阶段状态：✅ 已完成（含运行期修复与 TA-Lib / 缓存完善）
> 上级总览：[docs/README.md](../README.md)　进度明细：[progress/](./progress/README.md)

## 1. 阶段目标

搭建一个面向 A 股（沪深京）的 Web 智能分析系统，并叠加「自然语言智能选股 Agent」，覆盖从行情 / K线技术分析 → 选股 → 回测 → 模拟交易 → AI 深度研究的完整链路。

## 2. 交付的功能

- **主系统（6 页面）**：仪表盘、K线技术分析、智能选股、策略回测、每日数据、模拟交易。
- **分析能力**：32 类技术指标、61 种 K 线形态（TA-Lib）、买卖信号研判、筹码分布 CYQ、11 种选股策略 + 回测引擎。
- **智能选股 Agent**：自然语言选股主链（`/api/agent/select`）、Deep Agents 深度研究（`/api/agent/research`）、可解释报告、离线评估。
- 各功能详细规格见 [feature-manual.md](./feature-manual.md)。

## 3. 进度与验收

开发按 Agent 的 Phase 0–5 推进，**全部通过验收**。逐阶段的问题、方案与验收记录见 [progress/](./progress/README.md)：

| 子阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 调研与 PoC（工具 grounding） | ✅ |
| Phase 1 | MVP 智能选股主链 + `/api/agent/select`(+SSE) | ✅ |
| Phase 2 | Deep Agents 深度研究 + `/agent` 页面 | ✅ |
| Phase 3 | 离线评估（walk-forward）+ 基准对比 | ✅ |
| Phase 4 | 产品化：并发 / 限流 / 预算 / 审计 / 灰度 / 健康 | ✅ |
| Phase 5 | 交易成本建模 + 多策略交叉 narrow + 无 LLM 自检 | ✅ |

## 4. 文档清单（本目录）

| 文档 | 说明 |
|---|---|
| [feature-manual.md](./feature-manual.md) | **功能规范手册**：各页面 / 模块 / 接口 / 配置的规格 |
| [architecture.md](./architecture.md) | 智能选股 Agent 架构设计与实施方案（LangChain / LangGraph / Deep Agents） |
| [usage.md](./usage.md) | 使用手册 / 运维手册（安装、配置、启用、运维、排障） |
| [progress/](./progress/README.md) | 逐阶段开发进度、问题与解决方案、验收记录（phase0~5） |

## 5. 已知问题与限制（截至阶段1结束）

| 问题 | 影响 | 状态 / 处理 |
|---|---|---|
| 东财实时快照 `push2 clist` 不可达 | 仪表盘涨跌家数 / 涨幅榜、个股实时 PE/PB 显示"缓存未就绪" | ⚠️ 环境限制，非代码 bug；K线走 `push2his` 正常，快照恢复后自动可用 |
| TA-Lib 未安装时 61 形态识别为空 | K线形态栏无结果 | ✅ 已解决：安装 `TA-Lib 0.8.4`（arm64 自带 wheel） |
| K线切换股票后卡"加载中…" | 点击分析 / 切票后图表不刷新 | ✅ 已解决：重载前 `chart.dispose()` 重建实例 |
| Agent 深度研究报 `No module named 'langchain_openai'` | `/agent` 深度研究 500 | ✅ 已解决：安装 `requirements-agent.txt` + `llm.py` 优雅降级 |
| 缓存冷启动慢（首次打开需实时抓取） | 首屏等待 | ✅ 已缓解：预热自选池 40 只 K 线缓存 |

## 6. 阶段结论

阶段1功能完整、可运行、可预览；遗留问题均为外部数据源限制（已在进度文档与本表标注）。可进入阶段2新功能开发。
