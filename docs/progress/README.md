# 智能选股 Agent · 进度索引

本目录记录架构方案（`docs/agent-stock-selection-architecture.md`）各阶段的**进度、问题与解决方案、验收结论**。

| 阶段 | 状态 | 记录 | 说明 |
|---|---|---|---|
| Phase 0 · 调研与 PoC | ✅ 通过（已提交 GitHub） | [phase0.md](./phase0.md) | 工具层 grounding 校验 PASS；单票 LLM 报告跑通；`run_poc.py` |
| Phase 1 · MVP 智能选股 | ✅ 通过（已提交 GitHub） | [phase1.md](./phase1.md) | 主链 + `/api/agent/select`(+SSE)；有 LLM 可解释报告、无 LLM 降级 |
| Phase 2 · Deep Agents 深度研究 | ✅ 通过（已提交 GitHub） | [phase2.md](./phase2.md) | `deepagents.create_deep_agent` + 可靠编排；子代理 + 虚拟文件 + `/agent` 页面 + `/api/agent/research(/stream)` |
| Phase 3 · 评估与优化 | ✅ 通过（已提交 GitHub） | [phase3.md](./phase3.md) · [评估报告](./phase3-eval-report.md) | walk-forward 评估框架 + 基准对比 + 信号门控优化版 |
| Phase 4 · 产品化与稳定性 | ✅ 通过（已提交 GitHub） | [phase4.md](./phase4.md) | 并发/限流/预算/审计/灰度/健康 + [使用与运维手册](../agent-usage.md) |
| Phase 5 · 优化与无 LLM 可测性 | ✅ 通过（本地） | [phase5.md](./phase5.md) | 交易成本建模(毛/净) + 多策略交叉 `narrow` + 审计轮转 + 扩充股票池/市场基准 + `agent_selfcheck.py`（无 LLM 自检）+ `get_spot` 断路器模块间优化 |

> Phase 0–5 全部完成。使用/运维见 [docs/agent-usage.md](../agent-usage.md)。

## 测试与运行说明
- 测试使用**作业环境预置模型**（tokenhub / `deepseek-v4.1-flash`），通过环境变量注入，未写入仓库。
- **生产用可配置 DeepSeek / Qwen**：`.env` 设 `AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_MODEL_STRONG`，代码 provider 无关。
- Agent 依赖单独 `requirements-agent.txt`；代码自包含 `app/agent/`，默认不挂载、不影响主系统（`AGENT_ENABLED=0`）。
- **无 LLM 一键自检 / 模拟测试**：`scripts/agent_selfcheck.py`（imports/runtime/select/eval/research 五项 PASS/FAIL + JSON）。
- 单票 PoC：`scripts/agent_poc/run_poc.py --code 600000 [--report]`
- 选股主链：`scripts/agent_poc/run_select_demo.py --query "..." [--json]`
- 深度研究：`scripts/agent_poc/run_research_demo.py --query "..." [--json]`；前端 `/agent`（需 `AGENT_ENABLED=1`）
- 离线评估：`scripts/agent_eval/run_eval.py [--cost-bps 15] [--out docs/progress/phase3-eval-report.md] [--json]`
