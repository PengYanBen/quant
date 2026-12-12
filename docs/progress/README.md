# 智能选股 Agent · 进度索引

本目录记录架构方案（`docs/agent-stock-selection-architecture.md`）各阶段的**进度、问题与解决方案、验收结论**。

| 阶段 | 状态 | 记录 | 说明 |
|---|---|---|---|
| Phase 0 · 调研与 PoC | ✅ 通过（已提交 GitHub） | [phase0.md](./phase0.md) | 工具层 grounding 校验 PASS；单票 LLM 报告跑通；`run_poc.py` |
| Phase 1 · MVP 智能选股 | ✅ 通过（已提交 GitHub） | [phase1.md](./phase1.md) | 主链 parse_intent→build_pool→narrow→analyze_each→score_rank→write_report；`/api/agent/select`(+SSE)；有 LLM 可解释报告、无 LLM 降级 |
| Phase 2 · Deep Agents 深度研究 | ✅ 通过（已提交 GitHub） | [phase2.md](./phase2.md) | `deepagents.create_deep_agent`（自主）+ 可靠编排；子代理 + 虚拟文件 + 可追溯 + `/agent` 页面 + `/api/agent/research(/stream)` |
| Phase 3 · 评估与优化 | ⬜ 待开始 | — | LangSmith / walk-forward 回测 / 记忆 / RAG |
| Phase 4 · 产品化与稳定性 | ⬜ 待开始 | — | 并发/预算/限流/审计/灰度 |

## 测试与运行说明
- 测试使用的模型为**作业环境预置模型**（tokenhub / `deepseek-v4.1-flash-1017`），通过环境变量注入，未写入仓库。
- **生产使用可配置的 DeepSeek / Qwen**：在 `.env` 设置 `AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_MODEL_STRONG` 即可，代码 provider 无关、无需改动。
- Agent 依赖单独在 `requirements-agent.txt`；代码自包含于 `app/agent/`，默认不挂载、不影响主系统（`AGENT_ENABLED=0`）。
- 单票 PoC：`scripts/agent_poc/run_poc.py --code 600000 [--report]`
- 选股主链：`scripts/agent_poc/run_select_demo.py --query "..." [--json]`
- 深度研究：`scripts/agent_poc/run_research_demo.py --query "..." [--json]`；前端 `/agent` 页面（需 `AGENT_ENABLED=1`）
