# app/agent · 智能选股 Agent（Phase 0–5）

> 对应设计文档：`docs/agent-stock-selection-architecture.md`　进度：`docs/progress/phase0~5.md`
> 状态：**Phase 0–5 已完成**。自然语言选股主链、Deep Agents 深度研究、离线评估（含交易成本）、
> 运行时加固、无 LLM 自检均已落地；默认不挂载、不影响主系统。

## 设计原则
- **自包含、解耦**：只有显式 import 本包才加载 langchain/langgraph，主系统其它模块零影响。
- **provider 无关**：LLM 走 OpenAI 兼容协议，换 DeepSeek/Qwen/OpenAI/vLLM 只改 `.env`，不改代码。
- **只读工具**：`tools.py` 全部复用现有 `services/strategies/fetchers`，返回真实数据 + 统一信封；写操作（加自选/模拟建仓）经人工确认。
- **绝不编数字**：所有数值来自工具，LLM 只做“引用 + 解释”。
- **优雅降级**：无 LLM / 上游限流时回退规则/数据版报告，不空转、不 500。

## 目录
| 文件 | 作用 | 阶段 |
|---|---|---|
| `config.py` | 环境/开关/预算/LLM 配置（provider 无关） | ✅ |
| `llm.py` | ChatOpenAI 强/快双模工厂（延迟构建，未配置返回 None -> 降级） | ✅ |
| `tools.py` | `@tool` 封装 services/strategies/fetchers（只读，统一信封） | ✅ |
| `prompts.py` | 系统守则 / 单票提示 / 报告模板 / 免责声明 | ✅ |
| `state.py` | `AgentState` + 意图/评分 Pydantic 模型 | ✅ |
| `graph.py` | 选股状态图：parse_intent→build_pool→narrow(多策略交叉)→analyze→score→report | ✅ Phase1/5 |
| `deep_agent.py` | Deep Agents 深度研究（自主 `create_deep_agent` + 可靠编排） | ✅ Phase2 |
| `memory.py` | 会话/偏好/复盘存取（独立 agent.db） | ✅ Phase3 |
| `evaluation.py` | 离线 walk-forward 评估（**含交易成本/滑点**、市场基准 510300） | ✅ Phase3/5 |
| `runtime.py` | 运行时加固：并发/限流/审计(**按大小轮转**)/健康 | ✅ Phase4/5 |
| `api.py` | `/api/agent/*` 路由（默认不挂载，按 `AGENT_ENABLED` 启用） | ✅ Phase1-4 |

## 快速开始
```bash
# 1) 依赖
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-agent.txt
# 2) 配置（可选；不配也可无 LLM 降级运行）
cp .env.example .env   # 填 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY / AGENT_MODEL_STRONG
# 3) 无 LLM 一键自检（5 项 PASS/FAIL）
.venv/bin/python scripts/agent_selfcheck.py
# 4) 选股主链（--report 需 LLM；无 LLM 自动数据版）
.venv/bin/python scripts/agent_poc/run_select_demo.py --query "帮我找低估值、涨幅居前的银行股" [--json]
# 5) 离线评估（纯本地，含交易成本）
.venv/bin/python scripts/agent_eval/run_eval.py --cost-bps 15 [--json]
# 6) 启用 Web（.env 置 AGENT_ENABLED=1 后重启）
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8080   # /agent 页面 + /api/agent/*
```

## 关键环境变量
| 变量 | 说明 | 默认 |
|---|---|---|
| `AGENT_ENABLED` | 是否启用 Agent（API 挂载开关） | `0` |
| `AGENT_LLM_BASE_URL` / `AGENT_LLM_API_KEY` | OpenAI 兼容端点与 key（空则降级） | 空 |
| `AGENT_MODEL_STRONG` / `AGENT_MODEL_FAST` | 强/快双模模型名 | `deepseek-chat` |
| `AGENT_MAX_CANDIDATES` | 候选池上限 | `30` |
| `AGENT_MAX_TOOL_CALLS` | 工具调用预算（`analyze_each` 强制遵守） | `200` |
| `AGENT_ANALYZE_TOP_N` | 逐票深度分析上限 | `5` |
| `AGENT_MAX_CONCURRENCY` / `AGENT_RATE_MAX` / `AGENT_RATE_WINDOW` | 并发/限流 | `2` / `30` / `60` |
| `AGENT_AUDIT_MAX_BYTES` / `AGENT_AUDIT_BACKUPS` | 审计日志轮转 | `5MB` / `3` |
| `AGENT_DB_PATH` | 会话/复盘独立库 | `data/agent.db` |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` | LangSmith 追踪（配 key 后自动接线生效） | 关 |

## 验收
- 单票报告数值与 `/api/analyze` **逐字段一致**（`run_poc.py` grounding 校验）。
- 无 LLM 时选股/研究产出数据版报告（`degraded=True`，不空转）；离线评估纯本地可跑。
- `scripts/agent_selfcheck.py` 五项全 PASS 即为健康。

## 安全与合规
- 本包默认**只读**；加自选/模拟建仓经 `interrupt` 人工确认。
- 报告固定附免责声明：仅供研究，不构成投资建议。
