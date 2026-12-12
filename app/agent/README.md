# app/agent · 智能选股 Agent（Phase 0 PoC）

> 对应设计文档：`docs/agent-stock-selection-architecture.md`
> 状态：**Phase 0 骨架**。工具层已可用、可做 grounding 校验；主链状态图与 Deep Agent 为后续阶段完善。

## 设计原则
- **自包含、解耦**：只有显式 import 本包才加载 langchain/langgraph，主系统其它模块零影响。
- **provider 无关**：LLM 走 OpenAI 兼容协议，换 DeepSeek/Qwen/OpenAI/vLLM 只改 `.env`，不改代码。
- **只读工具**：`tools.py` 全部复用现有 `services/strategies/fetchers`，返回真实数据 + 统一信封；写操作（加自选/模拟建仓）未来必须经人工确认。
- **绝不编数字**：所有数值来自工具，LLM 只做“引用 + 解释”。
- **优雅降级**：无 LLM / 上游限流时回退规则/数据版报告，不空转、不 500。

## 目录
| 文件 | 作用 | 阶段 |
|---|---|---|
| `config.py` | 环境/开关/预算/LLM 配置（provider 无关） | ✅ Phase0 |
| `llm.py` | ChatOpenAI 强/快双模工厂（延迟构建，未配置返回 None） | ✅ Phase0 |
| `tools.py` | `@tool` 封装 services/strategies/fetchers（只读，统一信封） | ✅ Phase0 |
| `prompts.py` | 系统守则 / 单票提示 / 报告模板 / 免责声明 | ✅ Phase0 |
| `state.py` | `AgentState` + 意图/评分 Pydantic 模型 | ✅ 结构已定 |
| `graph.py` | 选股状态图 StateGraph（骨架，可运行，Phase1 完善） | 🟡 骨架 |
| `memory.py` | 会话/偏好/复盘存取（独立 agent.db） | 🟡 骨架 |
| `deep_agent.py` | Deep Agents 深度研究子图（占位） | ⬜ Phase2 |
| `api.py` | `/api/agent/*` 路由（默认不挂载） | 🟡 可选挂载 |

## 快速开始

### 1) 配置 LLM（占位 env，填 key 即可跑）
```bash
cp .env.example .env        # 若还没有 .env
# 编辑 .env，填入你的 OpenAI 兼容端点（DeepSeek 示例）：
#   AGENT_LLM_BASE_URL=https://api.deepseek.com/v1
#   AGENT_LLM_API_KEY=sk-xxxx
#   AGENT_MODEL_STRONG=deepseek-chat
# Qwen 示例：AGENT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

### 2) 跑单票 PoC（无需 LLM 也能验证数值 grounding）
```bash
# 仅工具 + grounding 校验（对比 /api/analyze），输出数据版报告
.venv/bin/python scripts/agent_poc/run_poc.py --code 600000

# 若已配好 LLM，加上 --report 让模型基于工具数据生成可解释报告
.venv/bin/python scripts/agent_poc/run_poc.py --code 600000 --report
```

### 3) 启用 HTTP 路由（可选，默认关闭不影响主系统）
在 `main.py` 加入：
```python
from app import agent
if agent.config.AGENT_ENABLED:
    app.include_router(agent.api.router)
```
然后 `.env` 置 `AGENT_ENABLED=1`。

## 环境变量
| 变量 | 说明 | 默认 |
|---|---|---|
| `AGENT_ENABLED` | 是否启用 Agent（API 挂载开关） | `0` |
| `AGENT_LLM_BASE_URL` | OpenAI 兼容 base_url | 空（取 OPENAI_API_BASE/OPENAI_BASE_URL） |
| `AGENT_LLM_API_KEY` | API key | 空（取 OPENAI_API_KEY） |
| `AGENT_MODEL_STRONG` | 强模型（推理/报告） | `deepseek-chat` |
| `AGENT_MODEL_FAST` | 快模型（工具调度） | 同 STRONG |
| `AGENT_MAX_CANDIDATES` | 候选池上限 | `30` |
| `AGENT_MAX_TOOL_CALLS` | 工具调用预算 | `200` |
| `AGENT_DB_PATH` | 会话/复盘独立库 | `data/agent.db` |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` | 追踪（可选） | 关 |

## 验收（Phase 0）
- 单票报告数值与 `/api/analyze` **逐字段一致**（`run_poc.py` 的 grounding 校验打印 PASS/FAIL）。
- 无 LLM 时也能产出数据版报告（不空转）。

## 安全与合规
- 本包默认**只读**；不触发任何下单/写库操作。
- 报告固定附免责声明：仅供研究，不构成投资建议。
