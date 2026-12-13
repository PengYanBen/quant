"""InStock 智能选股 Agent 包（Phase 0–5 已完成）。

设计原则：**完全自包含、与主系统解耦**。
- 只有显式 import 本包时才加载重依赖（langchain / langgraph 等），不影响主系统其它模块。
- 是否启用由环境变量 ``AGENT_ENABLED`` 控制，默认关闭。
- LLM 走 OpenAI 兼容协议，provider 无关：换模型/换厂商只改 .env，不动代码。
- 所有选股工具只读、返回真实数据；写操作（加自选/模拟建仓）经人工确认（interrupt）。
- **无 LLM 也可优雅降级**：选股/研究产出“数据版”报告，离线评估纯本地可跑。

目录（对应 docs/agent-stock-selection-architecture.md §10.1）：
    config.py     环境/开关/预算/LLM 配置（provider 无关）
    llm.py        ChatOpenAI 强/快双模工厂（延迟构建；未配置返回 None -> 降级）
    tools.py      @tool 封装 services/strategies/fetchers（只读，统一信封）
    prompts.py    系统提示词 / 报告模板 / 免责声明
    state.py      AgentState(TypedDict) + 意图/评分 Pydantic 模型
    graph.py      选股状态图：parse_intent->build_pool->narrow(多策略交叉)->analyze->score->report
    deep_agent.py 深度研究：自主(create_deep_agent) + 可靠编排 两种模式
    memory.py     会话/偏好/复盘（独立 data/agent.db）
    evaluation.py 离线 walk-forward 评估（含交易成本/滑点、市场基准）
    runtime.py    运行时加固：并发/限流/审计(按大小轮转)/健康
    api.py        /api/agent/* 路由（默认不挂载，按 AGENT_ENABLED 启用）
"""

__version__ = "0.5.0"

__all__ = ["config", "llm", "tools", "prompts", "state", "graph", "deep_agent",
           "memory", "evaluation", "runtime", "api"]
