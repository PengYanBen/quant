"""Deep Agents 深度研究子图（Phase 2 占位）。

方案 §5.3：复杂诉求（一个行业/一批票的深度对比）用 ``deepagents`` 的
规划(todo)/子代理/虚拟文件/HITL 能力来做。Phase 0/1 不启用，仅占位，
保证目录结构完整、后续可直接接入。

依赖 ``deepagents``（在 requirements-agent.txt 中以注释形式列出，Phase 2 再装）。
"""
from . import config, llm


def is_available() -> bool:
    try:
        import deepagents  # noqa: F401
        return True
    except Exception:
        return False


def create_research_agent(checkpointer=None):
    """创建一个深度研究 Deep Agent（Phase 2 实现）。

    当前若未安装 deepagents 或未配置 LLM，抛出带指引的异常，避免静默失败。
    """
    if not llm.is_available():
        raise RuntimeError("LLM 未配置：请在 .env 设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY")
    try:
        from deepagents import create_deep_agent
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "未安装 deepagents（Phase 2 依赖）。安装：.venv/bin/pip install deepagents"
        ) from e
    from .tools import ALL_TOOLS
    from .prompts import SYSTEM_PROMPT
    return create_deep_agent(
        model=llm.get_llm(strong=True),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
