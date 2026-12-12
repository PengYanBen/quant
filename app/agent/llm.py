"""LLM 工厂（OpenAI 兼容，provider 无关）。

- 延迟构建：只有真正要调用时才 import langchain_openai。
- 未配置 base_url / api_key 时返回 ``None``，由调用方优雅降级（规则选股 / 无 LLM 报告）。
- 强/快双模：强模型做复杂推理与报告，快模型做工具调度/结构化抽取。
"""
from . import config


def get_llm(strong: bool = True, temperature: float = 0.0):
    """返回一个 ChatOpenAI 实例；未配置则返回 None。"""
    if not config.llm_configured():
        return None
    from langchain_openai import ChatOpenAI

    model = config.MODEL_STRONG if strong else config.MODEL_FAST
    return ChatOpenAI(
        model=model,
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY,
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )


def is_available() -> bool:
    return config.llm_configured()
