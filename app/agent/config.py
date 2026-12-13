"""Agent 配置：全部通过环境变量注入，**provider 无关**（OpenAI 兼容协议）。

换 LLM 只需改 ``.env``（不改代码）：
    AGENT_LLM_BASE_URL   例: https://api.deepseek.com/v1
    AGENT_LLM_API_KEY    你的 key（占位时留空 -> 自动降级为无 LLM 模式）
    AGENT_MODEL_STRONG   复杂推理模型，例: deepseek-chat / qwen-plus / gpt-4o-mini
    AGENT_MODEL_FAST     工具调度/格式化用的快模型（不填则同 STRONG）

DeepSeek / Qwen(DashScope compatible-mode) / OpenAI / vLLM / LiteLLM 都走同一套，
因为都实现 OpenAI 的 /chat/completions 兼容协议。

本模块不修改主系统任何行为，只读取环境变量。
"""
import os
from pathlib import Path

_BASE = Path(__file__).resolve().parent.parent.parent  # 项目根目录 quant/


def _ensure_dotenv_loaded():
    """复用主配置模块加载 .env（import 触发即可），不修改它。"""
    try:
        from app import config as _c  # noqa: F401
    except Exception:
        pass


_ensure_dotenv_loaded()


def _s(name: str, default: str = "") -> str:
    v = os.getenv(name)
    return default if v is None or v == "" else v


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _b(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# --------------------------- 开关 ---------------------------
AGENT_ENABLED = _b("AGENT_ENABLED", False)

# --------------------------- LLM（OpenAI 兼容）---------------------------
# base_url 解析优先级：显式 AGENT_LLM_BASE_URL → OPENAI_API_BASE → OPENAI_BASE_URL
LLM_BASE_URL = _s("AGENT_LLM_BASE_URL") or _s("OPENAI_API_BASE") or _s("OPENAI_BASE_URL")
LLM_API_KEY = _s("AGENT_LLM_API_KEY") or _s("OPENAI_API_KEY")
MODEL_STRONG = _s("AGENT_MODEL_STRONG", "deepseek-chat")
MODEL_FAST = _s("AGENT_MODEL_FAST", MODEL_STRONG)

# --------------------------- 预算 / 上限 ---------------------------
MAX_CANDIDATES = _i("AGENT_MAX_CANDIDATES", 30)
MAX_TOOL_CALLS = _i("AGENT_MAX_TOOL_CALLS", 200)
# 逐票深度分析上限（不超过候选池；Phase 5 可配）
ANALYZE_TOP_N = _i("AGENT_ANALYZE_TOP_N", 5)

# ---- 功能灰度开关（Phase 4）----
FEATURE_SELECT = _b("AGENT_FEATURE_SELECT", True)
FEATURE_RESEARCH = _b("AGENT_FEATURE_RESEARCH", True)

# --------------------------- 存储（独立库，避免污染行情库）---------------------------
AGENT_DB_PATH = _s("AGENT_DB_PATH", str(_BASE / "data" / "agent.db"))

# --------------------------- 观测（LangSmith，可选）---------------------------
LANGSMITH_TRACING = _b("LANGSMITH_TRACING", False)
LANGSMITH_API_KEY = _s("LANGSMITH_API_KEY")


def llm_configured() -> bool:
    """是否已配置可用的 LLM 端点（base_url + api_key 都存在）。"""
    return bool(LLM_BASE_URL and LLM_API_KEY)


def summary() -> dict:
    """健康检查用的安全摘要（**不包含 key 明文**）。"""
    return {
        "enabled": AGENT_ENABLED,
        "llm_configured": llm_configured(),
        "base_url": LLM_BASE_URL or None,
        "model_strong": MODEL_STRONG,
        "model_fast": MODEL_FAST,
        "max_candidates": MAX_CANDIDATES,
        "max_tool_calls": MAX_TOOL_CALLS,
        "feature_select": FEATURE_SELECT,
        "feature_research": FEATURE_RESEARCH,
        "agent_db": AGENT_DB_PATH,
        "langsmith_tracing": LANGSMITH_TRACING,
    }


# --------------------------- LangSmith 追踪接线（Phase 5）---------------------------
def _enable_langsmith_if_configured() -> None:
    """当 LANGSMITH_TRACING=true 且配置了 key 时，导出 langsmith/langchain SDK 识别的环境变量，
    使追踪真正生效（此前仅有开关但未接线）。"""
    if LANGSMITH_TRACING and LANGSMITH_API_KEY:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", LANGSMITH_API_KEY)
        os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "instock-agent"))


_enable_langsmith_if_configured()
