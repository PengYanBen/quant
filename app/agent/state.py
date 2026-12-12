"""Agent 状态与结构化模型。

- ``AgentState``：LangGraph 主链状态（TypedDict），字段对齐架构方案 §5.2。
- Pydantic 模型：把“选股意图 / 评分卡 / 选股清单”约束成 schema，降低幻觉（方案 §3.3）。

Phase 0 先把结构定义好（骨架），Phase 1 在 graph.py 中真正使用。
"""
from typing import TypedDict, Any, Optional

try:
    from pydantic import BaseModel, Field
    _HAS_PYD = True
except Exception:  # pragma: no cover
    _HAS_PYD = False

    class BaseModel:  # type: ignore
        pass

    def Field(default=None, **_kw):  # type: ignore
        return default


class StockIntent(BaseModel):
    """结构化选股意图（由 parse_intent 节点产出）。"""
    raw_query: str = Field(default="", description="用户原始自然语言诉求")
    industry: Optional[str] = Field(default=None, description="行业/板块，如 半导体")
    style: Optional[str] = Field(default=None, description="风格，如 低估值+资金流入")
    risk: Optional[str] = Field(default=None, description="风险偏好：低/中/高")
    horizon: Optional[str] = Field(default=None, description="持仓周期：短线/中线/长线")
    hard_filters: dict = Field(default_factory=dict,
                               description="硬过滤，如 {pe_max:20, pb_max:3, pct_min:2}")


class RankedStock(BaseModel):
    """打分排序后的一只票。"""
    code: str
    name: str = ""
    score: float = 0.0
    reasons: list = Field(default_factory=list)
    evidence: list = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """LangGraph 主链状态（示意字段，Phase 1 使用）。"""
    messages: list          # 对话消息（用户诉求 + 澄清）
    intent: dict            # StockIntent 序列化
    need_clarify: bool      # 是否需要追问
    clarify_question: str   # 追问内容
    filters: dict           # 基本面/行情过滤参数
    candidates: list        # 候选代码列表（含来源/命中原因）
    analyses: list          # 逐票分析结果
    ranked: list            # 打分排序后的 Top-N
    report: str             # 可解释报告（Markdown + 证据）
    todos: list             # 待办（Deep Agent 规划，Phase 2）
    approved: bool          # 人工是否采纳写操作
    errors: list            # 错误收集
    degraded: bool          # 降级标记（限流/无 LLM）
