"""Agent 状态与结构化模型（Phase 1 MVP）。

设计约束：
- ``AgentState`` 的取值尽量用**普通 dict/list/str**，便于 LangGraph checkpointer（msgpack）序列化；
  Pydantic 模型只在节点内部做校验/结构化输出，避免把对象塞进 state。
- ``StockIntent`` 用于 ``with_structured_output`` 抽取用户意图，降低幻觉。
"""
from typing import TypedDict, Optional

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
    """结构化选股意图（parse_intent 节点产出）。"""
    raw_query: str = Field(default="", description="用户原始自然语言诉求")
    industry: Optional[str] = Field(default=None, description="行业/板块，如 半导体、白酒")
    style: Optional[str] = Field(default=None, description="风格，如 低估值、放量突破、主力资金流入")
    risk: Optional[str] = Field(default=None, description="风险偏好：低/中/高")
    horizon: Optional[str] = Field(default=None, description="持仓周期：短线/中线/长线")
    keywords: list = Field(default_factory=list, description="诉求中的关键词")
    hard_filters: dict = Field(default_factory=dict,
                               description="硬过滤阈值，如 {pe_max:20, pb_max:3, pct_min:2, turnover_min:3, mv_min_yi:100}")


class RankedStock(BaseModel):
    """打分排序后的一只票（用于文档说明与序列化参考）。"""
    code: str
    name: str = ""
    score: float = 0.0
    reasons: list = Field(default_factory=list)
    evidence: list = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """LangGraph 主链状态（全部为可序列化的普通类型）。"""
    messages: list          # 对话消息（用户诉求 + 澄清）
    intent: dict            # StockIntent 序列化
    need_clarify: bool
    clarify_question: str
    filters: dict
    candidates: list        # [{code,name,source,snapshot}]
    analyses: list          # [{code,name,result(envelope),quote(envelope)}]
    ranked: list            # [{code,name,score,reasons,evidence,metrics}]
    report: str
    grounding: dict         # 数值 grounding 自检结果
    notes: list             # 过程说明/降级说明
    errors: list
    degraded: bool
    thread_id: str
