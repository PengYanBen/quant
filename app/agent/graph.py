"""选股状态图（LangGraph）—— Phase 0 骨架，Phase 1 完善。

主链（对齐 docs/agent-stock-selection-architecture.md §5.2）：
    START
      → parse_intent（解析意图；信息不足则 need_clarify）
      → (need_clarify? ask_user ↺ : build_pool)
      → build_pool（结构化筛选候选池）
      → narrow（多策略/因子交叉，Phase 0 直通）
      → analyze_each（逐票深度分析）
      → score_rank（打分排序）
      → write_report（可解释报告 + 免责声明）
      → END
    （写操作 commit（加自选/模拟建仓）不在本图内，Phase 2 用 interrupt() 单独 gate）

设计原则：
- **无 LLM 也能跑**：各节点走规则降级路径，产出“数据版报告”，绝不空转。
- 有 LLM 时：parse_intent 用结构化输出抽取意图，write_report 用 LLM 生成可解释报告。
- 只读：本图只调用只读工具（tools.py），不触发任何写操作。
"""
from . import config, llm
from .state import AgentState
from . import tools as T


# ------------------------------- 节点 -------------------------------
def node_parse_intent(state: AgentState) -> dict:
    query = ""
    msgs = state.get("messages") or []
    if msgs:
        last = msgs[-1]
        query = last.get("content", "") if isinstance(last, dict) else str(last)
    model = llm.get_llm(strong=False)
    intent = {"raw_query": query, "industry": None, "style": None, "risk": None,
              "horizon": None, "hard_filters": {}}
    if model is not None:
        try:
            from .state import StockIntent
            structured = model.with_structured_output(StockIntent)
            parsed = structured.invoke(
                "从用户诉求中抽取结构化选股意图。只抽取，不要编造过滤阈值；没有的字段留空。\n用户诉求：" + query
            )
            intent = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        except Exception:
            pass  # 抽取失败 -> 保留启发式空意图
    need_clarify = not query.strip()
    return {"intent": intent, "need_clarify": need_clarify,
            "clarify_question": "" if not need_clarify else "请补充你的选股诉求（行业/风格/风险偏好/持仓周期）。"}


def node_ask_user(state: AgentState) -> dict:
    # 反问由前端/对话层承担；此处仅记录，Phase 1 接 HITL/SSE
    return {}


def node_build_pool(state: AgentState) -> dict:
    intent = state.get("intent") or {}
    f = intent.get("hard_filters") or {}
    industry = intent.get("industry")
    if f or industry:
        res = T.screen_fundamental_impl(
            pe_max=f.get("pe_max"), pb_max=f.get("pb_max"), pct_min=f.get("pct_min"),
            turnover_min=f.get("turnover_min"), mv_min_yi=f.get("mv_min_yi"),
            industry=industry, limit=max(config.MAX_CANDIDATES, 10))
    else:
        res = T.get_universe_impl()
    rows = (res.get("data") or {}).get("rows") or []
    candidates = [{"code": str(r.get("code")), "name": r.get("name"),
                   "source": "screen" if (f or industry) else "universe"} for r in rows
                  if r.get("code")]
    candidates = candidates[:config.MAX_CANDIDATES]
    return {"candidates": candidates}


def node_narrow(state: AgentState) -> dict:
    # Phase 0：直通。Phase 1：叠加 run_strategy/scan_signals 交叉命中缩池。
    return {"candidates": state.get("candidates") or []}


def node_analyze_each(state: AgentState) -> dict:
    cands = (state.get("candidates") or [])[:5]  # Phase 0 限流：最多分析 5 只
    analyses = []
    for c in cands:
        r = T.analyze_stock_impl(c["code"])
        analyses.append({"code": c["code"], "name": c.get("name"), "result": r})
    return {"analyses": analyses}


def node_score_rank(state: AgentState) -> dict:
    ranked = []
    for a in state.get("analyses") or []:
        r = a.get("result") or {}
        data = r.get("data") or {}
        sig = (data.get("signals") or {})
        net = sig.get("net_score") or 0
        chip = data.get("chip_stats") or {}
        profit = chip.get("profit_ratio") or 0
        score = round(float(net) * 10 + float(profit) * 0.2, 2)  # 仅示意打分
        reasons = [f"信号净分 {net}", f"获利比例 {profit}%"]
        ranked.append({"code": a["code"], "name": a.get("name"), "score": score,
                       "reasons": reasons, "evidence": [r.get("meta")]})
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {"ranked": ranked}


def node_write_report(state: AgentState) -> dict:
    ranked = state.get("ranked") or []
    analyses = state.get("analyses") or []
    from .prompts import DISCLAIMER
    model = llm.get_llm(strong=True)
    if model is not None and analyses:
        try:
            bullets = "\n".join(f"- {a['code']} {a.get('name')}: 净分={(a['result'].get('data') or {}).get('signals',{}).get('net_score')}"
                                for a in analyses)
            txt = model.invoke(
                "基于以下工具结果撰写一份简洁的选股/分析报告（Markdown）。所有数字只能引用给定数据，不得编造。\n"
                + bullets).content
            return {"report": txt + "\n\n" + DISCLAIMER}
        except Exception:
            pass
    # 降级：数据版报告
    lines = ["## 选股分析（数据版·无 LLM）", ""]
    for x in ranked:
        lines.append(f"- **{x['code']} {x.get('name')}** 评分 {x['score']}；" + "；".join(x["reasons"]))
    md = "\n".join(lines) + "\n\n" + DISCLAIMER
    return {"report": md, "degraded": model is None}


def route_after_intent(state: AgentState) -> str:
    return "ask_user" if state.get("need_clarify") else "build_pool"


# ------------------------------- 构建图 -------------------------------
def build_select_graph(checkpointer=None):
    """构建并编译选股状态图。未配置 LLM 亦可运行（降级）。"""
    from langgraph.graph import StateGraph, START, END

    g = StateGraph(AgentState)
    g.add_node("parse_intent", node_parse_intent)
    g.add_node("ask_user", node_ask_user)
    g.add_node("build_pool", node_build_pool)
    g.add_node("narrow", node_narrow)
    g.add_node("analyze_each", node_analyze_each)
    g.add_node("score_rank", node_score_rank)
    g.add_node("write_report", node_write_report)

    g.add_edge(START, "parse_intent")
    g.add_conditional_edges("parse_intent", route_after_intent,
                            {"ask_user": "ask_user", "build_pool": "build_pool"})
    g.add_edge("ask_user", END)
    g.add_edge("build_pool", "narrow")
    g.add_edge("narrow", "analyze_each")
    g.add_edge("analyze_each", "score_rank")
    g.add_edge("score_rank", "write_report")
    g.add_edge("write_report", END)
    return g.compile(checkpointer=checkpointer)


def run_select(query: str, thread_id: str | None = None) -> dict:
    """便捷入口：跑一次选股主链，返回最终 state。"""
    app = build_select_graph()
    init = {"messages": [{"role": "user", "content": query}]}
    cfg = {"configurable": {"thread_id": thread_id}} if thread_id else None
    return app.invoke(init, cfg)
