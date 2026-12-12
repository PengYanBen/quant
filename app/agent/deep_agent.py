"""Deep Agents 深度研究子图（Phase 2）。

两条路径并存（对齐 architecture §5.3 / §12 Phase 2）：

1) **自主模式** ``run_research_autonomous``：真正接入 ``deepagents.create_deep_agent``。
   主代理规划调度，子代理（technical/fundamental/capital_flow/risk）用 ``task`` 工具分工，
   通过 FilesystemBackend 把中间产物写入虚拟文件；``interrupt_on`` 对写操作做人工复核。
   —— 已在真实模型上验证可自主写出多份 grounded 分析文件；但推理型模型下整体较慢。

2) **可靠编排模式** ``run_research``（默认，供 API/Demo/验收）：
   确定性编排 技术/基本面/风险 三个"子代理角色" -> 各写虚拟文件 -> 主代理 LLM 综合报告。
   —— 快速、稳定、可测试；同样具备「子代理分解 + 虚拟文件复用 + 全程可追溯 + SSE 流式」。

自包含、可选：仅在调用时构造，不影响 Phase 0/1 与主系统。
"""
import json
import re
import time
import uuid
from pathlib import Path

from . import config, llm, prompts
from . import tools as T

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover
    def tool(fn=None, **_k):
        return fn if fn else (lambda f: f)

WORKSPACE_ROOT = Path(config.AGENT_DB_PATH).parent / "agent_workspace"


RESEARCH_SYSTEM_PROMPT = """你是 InStock 深度研究智能体（Deep Research），面向 A 股研究与学习。

工作流程：
1) 先用工具确认研究对象与真实数据（get_universe / screen_fundamental 选候选，或用户给定代码）。
2) 用 task 工具把任务拆给子代理：technical（技术面）、fundamental（基本面）、capital_flow（资金面）、risk（风险面）。
3) 每个子代理把结论用 write_file 写入虚拟文件（如 /analyses/technical_<代码>.md）；主代理最后汇总。
4) 综合成深度研究报告，写入 /report.md，并在最终回答中返回报告正文。

铁律：所有数字必须来自工具返回，严禁编造，缺失写“数据缺失”；标注来源与 as-of；只有日线、择时为收盘口径；
加自选/建仓等写操作必须调用 propose_watchlist 并经人工确认；结尾附免责声明。"""


@tool
def propose_watchlist(code: str, reason: str = "") -> dict:
    """【写操作·需人工确认】把某股票加入自选/观察清单的提议。调用后需人工复核批准。"""
    try:
        from . import runtime
        runtime.audit("agent.writeop.propose_watchlist", code=code, reason=reason)
    except Exception:
        pass
    return {"ok": True, "proposed": code, "reason": reason, "status": "awaiting_human_approval"}


def _subagents():
    """子代理定义（SubAgent dict）。"""
    return [
        {"name": "technical", "mode": "isolated",
         "description": "技术面分析师：技术指标/买卖信号/K线形态/筹码，产出 /analyses/technical_<code>.md",
         "tools": [T.analyze_stock, T.get_quote],
         "system_prompt": "你是技术面分析师。用 analyze_stock/get_quote 取真实数据，分析趋势/指标/信号/形态/筹码；"
                          "用 write_file 写入 /analyses/technical_<code>.md，并返回一句话摘要。禁止编造，标注来源与 as-of。"},
        {"name": "fundamental", "mode": "isolated",
         "description": "基本面分析师：PE/PB/行业/市值/估值，产出 /analyses/fundamental_<code>.md",
         "tools": [T.get_quote, T.screen_fundamental, T.get_universe],
         "system_prompt": "你是基本面分析师。用 get_quote/screen_fundamental 取真实数据，分析估值与行业；"
                          "写入 /analyses/fundamental_<code>.md。数据缺失如实说明。"},
        {"name": "capital_flow", "mode": "isolated",
         "description": "资金面分析师：资金流/人气，产出 /analyses/capital_flow_<code>.md",
         "tools": [T.get_quote, T.screen_fundamental],
         "system_prompt": "你是资金面分析师。基于可得数据（get_quote/screen_fundamental）分析资金面；"
                          "写入 /analyses/capital_flow_<code>.md。数据缺失如实说明（本环境资金流数据源可能不可用）。"},
        {"name": "risk", "mode": "isolated",
         "description": "风险分析师：超买超卖/回撤/大盘温度，产出 /analyses/risk_<code>.md",
         "tools": [T.analyze_stock, T.market_overview],
         "system_prompt": "你是风险分析师。用 analyze_stock/market_overview 取真实数据，评估个股与大盘风险，"
                          "写入 /analyses/risk_<code>.md。"},
    ]


def _workspace(run_id: str) -> Path:
    d = WORKSPACE_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _list_ws(ws: Path):
    out = []
    try:
        for p in sorted(Path(ws).rglob("*")):
            if p.is_file():
                out.append({"path": "/" + str(p.relative_to(ws)), "bytes": p.stat().st_size})
    except Exception:
        pass
    return out


def is_available() -> bool:
    return llm.is_available()


# ============================================================================
# 自主模式：deepagents.create_deep_agent
# ============================================================================
def build_research_agent(run_id: str = None, checkpointer="auto"):
    if not llm.is_available():
        raise RuntimeError("LLM 未配置：请设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY")
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend

    if checkpointer == "auto":
        try:
            from .graph import _make_checkpointer
            checkpointer = _make_checkpointer()
        except Exception:
            checkpointer = None

    run_id = run_id or ("research-" + uuid.uuid4().hex[:10])
    ws = _workspace(run_id)
    backend = FilesystemBackend(root_dir=str(ws))
    tools = [T.analyze_stock, T.get_quote, T.screen_fundamental, T.get_universe,
             T.market_overview, T.backtest_strategy, T.run_strategy, T.scan_signals,
             propose_watchlist]
    agent = create_deep_agent(
        model=llm.get_llm(strong=True), tools=tools,
        system_prompt=RESEARCH_SYSTEM_PROMPT, subagents=_subagents(),
        backend=backend, interrupt_on={"propose_watchlist": True}, checkpointer=checkpointer,
    )
    return agent, ws, run_id


def _extract_trace(messages):
    trace = []
    for m in messages:
        tcs = getattr(m, "tool_calls", None)
        if tcs:
            for tc in tcs:
                trace.append({"tool": tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None),
                              "args": tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)})
    return trace


def run_research_autonomous(query: str, run_id: str = None):
    """deepagents 自主深度研究（子代理 task + 虚拟文件 + HITL）。较慢但最"自主"。"""
    agent, ws, run_id = build_research_agent(run_id=run_id)
    cfg = {"configurable": {"thread_id": run_id}}
    t0 = time.time()
    state = agent.invoke({"messages": [{"role": "user", "content": query}]}, cfg)
    msgs = state.get("messages", [])
    final = msgs[-1] if msgs else None
    report = str(getattr(final, "content", final) or "")
    if "不构成任何投资建议" not in report:
        report = report + "\n\n" + prompts.DISCLAIMER
    return {"run_id": run_id, "query": query, "report": report, "mode": "autonomous",
            "elapsed_sec": round(time.time() - t0, 1), "n_messages": len(msgs),
            "trace": _extract_trace(msgs), "workspace_dir": str(ws),
            "files": _list_ws(ws), "degraded": False}


# ============================================================================
# 可靠编排模式（默认）：子代理角色 -> 虚拟文件 -> LLM 综合
# ============================================================================
def _extract_codes(query: str):
    codes = re.findall(r"(?<!\d)([0368]\d{5})(?!\d)", query or "")
    seen, out = set(), []
    for c in codes:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def _name_of(code: str) -> str:
    try:
        return (T.get_quote_impl(code).get("data") or {}).get("name") or code
    except Exception:
        return code


def _tech_md(code, name):
    t = T.analyze_stock_impl(code); q = T.get_quote_impl(code)
    d = t.get("data") or {}; latest = d.get("latest") or {}; sig = d.get("signals") or {}
    chip = d.get("chip_stats") or {}; quote = q.get("data") or {}
    md = ("# %s（%s）技术面深度分析\n\n"
          "- 来源：analyze_stock（%s，asof %s）；get_quote（asof %s）\n"
          "- 最新指标：DIF=%s DEA=%s MACD=%s K=%s D=%s J=%s\n"
          "- 买卖研判：%s（买%s/卖%s/净%s）\n"
          "- 筹码：获利盘 %s%%，平均成本 %s，90%%区间 %s，集中度 %s\n"
          "- 快照：价 %s，涨跌 %s%%，PE %s，PB %s，行业 %s（None=数据缺失）\n") % (
        name, code, t.get("meta", {}).get("source"), t.get("meta", {}).get("asof"), q.get("meta", {}).get("asof"),
        latest.get("DIF"), latest.get("DEA"), latest.get("MACD"), latest.get("K"), latest.get("D"), latest.get("J"),
        sig.get("recommendation"), sig.get("buy_score"), sig.get("sell_score"), sig.get("net_score"),
        chip.get("profit_ratio"), chip.get("avg_cost"), chip.get("cost_90"), chip.get("concentration"),
        quote.get("price"), quote.get("pct_chg"), quote.get("pe"), quote.get("pb"), quote.get("industry"))
    return md, {"subagent": "technical", "code": code, "asof": t.get("meta", {}).get("asof")}


def _fund_md(code, name):
    q = T.get_quote_impl(code); quote = q.get("data") or {}
    md = ("# %s（%s）基本面 / 估值分析\n\n"
          "- 来源：get_quote（asof %s）\n"
          "- PE=%s，PB=%s，总市值=%s，流通市值=%s，行业=%s，换手=%s\n"
          "- 说明：字段为 None 表示行情快照缺失，如实标注、不编造。\n") % (
        name, code, q.get("meta", {}).get("asof"),
        quote.get("pe"), quote.get("pb"), quote.get("total_mv"), quote.get("circ_mv"),
        quote.get("industry"), quote.get("turnover"))
    return md, {"subagent": "fundamental", "code": code, "asof": q.get("meta", {}).get("asof")}


def _risk_md(code, name):
    t = T.analyze_stock_impl(code); d = t.get("data") or {}
    sig = d.get("signals") or {}; chip = d.get("chip_stats") or {}
    mo = T.market_overview_impl(); mod = mo.get("data") or {}
    md = ("# %s（%s）风险面深度分析\n\n"
          "- 来源：analyze_stock（asof %s）；market_overview（asof %s）\n"
          "- 超买/超卖研判：%s（买%s/卖%s/净%s）\n"
          "- 筹码获利盘 %s%%（越高获利了结压力越大）\n"
          "- 大盘温度：涨%s/跌%s/平%s，涨停%s/跌停%s\n") % (
        name, code, t.get("meta", {}).get("asof"), mo.get("meta", {}).get("asof"),
        sig.get("recommendation"), sig.get("buy_score"), sig.get("sell_score"), sig.get("net_score"),
        chip.get("profit_ratio"),
        mod.get("up"), mod.get("down"), mod.get("flat"), mod.get("limit_up"), mod.get("limit_down"))
    return md, {"subagent": "risk", "code": code, "asof": t.get("meta", {}).get("asof")}


def _synthesize(query, evidence_text):
    from .prompts import DISCLAIMER
    model = llm.get_llm(strong=True)
    if model is None:
        return "## 深度研究汇总（数据版·无 LLM）\n\n" + evidence_text + "\n\n" + DISCLAIMER
    try:
        msg = model.invoke([
            {"role": "system", "content": prompts.SELECTION_SYSTEM_PROMPT},
            {"role": "user", "content": (
                "用户深度研究诉求：%s\n\n以下是各子代理写入虚拟文件的分析（全部为工具真实数据）：\n%s\n\n"
                "请综合成一份**深度对比研究报告**（Markdown）：一、结论（逐票按优先级，各一句话理由）；"
                "二、逐票多维分析（技术面/基本面/风险要点，标注来源与 as-of）；三、组合视角与风险提示。"
                "所有数字只能引用上述证据，禁止编造；缺失写\"数据缺失\"；结尾附免责声明。") % (query, evidence_text)},
        ])
        rep = getattr(msg, "content", "") or ""
    except Exception:
        rep = ""
    if not rep.strip():
        return "## 深度研究汇总（合成失败，数据版）\n\n" + evidence_text + "\n\n" + DISCLAIMER
    if "不构成任何投资建议" not in rep:
        rep = rep + "\n\n" + DISCLAIMER
    return rep


def _resolve_codes(query):
    codes = _extract_codes(query)
    note = None
    if not codes:
        uni = T.get_universe_impl()
        codes = [r.get("code") for r in (uni.get("data") or {}).get("rows") or []][:3]
        note = "未在诉求中识别到股票代码，取核心自选池前 3 只演示"
    return [c for c in codes if c][:3], note


def run_research(query: str, run_id: str = None):
    """可靠编排模式：技术/基本面/风险 子代理各写虚拟文件 -> 主代理 LLM 综合报告。"""
    codes, note = _resolve_codes(query)
    run_id = run_id or ("research-" + uuid.uuid4().hex[:10])
    ws = _workspace(run_id); (ws / "analyses").mkdir(parents=True, exist_ok=True)
    t0 = time.time(); trace = []; evidence = []
    for code in codes:
        name = _name_of(code)
        for role, fn in (("technical", _tech_md), ("fundamental", _fund_md), ("risk", _risk_md)):
            try:
                md, ev = fn(code, name)
            except Exception as e:  # noqa
                md, ev = ("# %s %s 分析失败：%s\n" % (code, role, e)), {"subagent": role, "code": code}
            (ws / "analyses" / ("%s_%s.md" % (role, code))).write_text(md, encoding="utf-8")
            trace.append({"subagent": role, "code": code, "file": "/analyses/%s_%s.md" % (role, code)})
            evidence.append(md)
    report = _synthesize(query, "\n\n---\n\n".join(evidence))
    try:
        (ws / "report.md").write_text(report, encoding="utf-8")
    except Exception:
        pass
    return {"run_id": run_id, "query": query, "report": report, "mode": "orchestrated",
            "codes": codes, "elapsed_sec": round(time.time() - t0, 1), "trace": trace,
            "workspace_dir": str(ws), "files": _list_ws(ws),
            "note": note, "degraded": not llm.is_available()}


def stream_research(query: str, run_id: str = None):
    """SSE：逐步产出 子代理->虚拟文件 + 综合报告 的过程事件（可靠编排模式）。"""
    codes, note = _resolve_codes(query)
    run_id = run_id or ("research-" + uuid.uuid4().hex[:10])
    ws = _workspace(run_id); (ws / "analyses").mkdir(parents=True, exist_ok=True)
    yield {"event": "start", "run_id": run_id, "workspace": str(ws), "codes": codes, "note": note}
    evidence = []
    for code in codes:
        name = _name_of(code)
        for role, fn in (("technical", _tech_md), ("fundamental", _fund_md), ("risk", _risk_md)):
            try:
                md, ev = fn(code, name)
            except Exception as e:  # noqa
                md = "# %s %s 失败：%s\n" % (code, role, e)
            (ws / "analyses" / ("%s_%s.md" % (role, code))).write_text(md, encoding="utf-8")
            evidence.append(md)
            yield {"event": "subagent", "subagent": role, "code": code,
                   "file": "/analyses/%s_%s.md" % (role, code)}
    yield {"event": "synthesis", "message": "子代理完成，主代理综合中…"}
    report = _synthesize(query, "\n\n---\n\n".join(evidence))
    try:
        (ws / "report.md").write_text(report, encoding="utf-8")
    except Exception:
        pass
    yield {"event": "report", "report": report}
    yield {"event": "files", "files": _list_ws(ws)}
    yield {"event": "done", "run_id": run_id}
