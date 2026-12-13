"""选股状态图（LangGraph）—— Phase 1 · MVP 智能选股。

主链（对齐 architecture §5.2）：
    START → parse_intent →(need_clarify? ask_user : build_pool) → narrow
          → analyze_each → score_rank → write_report → END

要点：
- **自然语言 → 候选池 → 逐票分析 → 打分 → 可解释报告**。
- 有 LLM：parse_intent 用结构化输出；write_report 用 LLM 基于工具证据生成报告。
- 无 LLM：启发式意图 + 数据版报告（降级，不空转）。
- **数值 grounding 自检**：报告中出现的每个数字都要能在工具证据里找到（容差匹配），
  返回 grounding 比率，作为“数值可信”的量化验收。
- 只读：所有节点只调用只读工具（tools.py），不触发写操作。
- 会话持久化：可选 SqliteSaver checkpointer（thread_id = 会话 ID）。
"""
import json
import re

from . import config, llm, prompts
from .state import AgentState
from . import tools as T


# --------------------------------- helpers ---------------------------------
def _last_user_text(state: AgentState) -> str:
    msgs = state.get("messages") or []
    if not msgs:
        return ""
    m = msgs[-1]
    return m.get("content", "") if isinstance(m, dict) else str(m)


def _num_tokens(text: str):
    """抽取文本中的所有数字（含小数/负号/百分号前数字）。"""
    out = []
    for s in re.findall(r"-?\d+(?:\.\d+)?", text or ""):
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _grounding_check(report: str, evidence_obj) -> dict:
    """数值二次校验：report 里每个数字是否能在 evidence 里找到（容差匹配）。"""
    ev_text = json.dumps(evidence_obj, ensure_ascii=False, default=str)
    ev_nums = _num_tokens(ev_text)
    rep_nums = _num_tokens(report)
    if not rep_nums:
        return {"checked": 0, "matched": 0, "ratio": 1.0, "missing_sample": []}
    matched, missing = 0, []
    for r in rep_nums:
        hit = False
        for e in ev_nums:
            tol = max(0.01, abs(e) * 0.02)
            if abs(e - r) <= tol:
                hit = True
                break
        if hit:
            matched += 1
        else:
            missing.append(r)
    return {"checked": len(rep_nums), "matched": matched,
            "ratio": round(matched / len(rep_nums), 3),
            "missing_sample": sorted(set(missing))[:15]}


# --------------------------------- 节点 ---------------------------------
def node_parse_intent(state: AgentState) -> dict:
    import re as _re
    import json as _json
    query = _last_user_text(state)
    intent = {"raw_query": query, "industry": None, "style": None, "risk": None,
              "horizon": None, "keywords": [], "hard_filters": {}}
    model = llm.get_llm(strong=False)
    if model is not None and query.strip():
        try:
            sys_p = "你是信息抽取器。只输出一个 JSON 对象，不要任何解释或 Markdown。"
            usr = ("从用户诉求抽取选股意图，输出 JSON，字段：industry(string|null), style(string|null), "
                   "risk(string|null), horizon(string|null), keywords(array), "
                   "hard_filters(object，仅含用户明确给出的数值阈值 pe_max/pb_max/pct_min/turnover_min/mv_min_yi)。\n"
                   "用户诉求：" + query)
            msg = model.invoke([{"role": "system", "content": sys_p}, {"role": "user", "content": usr}])
            txt = getattr(msg, "content", "") or ""
            m = _re.search(r"\{[\s\S]*\}", txt)
            if m:
                data = _json.loads(m.group(0))
                for k in ("industry", "style", "risk", "horizon", "keywords", "hard_filters"):
                    if k in data and data[k] not in (None, "", [], {}):
                        intent[k] = data[k]
        except Exception:
            pass
    # 关键词/正则兜底（不依赖模型，保证可用）
    if not intent.get("industry"):
        for kw in ("半导体", "芯片", "白酒", "医药", "新能源", "银行", "证券", "汽车", "光伏", "军工", "消费", "地产", "人工智能"):
            if kw in query:
                intent["industry"] = kw
                break
    hf = dict(intent.get("hard_filters") or {})
    mpe = _re.search(r"(?:PE|市盈率)\s*(?:小于等于|小于|低于|不超过|不高于|<|≤)?\s*(\d+(?:\.\d+)?)", query, _re.I)
    if mpe and "pe_max" not in hf:
        hf["pe_max"] = float(mpe.group(1))
    mpb = _re.search(r"(?:PB|市净率)\s*(?:小于等于|小于|低于|不超过|不高于|<|≤)?\s*(\d+(?:\.\d+)?)", query, _re.I)
    if mpb and "pb_max" not in hf:
        hf["pb_max"] = float(mpb.group(1))
    intent["hard_filters"] = hf
    need_clarify = not query.strip()
    return {"intent": intent, "need_clarify": need_clarify,
            "clarify_question": "" if not need_clarify else "请补充选股诉求：行业/风格/风险偏好/持仓周期（或直接说想找什么样的股票）。"}


def node_ask_user(state: AgentState) -> dict:
    return {"report": ""}


def node_build_pool(state: AgentState) -> dict:
    intent = state.get("intent") or {}
    f = intent.get("hard_filters") or {}
    industry = intent.get("industry")
    has_filter = bool(f) or bool(industry)
    cand = {}

    res = T.screen_fundamental_impl(pe_max=f.get("pe_max"), pb_max=f.get("pb_max"),
                                    pct_min=f.get("pct_min"), turnover_min=f.get("turnover_min"),
                                    mv_min_yi=f.get("mv_min_yi"), industry=industry,
                                    limit=max(config.MAX_CANDIDATES, 20))
    for r in (res.get("data") or {}).get("rows") or []:
        c = str(r.get("code") or "")
        if c:
            cand[c] = {"code": c, "name": r.get("name"), "source": "screen",
                       "snapshot": {k: r.get(k) for k in ("price", "pct_chg", "pe", "pb", "turnover", "industry")}}

    notes = []
    fill_universe = (not has_filter and len(cand) < 5) or (has_filter and len(cand) == 0)
    if fill_universe:
        uni = T.get_universe_impl()
        for r in (uni.get("data") or {}).get("rows") or []:
            c = str(r.get("code") or "")
            if c and c not in cand:
                cand[c] = {"code": c, "name": r.get("name"), "source": "universe",
                           "snapshot": {k: r.get(k) for k in ("price", "pct_chg", "pe", "pb", "industry")}}
        if has_filter:
            notes.append("行业/条件在实时快照中无命中，已回退核心自选池演示（受 spot 快照覆盖范围限制）")

    candidates = list(cand.values())[:config.MAX_CANDIDATES]
    notes.insert(0, "候选池 %d 只（has_filter=%s）" % (len(candidates), has_filter))
    return {"candidates": candidates, "notes": (state.get("notes") or []) + notes}


def node_narrow(state: AgentState) -> dict:
    """Phase 5：多策略交叉缩池（真实缩池，非直通）。

    - 检测诉求中的风格/策略关键词 -> 在候选内跑对应内置策略（run_strategy）；
    - 多策略命中取**交集**，交集不足 3 只则回退**并集**，仍不足回退原池；
    - 无策略关键词但候选过多（>8）时，用买卖信号扫描（scan_signals）保留有明确信号的票；
    - 任何情况下保证 >=3 只或回退原池，不影响主链。
    """
    q = _last_user_text(state)
    cands = list(state.get("candidates") or [])
    notes = list(state.get("notes") or [])
    if len(cands) <= 3:
        return {"candidates": cands, "notes": notes}

    kw_map = [("突破", "break_platform"), ("平台", "break_platform"),
              ("均线", "ma_bull"), ("多头", "ma_bull"),
              ("放量", "vol_up"), ("海龟", "turtle"),
              ("回踩", "pullback_ma250"), ("年线", "pullback_ma250"),
              ("停机坪", "tarmac"), ("旗形", "high_narrow_flag"),
              ("低波", "low_atr_growth"), ("低ATR", "low_atr_growth")]
    detected = []
    for kw, key in kw_map:
        if kw in q and key not in detected:
            detected.append(key)

    codes = [str(c.get("code")) for c in cands]
    scan_codes = codes[:12]  # 限流：最多扫描 12 只，控制上游请求量
    narrowed = None

    if detected:
        hit_sets, applied = [], []
        for key in detected:
            r = T.run_strategy_impl(key, codes=scan_codes, limit=len(scan_codes))
            matched = {str(m.get("code")) for m in ((r.get("data") or {}).get("matched") or [])}
            hit_sets.append(matched)
            applied.append("%s:%d" % (key, len(matched)))
        if hit_sets:
            inter = set.intersection(*hit_sets) if len(hit_sets) > 1 else set(hit_sets[0])
            union = set().union(*hit_sets)
            pick = inter if len(inter) >= 3 else (union if len(union) >= 3 else None)
            if pick:
                narrowed = pick
                notes.append("多策略交叉[%s] -> 选 %d 只（交集 %d / 并集 %d）" % (
                    ", ".join(applied), len(pick), len(inter), len(union)))

    if narrowed is None and len(cands) > 8:
        r = T.scan_signals_impl(codes=scan_codes, limit=len(scan_codes))
        sig_codes = {str(x.get("code")) for x in ((r.get("data") or {}).get("rows") or [])}
        pick = sig_codes & set(scan_codes)
        if len(pick) >= 3:
            narrowed = pick
            notes.append("信号扫描缩池：%d 只有明确买卖信号" % len(narrowed))

    if not narrowed:
        notes.append("候选池无需进一步交叉缩池（%d 只，保持原样）" % len(cands))
        return {"candidates": cands, "notes": notes}

    kept = [c for c in cands if str(c.get("code")) in narrowed]
    if len(kept) < 3:
        notes.append("交叉后不足 3 只，回退原候选池")
        return {"candidates": cands, "notes": notes}
    return {"candidates": kept, "notes": notes}


def node_analyze_each(state: AgentState) -> dict:
    """逐票深度分析。深度上限由 AGENT_ANALYZE_TOP_N 控制；并遵守 AGENT_MAX_TOOL_CALLS 工具预算。"""
    all_cands = state.get("candidates") or []
    top_n = max(1, min(len(all_cands), int(getattr(config, "ANALYZE_TOP_N", 5))))
    budget = max(2, int(getattr(config, "MAX_TOOL_CALLS", 200)))
    notes = list(state.get("notes") or [])
    analyses = []
    used = 0
    for c in all_cands[:top_n]:
        if used + 2 > budget:  # 每次 analyze_stock + get_quote 计 2 次工具调用
            notes.append("触及工具调用预算 AGENT_MAX_TOOL_CALLS=%d，提前停止（已分析 %d 只）" % (budget, len(analyses)))
            break
        r = T.analyze_stock_impl(c["code"]); used += 1
        q = T.get_quote_impl(c["code"]); used += 1
        analyses.append({"code": c["code"], "name": c.get("name"),
                         "source": c.get("source"), "result": r, "quote": q})
    return {"analyses": analyses, "notes": notes}


def _score_one(a: dict):
    data = (a.get("result") or {}).get("data") or {}
    sig = data.get("signals") or {}
    chip = data.get("chip_stats") or {}
    quote = (a.get("quote") or {}).get("data") or {}
    net = sig.get("net_score") or 0
    profit = chip.get("profit_ratio")
    pct = quote.get("pct_chg")
    pe = quote.get("pe")
    score, reasons = 0.0, []
    score += float(net) * 8
    reasons.append(f"买卖信号净分 {net}")
    if profit is not None:
        score += max(0.0, float(profit) - 50) * 0.1
        reasons.append(f"获利盘 {profit}%")
    if pct is not None:
        score += float(pct)
        reasons.append(f"当日涨跌 {pct}%")
    if pe is not None and float(pe) > 0:
        score += max(0.0, 30 - float(pe)) * 0.3
        reasons.append(f"PE {pe}")
    metrics = {"net_score": net, "profit_ratio": profit, "pct_chg": pct, "pe": pe}
    return round(score, 2), reasons, metrics


def node_score_rank(state: AgentState) -> dict:
    ranked = []
    for a in state.get("analyses") or []:
        res = a.get("result") or {}
        data = res.get("data") or {}
        score, reasons, metrics = _score_one(a)
        evidence = []
        if res.get("meta"):
            evidence.append({"stock": a["code"], "tool": "analyze_stock", **res["meta"]})
        if (a.get("quote") or {}).get("meta"):
            evidence.append({"stock": a["code"], "tool": "get_quote", **(a["quote"]["meta"])})
        ranked.append({"code": a["code"], "name": a.get("name") or data.get("name"),
                       "score": score, "reasons": reasons, "metrics": metrics,
                       "evidence": evidence,
                       "signals": {"recommendation": (data.get("signals") or {}).get("recommendation"),
                                   "net_score": (data.get("signals") or {}).get("net_score")},
                       "chip": data.get("chip_stats")})
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {"ranked": ranked}


def _evidence_digest(state: AgentState) -> str:
    lines = []
    for a in (state.get("analyses") or [])[:5]:
        res = a.get("result") or {}
        d = res.get("data") or {}
        sig = d.get("signals") or {}
        chip = d.get("chip_stats") or {}
        quote = (a.get("quote") or {}).get("data") or {}
        asof = (res.get("meta") or {}).get("asof")
        sig_reasons = "; ".join(s.get("reason", "") for s in (sig.get("signals") or [])[:4])
        lines.append(
            f"- {a['code']} {a.get('name')}（来源 {res.get('meta',{}).get('source')}，asof {asof}）："
            f"最新DIF={d.get('latest',{}).get('DIF')},DEA={d.get('latest',{}).get('DEA')},MACD={d.get('latest',{}).get('MACD')},"
            f"K={d.get('latest',{}).get('K')},D={d.get('latest',{}).get('D')},J={d.get('latest',{}).get('J')}; "
            f"研判={sig.get('recommendation')}(净分{sig.get('net_score')},买{sig.get('buy_score')},卖{sig.get('sell_score')}); "
            f"信号要点={sig_reasons or '无'}; "
            f"获利盘={chip.get('profit_ratio')}%,平均成本={chip.get('avg_cost')},90%区间={chip.get('cost_90')}; "
            f"快照: 价格={quote.get('price')},涨跌={quote.get('pct_chg')}%,PE={quote.get('pe')},PB={quote.get('pb')},行业={quote.get('industry')}"
        )
    return "\n".join(lines)


def node_write_report(state: AgentState) -> dict:
    ranked = state.get("ranked") or []
    analyses = state.get("analyses") or []
    if not analyses:
        return {"report": "未能获取到可分析的候选股（可能上游限流或筛选无结果）。" + "\n\n" + prompts.DISCLAIMER,
                "degraded": True}

    evidence_obj = {
        "ranked": [{k: v for k, v in r.items() if k in ("code", "name", "score", "reasons", "metrics", "signals", "chip")} for r in ranked],
        "stocks": [{ "code": a["code"], "name": a.get("name"),
                     "analyze": a.get("result"), "quote": a.get("quote")} for a in analyses],
    }
    model = llm.get_llm(strong=True)
    report = ""
    if model is not None:
        try:
            evidence_text = _evidence_digest(state)
            prompt = prompts.SELECTION_REPORT_PROMPT.format(
                query=_last_user_text(state),
                intent=json.dumps(state.get("intent") or {}, ensure_ascii=False),
                evidence=evidence_text)
            msg = model.invoke([{"role": "system", "content": prompts.SELECTION_SYSTEM_PROMPT},
                                {"role": "user", "content": prompt}])
            report = getattr(msg, "content", "") or ""
        except Exception as e:  # noqa
            report = ""
            state_note = f"LLM 报告生成失败，降级为数据版：{e}"
        else:
            state_note = None
    else:
        state_note = None

    degraded = False
    if not report:
        # 降级：数据版报告
        degraded = True
        lines = ["## 智能选股分析（数据版·无 LLM 可用）", ""]
        for r in ranked:
            lines.append(f"- **{r['code']} {r.get('name')}** 评分 {r['score']}；" + "；".join(r["reasons"]))
        report = "\n".join(lines)

    if prompts.DISCLAIMER not in report:
        report = report + "\n\n" + prompts.DISCLAIMER

    ground = _grounding_check(report, evidence_obj)
    notes = list(state.get("notes") or [])
    if state_note:
        notes.append(state_note)
    if ground["ratio"] < 1.0 and ground["checked"] > 0:
        notes.append(f"数值自检：{ground['matched']}/{ground['checked']} 个数字可在证据中找到（可能含模型归纳性表述）")
    return {"report": report, "grounding": ground, "degraded": degraded, "notes": notes}


def route_after_intent(state: AgentState) -> str:
    return "ask_user" if state.get("need_clarify") else "build_pool"


# --------------------------------- 构建图 ---------------------------------
def _make_checkpointer():
    try:
        import sqlite3
        from pathlib import Path
        from langgraph.checkpoint.sqlite import SqliteSaver
        p = Path(config.AGENT_DB_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return None


def build_select_graph(checkpointer="auto"):
    from langgraph.graph import StateGraph, START, END

    if checkpointer == "auto":
        checkpointer = _make_checkpointer()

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


def run_select(query: str, thread_id: str = None) -> dict:
    """便捷入口：跑一次选股主链，返回最终 state（含 report / ranked / intent / grounding）。"""
    app = build_select_graph(checkpointer=("auto" if thread_id else None))
    init = {"messages": [{"role": "user", "content": query}], "thread_id": thread_id or ""}
    cfg = {"configurable": {"thread_id": thread_id}} if thread_id else None
    return app.invoke(init, cfg)


def stream_select(query: str, thread_id: str = None):
    """生成器：逐步产出每个节点的更新（供 SSE 使用）。"""
    app = build_select_graph(checkpointer=("auto" if thread_id else None))
    init = {"messages": [{"role": "user", "content": query}], "thread_id": thread_id or ""}
    cfg = {"configurable": {"thread_id": thread_id}} if thread_id else None
    for update in app.stream(init, cfg, stream_mode="updates"):
        yield update
