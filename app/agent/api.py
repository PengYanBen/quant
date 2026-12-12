"""Agent HTTP 路由（/api/agent/*）—— Phase 1/2/4。

**默认不挂载**到主应用，确保不影响其它模块（见 main.py 受 AGENT_ENABLED 守卫）。
Phase 4 加固：速率限制、并发限制、审计、功能灰度开关、运行时健康。

接口：
  GET  /api/agent/health              健康/配置/运行时（不含 key 明文）
  POST /api/agent/select              自然语言选股主链（同步）
  POST /api/agent/select/stream       同上，SSE
  GET  /api/agent/runs/{id}           查询某次 run
  POST /api/agent/research            深度研究（同步）
  POST /api/agent/research/stream     深度研究 SSE
"""
import json
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import config, llm, memory, runtime

router = APIRouter(prefix="/api/agent", tags=["agent"])


def _jerr(code: int, msg: str, **extra):
    body = {"ok": False, "error": msg}
    body.update(extra)
    return JSONResponse(status_code=code, content=body)


@router.get("/health")
def agent_health():
    return {"ok": True, "llm_available": llm.is_available(),
            **config.summary(), "runtime": runtime.report()}


async def _read_body(request: Request) -> dict:
    try:
        body = await request.json()
        return body if isinstance(body, dict) else {}
    except Exception:
        return {}


# ------------------------------- 选股 -------------------------------
@router.post("/select")
async def agent_select(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    thread_id = body.get("thread_id") or ("run-" + uuid.uuid4().hex[:12])
    if not query.strip():
        return _jerr(400, "query 不能为空")
    if not getattr(config, "FEATURE_SELECT", True):
        return _jerr(503, "select 功能未开启（灰度关闭）")
    if not runtime.allow_rate("select"):
        return _jerr(429, "请求过于频繁，请稍后重试")
    if not llm.is_available():
        return _jerr(503, "LLM 未配置：请设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY", meta=config.summary())
    runtime.audit("agent.select.start", thread_id=thread_id)
    try:
        from .graph import run_select
        with runtime.run_slot(block=True, timeout=15):
            state = run_select(query, thread_id=thread_id)
        result = {"ok": True, "thread_id": thread_id, "intent": state.get("intent"),
                  "candidates": state.get("candidates"), "ranked": state.get("ranked"),
                  "report_md": state.get("report"), "grounding": state.get("grounding"),
                  "degraded": state.get("degraded", False), "notes": state.get("notes", [])}
        try:
            memory.save_run(thread_id, thread_id, query, result)
        except Exception:
            pass
        runtime.audit("agent.select.done", thread_id=thread_id, degraded=result["degraded"],
                      n_ranked=len(result.get("ranked") or []))
        return result
    except runtime.Busy:
        return _jerr(429, "系统繁忙（并发已满），请稍后重试")
    except Exception as e:  # noqa
        runtime.audit("agent.select.error", thread_id=thread_id, error=str(e))
        return _jerr(500, str(e))


@router.post("/select/stream")
async def agent_select_stream(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    thread_id = body.get("thread_id") or ("run-" + uuid.uuid4().hex[:12])
    if not query.strip():
        return _jerr(400, "query 不能为空")
    if not getattr(config, "FEATURE_SELECT", True):
        return _jerr(503, "select 功能未开启（灰度关闭）")
    if not runtime.allow_rate("select_stream"):
        return _jerr(429, "请求过于频繁，请稍后重试")
    if not llm.is_available():
        return _jerr(503, "LLM 未配置")

    def event_gen():
        from .graph import stream_select
        runtime.audit("agent.select_stream.start", thread_id=thread_id)
        yield f"data: {json.dumps({'event': 'start', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"
        try:
            for update in stream_select(query, thread_id=thread_id):
                for node, payload in (update or {}).items():
                    slim = {}
                    if isinstance(payload, dict):
                        for k in ("intent", "candidates", "ranked", "report", "grounding", "notes", "degraded"):
                            if k in payload:
                                slim[k] = payload[k]
                    yield f"data: {json.dumps({'event': 'node', 'node': node, 'data': slim}, ensure_ascii=False, default=str)}\n\n"
            runtime.audit("agent.select_stream.done", thread_id=thread_id)
            yield f"data: {json.dumps({'event': 'done', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa
            runtime.audit("agent.select_stream.error", thread_id=thread_id, error=str(e))
            yield f"data: {json.dumps({'event': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/runs/{run_id}")
def agent_run(run_id: str):
    try:
        res = memory.load_run(run_id)
    except Exception:
        res = None
    if res is None:
        return _jerr(404, f"run {run_id} 不存在")
    return {"ok": True, "run_id": run_id, **res} if isinstance(res, dict) else {"ok": True, "run_id": run_id, "result": res}


# ------------------------------- 深度研究（Phase 2） -------------------------------
@router.post("/research")
async def agent_research(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    run_id = body.get("run_id") or ("research-" + uuid.uuid4().hex[:10])
    if not query.strip():
        return _jerr(400, "query 不能为空")
    if not getattr(config, "FEATURE_RESEARCH", True):
        return _jerr(503, "research 功能未开启（灰度关闭）")
    if not runtime.allow_rate("research"):
        return _jerr(429, "请求过于频繁，请稍后重试")
    if not llm.is_available():
        return _jerr(503, "LLM 未配置", meta=config.summary())
    runtime.audit("agent.research.start", run_id=run_id)
    try:
        from .deep_agent import run_research
        with runtime.run_slot(block=True, timeout=20):
            res = run_research(query, run_id=run_id)
        try:
            memory.save_run(run_id, run_id, query, res)
        except Exception:
            pass
        runtime.audit("agent.research.done", run_id=run_id, mode=res.get("mode"),
                      elapsed=res.get("elapsed_sec"), n_files=len(res.get("files") or []))
        return {"ok": True, **res}
    except runtime.Busy:
        return _jerr(429, "系统繁忙（并发已满），请稍后重试")
    except Exception as e:  # noqa
        runtime.audit("agent.research.error", run_id=run_id, error=str(e))
        return _jerr(500, str(e))


@router.post("/research/stream")
async def agent_research_stream(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    run_id = body.get("run_id") or ("research-" + uuid.uuid4().hex[:10])
    if not query.strip():
        return _jerr(400, "query 不能为空")
    if not getattr(config, "FEATURE_RESEARCH", True):
        return _jerr(503, "research 功能未开启（灰度关闭）")
    if not runtime.allow_rate("research_stream"):
        return _jerr(429, "请求过于频繁，请稍后重试")
    if not llm.is_available():
        return _jerr(503, "LLM 未配置")

    def gen():
        from .deep_agent import stream_research
        runtime.audit("agent.research_stream.start", run_id=run_id)
        try:
            for ev in stream_research(query, run_id=run_id):
                yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
            runtime.audit("agent.research_stream.done", run_id=run_id)
        except Exception as e:  # noqa
            runtime.audit("agent.research_stream.error", run_id=run_id, error=str(e))
            yield f"data: {json.dumps({'event': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
