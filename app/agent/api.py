"""Agent HTTP 路由（/api/agent/*）—— Phase 1。

**默认不挂载**到主应用，确保不影响其它模块。启用方式（二选一）：
  # main.py
  from app import agent
  if agent.config.AGENT_ENABLED:
      app.include_router(agent.api.router)

接口：
  GET  /api/agent/health          健康/配置（不含 key 明文）
  POST /api/agent/select          自然语言选股主链（同步）
  POST /api/agent/select/stream   同上，SSE 流式推送节点进度
  GET  /api/agent/runs/{id}       查询某次 run 的结果
"""
import json
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import config, llm, memory

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.get("/health")
def agent_health():
    return {"ok": True, "llm_available": llm.is_available(), **config.summary()}


async def _read_body(request: Request) -> dict:
    try:
        body = await request.json()
        return body if isinstance(body, dict) else {}
    except Exception:
        return {}


@router.post("/select")
async def agent_select(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    thread_id = body.get("thread_id") or ("run-" + uuid.uuid4().hex[:12])
    if not query.strip():
        return JSONResponse(status_code=400, content={"ok": False, "error": "query 不能为空"})
    if not llm.is_available():
        return JSONResponse(status_code=503, content={
            "ok": False, "error": "LLM 未配置：请设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY（占位 env，填 key 即可跑）",
            "meta": config.summary()})
    try:
        from .graph import run_select
        state = run_select(query, thread_id=thread_id)
        result = {
            "ok": True, "thread_id": thread_id,
            "intent": state.get("intent"),
            "candidates": state.get("candidates"),
            "ranked": state.get("ranked"),
            "report_md": state.get("report"),
            "grounding": state.get("grounding"),
            "degraded": state.get("degraded", False),
            "notes": state.get("notes", []),
        }
        try:
            memory.save_run(thread_id, thread_id, query, result)
        except Exception:
            pass
        return result
    except Exception as e:  # noqa
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})


@router.post("/select/stream")
async def agent_select_stream(request: Request):
    body = await _read_body(request)
    query = str(body.get("query") or "")
    thread_id = body.get("thread_id") or ("run-" + uuid.uuid4().hex[:12])
    if not query.strip():
        return JSONResponse(status_code=400, content={"ok": False, "error": "query 不能为空"})
    if not llm.is_available():
        return JSONResponse(status_code=503, content={"ok": False, "error": "LLM 未配置"})

    def event_gen():
        from .graph import stream_select
        yield f"data: {json.dumps({'event': 'start', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"
        try:
            for update in stream_select(query, thread_id=thread_id):
                # update 形如 {node_name: {partial state}}，精简后推送
                for node, payload in (update or {}).items():
                    slim = {}
                    if isinstance(payload, dict):
                        for k in ("intent", "candidates", "ranked", "report", "grounding", "notes", "degraded"):
                            if k in payload:
                                slim[k] = payload[k]
                    yield f"data: {json.dumps({'event': 'node', 'node': node, 'data': slim}, ensure_ascii=False, default=str)}\n\n"
            yield f"data: {json.dumps({'event': 'done', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa
            yield f"data: {json.dumps({'event': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/runs/{run_id}")
def agent_run(run_id: str):
    res = None
    try:
        res = memory.load_run(run_id)
    except Exception:
        res = None
    if res is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": f"run {run_id} 不存在"})
    return {"ok": True, "run_id": run_id, **res} if isinstance(res, dict) else {"ok": True, "run_id": run_id, "result": res}


# --------------------------- Phase 2: 深度研究（Deep Agents）---------------------------
@router.post("/research")
async def agent_research(request: Request):
    """深度研究：主代理 + 4 子代理（技术/基本面/资金/风险）+ 虚拟文件 + 综合报告。"""
    body = await _read_body(request)
    query = str(body.get("query") or "")
    run_id = body.get("run_id") or ("research-" + uuid.uuid4().hex[:10])
    if not query.strip():
        return JSONResponse(status_code=400, content={"ok": False, "error": "query 不能为空"})
    if not llm.is_available():
        return JSONResponse(status_code=503, content={"ok": False, "error": "LLM 未配置", "meta": config.summary()})
    try:
        from .deep_agent import run_research
        res = run_research(query, run_id=run_id)
        try:
            memory.save_run(run_id, run_id, query, res)
        except Exception:
            pass
        return {"ok": True, **res}
    except Exception as e:  # noqa
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})


@router.post("/research/stream")
async def agent_research_stream(request: Request):
    """深度研究 SSE 流式：逐步推送节点/工具调用/中间文件事件（过程时间线）。"""
    body = await _read_body(request)
    query = str(body.get("query") or "")
    run_id = body.get("run_id") or ("research-" + uuid.uuid4().hex[:10])
    if not query.strip():
        return JSONResponse(status_code=400, content={"ok": False, "error": "query 不能为空"})
    if not llm.is_available():
        return JSONResponse(status_code=503, content={"ok": False, "error": "LLM 未配置"})

    def gen():
        from .deep_agent import stream_research
        try:
            for ev in stream_research(query, run_id=run_id):
                yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
        except Exception as e:  # noqa
            yield f"data: {json.dumps({'event': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
