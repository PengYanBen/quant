"""Agent HTTP 路由（/api/agent/*）。

**默认不挂载**到主应用，确保「不影响其它模块运行」。需要启用时，二选一：

  # main.py 里加两行（按 AGENT_ENABLED 开关）
  from app import agent
  if agent.config.AGENT_ENABLED:
      app.include_router(agent.api.router)

或 Phase 1 用独立的 FastAPI 实例单独跑（独立端口/独立进程），进一步隔离。
"""
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, llm

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.get("/health")
def agent_health():
    """Agent 健康/配置状态（不含任何 key 明文）。"""
    return {"ok": True, **config.summary()}


@router.post("/select")
async def agent_select(request: Request):
    """自然语言选股主链（Phase 1 完善；未配置 LLM 时返回 503 并提示）。"""
    if not llm.is_available():
        return JSONResponse(status_code=503, content={
            "ok": False,
            "error": "LLM 未配置：请在 .env 设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY",
            "meta": config.summary(),
        })
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    query = (body or {}).get("query", "")
    thread_id = (body or {}).get("thread_id")
    try:
        from .graph import run_select
        state = run_select(query, thread_id=thread_id)
        return {"ok": True, "thread_id": thread_id,
                "intent": state.get("intent"),
                "ranked": state.get("ranked"),
                "report_md": state.get("report"),
                "degraded": state.get("degraded", False)}
    except Exception as e:  # noqa
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})
