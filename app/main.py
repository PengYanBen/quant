"""FastAPI web application: pages + REST API."""
import os
import secrets
from pathlib import Path
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from contextlib import asynccontextmanager

from . import services, strategies, fetchers, patterns, trading, indicators, logging_setup
from .jsonutil import SafeJSONResponse

BASE = Path(__file__).resolve().parent.parent
WEB = BASE / "web"

# P1-04：CORS 白名单可配置，默认仅允许本机；CORS_ORIGINS=* 时允许全部（开发用）
_cors_env = os.getenv("CORS_ORIGINS", "").strip()
if _cors_env == "*":
    _cors_origins = ["*"]
elif _cors_env:
    _cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
else:
    _cors_origins = ["http://127.0.0.1:8080", "http://localhost:8080",
                     "http://127.0.0.1:8081", "http://localhost:8081"]

from . import auth as auth_mod
# R5-P1-01：启动安全校验（防御性；正式启动请走 app/server.py 受控入口）。
# 非 loopback 监听必须启用认证且 token 非空，否则拒绝导入/启动。
_startup_ok, _startup_reason = auth_mod.validate_startup_config(os.getenv("HOST", "127.0.0.1"))
if not _startup_ok:
    raise RuntimeError(_startup_reason)

@asynccontextmanager
async def lifespan(_app):
    logging_setup.setup_logging()
    logging_setup.start_cleanup_task()
    # 增量12 P0-03：随应用启停采集调度器（默认关闭，COLLECTOR_SCHEDULER_ENABLED=1 时启用）
    _sched = None
    try:
        from .prediction.collector import scheduler as _collector_scheduler
        _sched = _collector_scheduler.start_from_env()
    except Exception:  # noqa  调度器启动失败必须记录日志（不静默吞）
        import logging as _logging
        _logging.getLogger("app.main").exception("collector scheduler start failed")
    try:
        yield
    finally:
        try:
            if _sched is not None:
                from .prediction.collector import scheduler as _collector_scheduler
                _res = _collector_scheduler.stop_scheduler()
                try:
                    import logging as _logging
                    _logging.getLogger("app.main").info("collector scheduler stop result: %s", _res)
                except Exception:
                    pass
        except Exception:  # noqa
            import logging as _logging
            _logging.getLogger("app.main").exception("collector scheduler stop failed")


app = FastAPI(title="InStock · A股智能分析系统", version="1.0", lifespan=lifespan,
              default_response_class=SafeJSONResponse)
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins,
                    allow_methods=["*"], allow_headers=["*"])
app.add_middleware(logging_setup.TraceMiddleware)


@app.middleware("http")
async def api_auth_middleware(request: Request, call_next):
    # CORS 预检一律放行（不能被认证中间件提前拦截）
    if request.method == "OPTIONS":
        return await call_next(request)
    path = request.url.path
    if auth_mod.auth_enabled() and path.startswith("/api/") and not auth_mod.is_exempt_path(path):
        # R5-P1-02：写操作同源校验（CSRF 辅助，配合 SameSite=Strict Cookie）
        if request.method in ("POST", "PUT", "DELETE", "PATCH") and not auth_mod.same_origin(request):
            return JSONResponse(status_code=403, content={"ok": False, "error": "CSRF origin mismatch"})
        # Bearer（外部 API）或 会话 Cookie（网页）任一通过即可
        if not auth_mod.request_authenticated(request):
            return JSONResponse(status_code=401, content={"ok": False, "error": "Unauthorized"})
    return await call_next(request)


# R5-P1-02：浏览器网页认证端点（用同一 token 换取会话 Cookie，token 不入前端源码）
@app.get("/api/auth/status")
def auth_status(request: Request):
    enabled = auth_mod.auth_enabled()
    return {"ok": True, "auth_required": enabled,
            "authenticated": (not enabled) or auth_mod.request_authenticated(request)}


@app.post("/api/auth/login")
async def auth_login(request: Request):
    if not auth_mod.auth_enabled():
        return {"ok": True, "auth_required": False}
    body = await _trade_body(request) or {}
    if not auth_mod.check_token(str(body.get("token") or "")):
        return JSONResponse(status_code=401, content={"ok": False, "error": "令牌无效"})
    sid = auth_mod.SESSIONS.create()
    resp = JSONResponse(content={"ok": True, "auth_required": True})
    resp.set_cookie(auth_mod.SESSION_COOKIE, sid, httponly=True, samesite="strict",
                    secure=auth_mod.cookie_secure(), max_age=auth_mod.session_ttl(), path="/")
    return resp


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    sid = request.cookies.get(auth_mod.SESSION_COOKIE)
    if sid:
        auth_mod.SESSIONS.revoke(sid)
    resp = JSONResponse(content={"ok": True})
    resp.delete_cookie(auth_mod.SESSION_COOKIE, path="/")
    return resp


app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")
templates = Jinja2Templates(directory=str(WEB / "templates"))

NAV = [
    {"href": "/", "key": "home", "label": "仪表盘", "icon": "📊"},
    {"href": "/kline", "key": "kline", "label": "K线分析", "icon": "📈"},
    {"href": "/screen", "key": "screen", "label": "智能选股", "icon": "🔍"},
    {"href": "/strategies", "key": "strategies", "label": "策略回测", "icon": "🧠"},
    {"href": "/data", "key": "data", "label": "每日数据", "icon": "🗂️"},
    {"href": "/trade", "key": "trade", "label": "模拟交易", "icon": "💰"},
]


def page(request, name, active, **ctx):
    # Starlette >=1.0 signature: TemplateResponse(request, name, context)
    return templates.TemplateResponse(request=request, name=name,
                                      context={"nav": NAV, "active": active, **ctx})


# ------------------------------- pages -------------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return page(request, "index.html", "home")


@app.get("/kline", response_class=HTMLResponse)
def kline_page(request: Request, code: str = "600000"):
    return page(request, "kline.html", "kline", default_code=code)


@app.get("/screen", response_class=HTMLResponse)
def screen_page(request: Request):
    return page(request, "screen.html", "screen", strategies=strategies.list_strategies())


@app.get("/strategies", response_class=HTMLResponse)
def strategies_page(request: Request):
    return page(request, "strategies.html", "strategies", strategies=strategies.list_strategies())


@app.get("/data", response_class=HTMLResponse)
def data_page(request: Request):
    return page(request, "data.html", "data", feeds=fetchers.feed_catalog())


@app.get("/trade", response_class=HTMLResponse)
def trade_page(request: Request):
    return page(request, "trade.html", "trade")


# ------------------------------- API -------------------------------
@app.get("/api/market/overview")
def api_market_overview():
    return services.market_overview()


@app.get("/api/universe")
def api_universe():
    return {"rows": services.universe_list()}


@app.get("/api/search")
def api_search(q: str = Query("", description="代码/名称")):
    spot = services.get_spot()
    if len(spot) == 0:
        # fall back to curated universe
        rows = [r for r in services.universe_list()
                if q in r["code"] or q in r["name"]][:20]
        return {"rows": rows}
    df = spot
    if q:
        m = df["code"].astype(str).str.contains(q, na=False) | df["name"].astype(str).str.contains(q, na=False)
        df = df[m]
    df = df.head(20)
    cols = ["code", "name", "price", "pct_chg", "pe", "pb", "industry"]
    rows = df[[c for c in cols if c in df.columns]].to_dict("records")
    rows = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
    return {"rows": rows}


@app.get("/api/analyze")
def api_analyze(code: str = "600000", days: int = 300, groups: str | None = None):
    glist = groups.split(",") if groups else None
    return services.analyze(code, days=days, indicator_groups=glist)


@app.get("/api/kline")
def api_kline(code: str = "600000", days: int = 300, adjust: str = "qfq", period: str = "daily"):
    df = services.get_kline(code, days=days, adjust=adjust, period=period)
    return {"code": code, "rows": df.to_dict("records")}


@app.get("/api/signal")
def api_signal(code: str = "600000"):
    return services.quick_signal(code)


@app.get("/api/patterns")
def api_patterns(code: str = "600000", ids: str | None = None, window: int = 1):
    df = services.get_kline(code, days=300)
    if len(df) == 0:
        return {"error": "无K线数据"}
    sel = [int(x) for x in ids.split(",")] if ids else None
    return {"active": patterns.active(df, window=window),
            "all": list(patterns.compute_all(df, selected_ids=sel).values()) if sel else []}


@app.get("/api/chip")
def api_chip(code: str = "600000", days: int = 210):
    from . import chip
    df = services.get_kline(code, days=max(days, 260))
    if len(df) == 0:
        return {"error": "无K线数据"}
    return chip.compute(df, days=days)


@app.get("/api/screen/fundamental")
def api_screen_fundamental(pe_max: float = None, pe_min: float = None, pb_max: float = None,
                           price_min: float = None, price_max: float = None, pct_min: float = None,
                           turnover_min: float = None, mv_min_yi: float = None, industry: str = None,
                           limit: int = 200):
    return services.fundamental_screen(pe_max, pe_min, pb_max, price_min, price_max, pct_min,
                                       turnover_min, mv_min_yi, industry, limit)


@app.get("/api/screen/technical")
def api_screen_technical(strategy: str = "break_platform", limit: int = 60):
    return services.technical_screen(strategy, limit=limit)


@app.get("/api/signal_scan")
def api_signal_scan(limit: int = 40):
    return services.signal_scan(limit=limit)


@app.get("/api/strategies")
def api_strategies():
    return {"strategies": strategies.list_strategies()}


@app.get("/api/backtest")
def api_backtest(strategy: str = "break_platform", code: str = "600000", hold: int = 5, days: int = 500):
    df = services.get_kline(code, days=days)
    if len(df) == 0:
        return {"error": f"无法获取 {code} 的K线数据（可能限流，请稍后重试）", "trades": []}
    return strategies.backtest(strategy, df, hold_days=hold)


@app.get("/api/feeds")
def api_feeds():
    return {"feeds": fetchers.feed_catalog()}


@app.get("/api/feed/{key}")
def api_feed(key: str, force: bool = False):
    return fetchers.fetch_feed(key, force=force)


@app.get("/api/stock/{code}")
def api_stock(code: str):
    return services.stock_basic(code)


# ------------------------------- trading -------------------------------
@app.get("/api/trade/status")
def api_trade_status():
    return trading.status()


@app.get("/api/trade/logs")
def api_trade_logs(code: str | None = None, page: int = 1, page_size: int = 20,
                   order: str = "desc", start: str | None = None, end: str | None = None):
    return trading.log_query(code=code, page=page, page_size=page_size, order=order, start=start, end=end)


@app.delete("/api/trade/log/{log_id}")
def api_trade_log_delete(log_id: int):
    return trading.delete_log(log_id)


@app.post("/api/trade/logs/clear")
async def api_trade_logs_clear(request: Request):
    body = await _trade_body(request)
    return trading.clear_logs((body or {}).get("code"))


@app.get("/api/trade/lookup")
def api_trade_lookup(code: str, date: str | None = None):
    return trading.lookup(code, date)


@app.get("/api/trade/configs")
def api_trade_configs():
    return {"configs": trading.get_configs()}


@app.get("/api/trade/positions")
def api_trade_positions():
    return {"positions": trading.get_positions(), "summary": trading.summary()}


@app.get("/api/trade/summary")
def api_trade_summary():
    return trading.summary()


async def _trade_body(request: Request):
    """解析 JSON body；非法 JSON 或非对象返回 None。"""
    try:
        body = await request.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


@app.post("/api/trade/order")
async def api_trade_order(request: Request):
    body = await _trade_body(request)
    if body is None:
        return JSONResponse(status_code=400, content={"ok": False, "error": "invalid JSON body"})
    side = str(body.get("side") or "buy").lower()
    if side == "sell":
        r = trading.sell(body.get("code", ""), body.get("qty", 0), body.get("price", 0),
                         note=body.get("note", ""), ts=body.get("ts"))
    else:
        r = trading.buy(body.get("code", ""), body.get("qty", 0), body.get("price", 0),
                        name=body.get("name", ""), note=body.get("note", ""), ts=body.get("ts"))
    if not r.get("ok"):
        return JSONResponse(status_code=400, content=r)
    return r


@app.post("/api/trade/position/edit")
async def api_trade_edit(request: Request):
    body = await _trade_body(request)
    if body is None:
        return JSONResponse(status_code=400, content={"ok": False, "error": "invalid JSON body"})
    r = trading.edit_position(body.get("code", ""), qty=body.get("qty"),
                              avg_cost=body.get("avg_cost"), name=body.get("name"),
                              note=body.get("note", ""))
    if not r.get("ok"):
        return JSONResponse(status_code=400, content=r)
    return r


@app.delete("/api/trade/position/{code}")
def api_trade_delete(code: str):
    r = trading.delete_position(code)
    if not r.get("ok"):
        return JSONResponse(status_code=400, content=r)
    return r


@app.post("/api/trade/settings")
async def api_trade_settings(request: Request):
    body = await _trade_body(request)
    if body is None:
        return JSONResponse(status_code=400, content={"ok": False, "error": "invalid JSON body"})
    if "initial_capital" in body:
        r = trading.set_initial_capital(body["initial_capital"])
        if not r.get("ok"):
            return JSONResponse(status_code=400, content=r)
    return {"ok": True, "summary": trading.summary()}


@app.post("/api/trade/clear")
def api_trade_clear():
    return trading.clear_positions()


@app.get("/api/trade/ipo_reminder")
def api_ipo_reminder():
    return trading.ipo_reminder()


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------------------- 智能选股 Agent（Phase 1/2，默认关闭，不影响主系统）----------------------
# 默认 AGENT_ENABLED=0：不挂载路由、不加导航，主系统行为完全不变。
# 启用：.env 置 AGENT_ENABLED=1 并配置 AGENT_LLM_* 后重启。
try:
    from .agent import config as _agent_config
    if _agent_config.AGENT_ENABLED:
        from .agent import api as _agent_api
        app.include_router(_agent_api.router)
        if not any(n.get("key") == "agent" for n in NAV):
            NAV.append({"href": "/agent", "key": "agent", "label": "AI选股", "icon": "🤖"})

        @app.get("/agent", response_class=HTMLResponse)
        def agent_page(request: Request):
            return page(request, "agent.html", "agent")
except Exception as _e:  # 任何情况下都不影响主系统
    import logging as _logging
    _logging.getLogger(__name__).warning("agent module not mounted: %s", _e)


# ---------------------- T+1 次日价格预测（Stage2，默认关闭，不影响主系统）----------------------
# 默认 PREDICTION_ENABLED=0：不挂载路由、不加导航、不加载预测模块，主系统行为完全不变。
# 启用：.env 置 PREDICTION_ENABLED=1 后重启，即挂载 /api/prediction/* 与 /prediction 页面。
try:
    from .prediction import config as _pred_config
    if _pred_config.PREDICTION_ENABLED:
        from .prediction import api as _pred_api
        app.include_router(_pred_api.router)
        from .prediction.decision import decision_api as _dec_api
        app.include_router(_dec_api.router)
        if not any(n.get("key") == "prediction" for n in NAV):
            NAV.append({"href": "/prediction", "key": "prediction", "label": "次日预测", "icon": "🔮"})

        @app.get("/prediction", response_class=HTMLResponse)
        def prediction_page(request: Request):
            return page(request, "prediction.html", "prediction")
except Exception as _e:  # 任何情况下都不影响主系统
    import logging as _logging_pred
    _logging_pred.getLogger(__name__).warning("prediction module not mounted: %s", _e)
