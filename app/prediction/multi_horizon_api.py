"""多周期预测 API（挂载在现有 /api/prediction 之下，复用其认证/中间件）。

路由（相对路径，由 api.py 的 router 以 /api/prediction 前缀包含）：
  GET  /horizons               六周期配置
  GET  /available-dates        可用预测基准日期（按股票的数据覆盖）
  POST /multi-horizon          执行多周期预测（模式 A / B）
  POST /settle                 结算已到期预测（幂等）
  GET  /outcomes               预测兑现记录
  GET  /evaluation/multi-horizon  分周期表现评估
（历史查询 GET /history 已由 api.py 扩展支持 horizon/mode/base_date 过滤。）
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, horizons as horizons_mod, mh_repository, multi_horizon, repository, service

router = APIRouter(tags=["prediction-mh"])
_CODE_RE = re.compile(r"^\d{6}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


def _clean_codes(raw):
    if not isinstance(raw, (list, tuple)):
        return None, "symbols 必须为数组"
    out, invalid, seen = [], [], set()
    for c in raw:
        s = str(c).strip()
        if not s:
            continue
        if not _CODE_RE.match(s):
            invalid.append(s); continue
        if s not in seen:
            seen.add(s); out.append(s)
    if invalid:
        return None, "非法股票代码（需 6 位数字）：%s" % ",".join(invalid[:5])
    if not out:
        return None, "symbols 不能为空"
    if len(out) > config.PREDICTION_MAX_STOCKS:
        return None, "股票数量超过上限 %d" % config.PREDICTION_MAX_STOCKS
    return out, None


@router.get("/horizons")
def get_horizons():
    return {"ok": True, "horizons": horizons_mod.list_horizons(enabled_only=True),
            "default_visible": [h["horizon_id"] for h in horizons_mod.list_horizons()
                                if h.get("default_visible")]}


@router.get("/available-dates")
def available_dates(code: str = "600000", start_date: str | None = None, end_date: str | None = None):
    if not _CODE_RE.match(str(code).strip()):
        return JSONResponse(status_code=400, content={"ok": False, "error": "非法股票代码"})
    for d in (start_date, end_date):
        if d and not _DATE_RE.match(d):
            return JSONResponse(status_code=400, content={"ok": False, "error": "日期格式需为 YYYY-MM-DD"})
    return multi_horizon.available_dates_for(code, start_date=start_date, end_date=end_date)


def _parse_run_params(body):
    """解析并校验多周期运行参数；返回 (params_dict, error_response)。

    params = {codes, base_date, mode, hcfgs}；校验失败时返回 (None, JSONResponse)。
    同步端点 /multi-horizon 与后台任务端点 /multi-horizon/task 复用同一套校验。
    """
    raw_codes = body.get("symbols") or body.get("codes")
    codes, err = _clean_codes(raw_codes)
    if err:
        return None, JSONResponse(status_code=400, content={"ok": False, "error": err})
    base_date = body.get("base_date")
    if base_date not in (None, ""):
        base_date = str(base_date).strip()
        if not _DATE_RE.match(base_date):
            return None, JSONResponse(status_code=400, content={"ok": False, "error": "base_date 需为 YYYY-MM-DD"})
        import pandas as pd
        try:
            _bd = pd.Timestamp(base_date)
        except Exception:
            return None, JSONResponse(status_code=400, content={"ok": False, "error": "base_date 不是合法日期"})
        if _bd > pd.Timestamp.now(tz="Asia/Shanghai").normalize().tz_localize(None):
            return None, JSONResponse(status_code=400, content={"ok": False, "error": "base_date 不能是未来日期"})
    mode = body.get("prediction_mode") or multi_horizon.MODE_A
    try:
        mode = multi_horizon.normalize_mode(mode)
    except ValueError as e:
        return None, JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    try:
        hcfgs = horizons_mod.resolve_horizons(body.get("horizons"))
    except ValueError as e:
        return None, JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    return {"codes": codes, "base_date": (base_date or None), "mode": mode, "hcfgs": hcfgs}, None


@router.post("/multi-horizon")
async def multi_horizon_run(request: Request):
    body = await _body(request)
    params, err_resp = _parse_run_params(body)
    if err_resp is not None:
        return err_resp
    try:
        result = multi_horizon.run_multi_horizon(
            params["codes"], base_date=params["base_date"],
            horizon_ids=[h["horizon_id"] for h in params["hcfgs"]], mode=params["mode"])
    except Exception as e:  # noqa
        return JSONResponse(status_code=500, content={"ok": False, "error": "%s: %s" % (type(e).__name__, e)})
    result["ok"] = True
    return result


@router.post("/multi-horizon/task")
async def multi_horizon_task(request: Request):
    """P2-05：后台任务化执行多周期预测（不阻塞请求线程）。

    立即返回 task_id；前端轮询 GET /multi-horizon/task/{task_id} 获取 status/progress/result。
    复用受限线程池 + 同参任务去重；队列满返回 429。
    """
    body = await _body(request)
    params, err_resp = _parse_run_params(body)
    if err_resp is not None:
        return err_resp
    try:
        tid = service.start_multi_horizon_task(
            params["codes"], base_date=params["base_date"],
            horizon_ids=[h["horizon_id"] for h in params["hcfgs"]], mode=params["mode"])
    except service.QueueFull as e:
        return JSONResponse(status_code=429, content={"ok": False, "error": str(e), "code": "queue_full"})
    return {"ok": True, "task_id": tid}


@router.get("/multi-horizon/task/{task_id}")
def multi_horizon_task_status(task_id: str):
    """P2-05：查询多周期后台任务状态/进度/结果。"""
    t = repository.get_task(task_id)
    if not t:
        return JSONResponse(status_code=404, content={"ok": False, "error": "task 不存在"})
    return {"ok": True, **t}


@router.post("/settle")
async def settle(request: Request):
    body = await _body(request)
    codes = body.get("symbols") or body.get("codes")
    code_list = None
    if codes is not None:
        code_list, err = _clean_codes(codes)
        if err:
            return JSONResponse(status_code=400, content={"ok": False, "error": err})
    try:
        summary = multi_horizon.settle_pending(codes=code_list, limit=int(body.get("limit", 200)))
    except Exception as e:  # noqa
        return JSONResponse(status_code=500, content={"ok": False, "error": "%s: %s" % (type(e).__name__, e)})
    return {"ok": True, **summary}


@router.get("/outcomes")
def outcomes(horizon: str | None = None, symbol: str | None = None, status: str | None = None,
             mode: str | None = None, start_date: str | None = None, end_date: str | None = None,
             limit: int = 200):
    rows = mh_repository.list_outcomes(symbol=symbol, horizon=horizon, status=status, mode=mode,
                                       start_date=start_date, end_date=end_date, limit=limit)
    return {"ok": True, "count": len(rows), "outcomes": rows}


@router.get("/evaluation/multi-horizon")
def evaluation(horizon: str | None = None, mode: str | None = None,
               start_date: str | None = None, end_date: str | None = None):
    return multi_horizon.evaluate_multi_horizon(horizon=horizon, mode=mode,
                                                start_date=start_date, end_date=end_date)


@router.get("/multi-horizon/records")
def mh_records(symbol: str | None = None, horizon: str | None = None, mode: str | None = None,
               start_date: str | None = None, end_date: str | None = None,
               page: int = 1, page_size: int = 100):
    """预测记录：历史多周期预测快照（分页，按创建时间倒序）。"""
    return {"ok": True, **mh_repository.list_mh_predictions(
        symbol=symbol, horizon=horizon, mode=mode, start_date=start_date, end_date=end_date,
        page=page, page_size=page_size)}


@router.get("/multi-horizon/pending")
def mh_pending(limit: int = 300):
    """实际兑现·未到期/待重试：待结算预测（供前端展示 Pending / 可重试）。"""
    rows = mh_repository.list_pending_predictions(limit=limit)
    return {"ok": True, "count": len(rows), "pending": rows}
