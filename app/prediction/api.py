"""预测模块 HTTP 路由（/api/prediction）。仅在 PREDICTION_ENABLED=1 时由 main 挂载。

训练/回测/批量预测走后台任务（写 tasks 表），不阻塞 FastAPI 主线程。
"""
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, service, repository, models as models_mod

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

try:
    repository.init_db()
except Exception:
    pass


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


def _validate_codes(codes):
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    if not codes:
        return None, "codes 不能为空"
    if len(codes) > config.PREDICTION_MAX_STOCKS:
        return None, "股票数量超过上限 %d" % config.PREDICTION_MAX_STOCKS
    return codes, None


@router.get("/health")
def health():
    return {"ok": True, "enabled": config.PREDICTION_ENABLED, **config.summary()}


@router.get("/models")
def list_models():
    return {"ok": True, "models": models_mod.models_status()}


@router.post("/run")
async def run(request: Request):
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    tid = service.start_prediction_task(codes, body.get("history_days"))
    return {"ok": True, "task_id": tid, "codes": codes}


@router.get("/task/{tid}")
def task(tid: str):
    t = repository.get_task(tid)
    if not t:
        return JSONResponse(status_code=404, content={"ok": False, "error": "task 不存在"})
    return {"ok": True, **t}


@router.get("/results")
def results(limit: int = 50):
    return {"ok": True, "results": repository.list_predictions(limit)}


@router.get("/history")
def history(limit: int = 50):
    return {"ok": True, "history": repository.list_predictions(limit)}


@router.get("/result/{pid}")
def result(pid: str):
    p = repository.get_prediction(pid)
    if not p:
        return JSONResponse(status_code=404, content={"ok": False, "error": "prediction 不存在"})
    return {"ok": True, "prediction": p}


@router.get("/actuals")
def actuals():
    return {"ok": True, "actuals": [],
            "note": "次日真实值回填将在后续阶段接入（当前预测只读分析，不虚构实际值）"}


@router.post("/backtest/run")
async def backtest_run(request: Request):
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    code = codes[0]
    tid = service.start_backtest_task(code, body.get("days"))
    return {"ok": True, "task_id": tid, "code": code}


@router.get("/backtest/results")
def backtest_results(limit: int = 50):
    return {"ok": True, "backtests": repository.list_backtests(limit)}


@router.get("/metrics")
def metrics():
    return {"ok": True, "latest_backtests": repository.list_backtests(limit=5)}


@router.post("/models/train")
async def models_train(request: Request):
    return JSONResponse(status_code=501, content={
        "ok": False,
        "error": "模型训练接口尚未启用：第一版仅提供统计基准实时预测；"
                 "LightGBM/XGBoost/ARIMA/GARCH/HMM 训练将在后续阶段实现（不伪造结果）。",
    })
